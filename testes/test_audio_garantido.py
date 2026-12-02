"""Áudio garantido na gravação automática: microfone padrão obrigatório, outro modo de acesso, vigia de silêncio, estado dos
canais e hora no log.

    .venv\\Scripts\\python -m unittest testes.test_audio_garantido -v

Sem dispositivo real: a fábrica de dispositivos é falsa e o relógio é simulado. Nada toca `saida/` nem `gravacoes/` do repositório.
"""
import io
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AVEIA_DADOS", tempfile.mkdtemp(prefix="aveia-dados-teste-"))
os.environ["AVEIA_CONTROLE_DIR"] = tempfile.mkdtemp(prefix="aveia-controle-teste-")
from fastapi.testclient import TestClient  # noqa: E402

import app as aplicacao  # noqa: E402
from transcritor import aovivo, captura, controle as controle_mod, horalog  # noqa: E402

TAXA = captura.TAXA


class Relogio:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class DispFalso:
    """Entrega 0,1 s por leitura: com sinal (ruído pequeno) ou zero digital exato."""

    def __init__(self, nome, modo, mudo):
        self.nome, self.taxa, self.modo, self.mudo = nome, TAXA, modo, mudo
        self.fechado = False

    def ler(self):
        n = TAXA // 10
        return np.zeros(n, dtype=np.float32) if self.mudo else np.full(n, 0.01, dtype=np.float32)

    def vivo(self):
        return not self.fechado

    def fechar(self):
        self.fechado = True


class FabricaAudio:
    """`mic`: modo -> "ok" | "mudo" | "falha" (modo ausente = "falha"). `sistema`: True abre, False falha."""

    def __init__(self, mic=None, sistema=True):
        self.mic = {"wasapi": "ok"} if mic is None else dict(mic)
        self.sistema = sistema
        self.pedidos: list[tuple[str, str]] = []
        self.abertos: list[DispFalso] = []
        self.renovou = 0

    def abrir(self, tipo, modo="wasapi"):
        self.pedidos.append((tipo, modo))
        if tipo == "sistema":
            if not self.sistema:
                return None
            d = DispFalso("sistema", "wasapi", mudo=False)
        else:
            como = self.mic.get(modo, "falha")
            if como == "falha":
                return None
            d = DispFalso("mic", modo, mudo=(como == "mudo"))
        self.abertos.append(d)
        return d

    def padroes(self):
        return {"mic": "a", "saida": "b"}

    def renovar(self):
        self.renovou += 1

    def encerrar(self):
        pass


def nova_captura(fab, rel=None, cb=None, **kw):
    rel = rel or Relogio(500.0)
    parede = Relogio(1_700_000_000.0)
    kw.setdefault("teste_sinal_s", 0.3)
    c = captura.Captura(cb or (lambda *a: None), relogio=rel, fabrica=fab, passo_s=3600.0, parede=parede, dormir=lambda s: None, **kw)
    return c, rel, parede


class TestAberturaDoMicrofone(unittest.TestCase):
    def test_microfone_que_nao_abre_em_nenhum_modo_levanta(self):
        fab = FabricaAudio(mic={})
        c, _, _ = nova_captura(fab)
        with self.assertRaises(captura.MicrofoneIndisponivel) as cm:
            c.iniciar()
        self.assertIn("não abriu", str(cm.exception))
        self.assertEqual([m for t, m in fab.pedidos if t == "mic"], list(captura.MODOS_MIC))   # tentou os três modos
        self.assertTrue(all(d.fechado for d in fab.abertos))   # nada ficou aberto (o do computador foi fechado)

    def test_microfone_que_abre_mudo_conta_como_falha(self):
        fab = FabricaAudio(mic={"wasapi": "mudo", "mme": "mudo", "directsound": "mudo"})
        c, _, _ = nova_captura(fab)
        with self.assertRaises(captura.MicrofoneIndisponivel) as cm:
            c.iniciar()
        self.assertIn("silêncio digital", str(cm.exception))
        self.assertTrue(all(d.fechado for d in fab.abertos))

    def test_wasapi_mudo_e_mme_com_sinal_grava_pelo_mme(self):
        fab = FabricaAudio(mic={"wasapi": "mudo", "mme": "ok"})
        c, _, _ = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        self.assertEqual(c.estado_canais()["modo_mic"], "mme")
        self.assertEqual(c.estado_canais()["canais"], {"mic": "ok", "sistema": "ok"})
        self.assertTrue(any("mme" in e for e in c.eventos))
        self.assertTrue(fab.abertos[0].fechado)   # o WASAPI mudo foi fechado

    def test_wasapi_falha_e_directsound_abre(self):
        fab = FabricaAudio(mic={"directsound": "ok"})
        c, _, _ = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        self.assertEqual(c.estado_canais()["modo_mic"], "directsound")

    def test_a_leitura_de_prova_entra_no_fluxo(self):
        blocos = []
        fab = FabricaAudio()
        c, rel, parede = nova_captura(fab, cb=lambda pcm, d, e: blocos.append(pcm))
        c.iniciar()
        self.addCleanup(c.parar)
        rel.t += 2.0
        parede.t += 2.0
        c._passo_laco()
        self.assertTrue(blocos)
        self.assertGreater(float(np.abs(np.concatenate(blocos)[0::2]).max()), 0.0)   # canal E (microfone) com sinal

    def test_sistema_falha_com_microfone_ok_grava_com_aviso(self):
        fab = FabricaAudio(sistema=False)
        c, _, _ = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual(e["canais"], {"mic": "ok", "sistema": "falhou"})
        self.assertTrue(any("computador" in a for a in e["avisos"]))
        self.assertTrue(any("computador" in x for x in c.eventos))


class TestVigiaDeSilencio(unittest.TestCase):
    def passo(self, c, rel, parede, s=1.0):
        rel.t += s
        parede.t += s
        c._passo_laco()

    def test_30_s_de_zero_exato_reabre_os_dispositivos(self):
        fab = FabricaAudio()
        c, rel, parede = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        for _ in range(3):
            self.passo(c, rel, parede)
        self.assertEqual(fab.renovou, 0)
        fab.abertos[0].mudo = True          # o microfone morre no meio da gravação (zero exato)
        for _ in range(25):
            self.passo(c, rel, parede)
        self.assertEqual(fab.renovou, 0)    # ainda dentro dos 30 s
        self.assertEqual(c.estado_canais()["canais"]["mic"], "mudo")   # mas a tela já mostra o microfone mudo
        n = len(fab.abertos)
        for _ in range(8):
            self.passo(c, rel, parede)
        self.assertEqual(fab.renovou, 1)
        self.assertEqual(c.reaberturas, 1)
        self.assertGreater(len(fab.abertos), n)             # abriu de novo microfone e computador
        self.assertEqual(c.estado_canais()["canais"]["mic"], "ok")
        self.assertTrue(any("reabrindo" in e for e in c.eventos))

    def test_microfone_com_sinal_nunca_dispara_mesmo_com_computador_quieto(self):
        fab = FabricaAudio()
        c, rel, parede = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        for _ in range(90):   # o computador não entrega pacote algum (nada tocando): é normal
            self.passo(c, rel, parede)
        self.assertEqual(fab.renovou, 0)
        self.assertEqual(c.estado_canais()["canais"], {"mic": "ok", "sistema": "ok"})

    def test_reabertura_sem_microfone_vira_falha_e_tenta_de_novo(self):
        fab = FabricaAudio()
        c, rel, parede = nova_captura(fab)
        c.iniciar()
        self.addCleanup(c.parar)
        fab.abertos[0].mudo = True
        fab.mic = {}   # e a reabertura também não acha microfone
        for _ in range(35):
            self.passo(c, rel, parede)
        self.assertEqual(c.estado_canais()["canais"]["mic"], "falhou")
        self.assertTrue(any("microfone" in a for a in c.avisos))
        fab.mic = {"wasapi": "ok"}
        for _ in range(8):   # a cada REABRIR_S tenta de novo
            self.passo(c, rel, parede)
        self.assertEqual(c.estado_canais()["canais"]["mic"], "ok")


# ------------------------------------------------------------------------------------------ controle e rotas
FALAS = [{"inicio": 1.0, "fim": 5.0, "locutor": "Locutor 1", "texto": "Bom dia a todos, vamos começar a reunião de hoje."}]


class BaseControle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.agora = datetime(2026, 12, 1, 10, 0, 0)
        self.jobs: dict = {}
        self.ger = aovivo.Gerenciador(lambda fn, *a: None)
        self.fab = FabricaAudio()

        def executar(job_id, sessao):
            self.jobs[job_id].update(status="pronto", progresso=1.0, falas=[dict(f) for f in FALAS])

        def fabrica(cb):
            return captura.Captura(cb, fabrica=self.fab, passo_s=3600.0, teste_sinal_s=0.3, dormir=lambda s: None)

        self.ctl = controle_mod.Controle(self.ger, executar, self.jobs, lambda fn, *a: fn(*a), self.raiz / "grav", self.raiz / "saida",
                                         fabrica, agora=lambda: self.agora)
        p = mock.patch.dict(os.environ, {"AVEIA_IA": "0", "AVEIA_CONTROLE_GUARDAR_AUDIO": "", "AVEIA_APOS_SAIDA": ""})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.ctl.encerrar)
        self.addCleanup(lambda: self.ctl._pos and self.ctl._pos.update(saida_feita=True))
        self.addCleanup(lambda: [x.liberar() for x in list(self.ger.sessoes.values())])

    def dados(self):
        return {"evento_id": "ev-1", "titulo": "Reunião de Teste", "participantes": [],
                "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()}


class TestControleComMicrofone(BaseControle):
    def test_sem_microfone_iniciar_recusa_e_nao_cria_sessao(self):
        self.fab.mic = {}
        codigo, corpo = self.ctl.iniciar(self.dados())
        self.assertEqual(codigo, 503)
        self.assertEqual((corpo["ok"], corpo["motivo"]), (False, "microfone"))
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")
        self.assertEqual(len(self.ger.sessoes), 0)
        self.assertEqual(list((self.raiz / "grav").glob("*")), [])   # nem WAV nem meta ficaram

    def test_rota_devolve_503_motivo_microfone(self):
        self.fab.mic = {"wasapi": "mudo"}
        with mock.patch.object(aplicacao, "controle", self.ctl):
            cli = TestClient(aplicacao.app, base_url="http://127.0.0.1:8765")
            self.addCleanup(cli.close)
            r = cli.post("/api/controle/iniciar", headers={"X-Aveia-Token": aplicacao.TOKEN_CONTROLE}, json=self.dados())
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json()["motivo"], "microfone")
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")

    def test_painel_expoe_o_estado_real_dos_canais(self):
        self.fab.sistema = False
        codigo, _ = self.ctl.iniciar(self.dados())
        self.assertEqual(codigo, 200)
        p = self.ctl.painel("pag-1")
        self.assertEqual(p["canais"], {"mic": "ok", "sistema": "falhou"})
        self.assertTrue(any("computador" in a for a in p["avisos"]))
        self.assertEqual(p["estado"], "gravando")
        self.assertNotIn("token", str(p).lower())
        self.ctl.parar("manual")

    def test_painel_com_tudo_ok_e_microfone_mudo_depois(self):
        codigo, _ = self.ctl.iniciar(self.dados())
        self.assertEqual(codigo, 200)
        self.assertEqual(self.ctl.painel()["canais"], {"mic": "ok", "sistema": "ok"})
        self.assertEqual(self.ctl.painel()["avisos"], [])
        cap = self.ctl._atual["captura"]
        cap._ultimo_sinal[0] -= 3600.0   # o microfone está sem sinal há muito tempo (relógio da captura)
        self.assertEqual(self.ctl.painel()["canais"]["mic"], "mudo")
        self.ctl.parar("manual")

    def test_eventos_da_captura_vao_para_o_meta_da_saida(self):
        self.fab.mic = {"wasapi": "mudo", "mme": "ok"}
        codigo, corpo = self.ctl.iniciar(self.dados())
        self.assertEqual(codigo, 200)
        self.ctl.parar("manual")
        import time as _t
        fim = _t.time() + 10
        pasta = Path(corpo["pasta_saida"])
        while _t.time() < fim and not (pasta / "concluido.flag").exists():
            _t.sleep(0.05)
        import json
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        self.assertTrue(any("mme" in a for a in meta["avisos_audio"]), meta)


class TestHoraNoLog(unittest.TestCase):
    def test_cada_linha_ganha_data_e_hora(self):
        destino = io.StringIO()
        s = horalog.SaidaComHora(destino, agora=lambda: datetime(2026, 12, 2, 10, 59, 7))
        print("[captura] não abriu o dispositivo 'mic'", file=s, flush=True)
        s.write("meia")
        s.write("-linha\nsegunda\n")
        linhas = destino.getvalue().splitlines()
        self.assertEqual(linhas[0], "2026-12-02 10:59:07 [captura] não abriu o dispositivo 'mic'")
        self.assertEqual(linhas[1], "2026-12-02 10:59:07 meia-linha")   # a hora vem só no começo da linha
        self.assertEqual(linhas[2], "2026-12-02 10:59:07 segunda")
        self.assertEqual(len(linhas), 3)

    def test_instalar_embrulha_uma_vez_e_aceita_fluxo_ausente(self):
        with mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", None):
            horalog.instalar()
            horalog.instalar()
            self.assertIsInstance(sys.stdout, horalog.SaidaComHora)
            self.assertNotIsInstance(sys.stdout._d, horalog.SaidaComHora)
            self.assertIsNone(sys.stderr)


class TestInstancia(unittest.TestCase):
    def test_instancia_traz_pasta_e_pid(self):
        j = TestClient(aplicacao.app, base_url="http://127.0.0.1:8765").get("/api/instancia").json()
        self.assertEqual(j["app"], "aveia")
        self.assertEqual(j["pasta"], aplicacao._id_da_pasta())
        self.assertEqual(j["pid"], os.getpid())


if __name__ == "__main__":
    unittest.main()
