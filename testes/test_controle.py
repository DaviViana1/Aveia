"""Testes offline da gravação automática por controle (captura, sessão de PCM direto, rotas, parada, saída, alinhamento).

    .venv\\Scripts\\python -m unittest testes.test_controle -v

Sem dispositivo de áudio, sem modelo e sem internet: o áudio é PCM sintético, a captura é falsa, o relógio é simulado e a IA
fica desligada (AVEIA_IA=0). Nada é gravado em `saida/` nem em `gravacoes/` do repositório (pastas temporárias).
"""
import json
import os
import sys
import tempfile
import time
import unittest
import wave
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AVEIA_DADOS", tempfile.mkdtemp(prefix="aveia-dados-teste-"))
os.environ["AVEIA_CONTROLE_DIR"] = tempfile.mkdtemp(prefix="aveia-controle-teste-")
from fastapi.testclient import TestClient  # noqa: E402

import app as aplicacao  # noqa: E402
from transcritor import alinhar_teams, aovivo, captura, controle as controle_mod, saida  # noqa: E402

TAXA = captura.TAXA


class Relogio:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class CapturaFalsa:
    """Guarda o callback e deixa o teste empurrar blocos como a captura real faria."""
    ultima = None

    def __init__(self, cb):
        self.cb = cb
        self.iniciada = self.parada = False
        self.pausada = False
        self.pausas = 0
        self.retomadas: list[bool] = []   # o `renovar` de cada retomada
        self.falha_retomar = False
        self.ao_espera = self.ao_erro = None
        CapturaFalsa.ultima = self

    def iniciar(self):
        self.iniciada = True

    def parar(self):
        self.parada = True

    def pausar(self):
        self.pausas += 1
        self.pausada = True

    def retomar(self, renovar=False):
        if self.falha_retomar:
            raise RuntimeError("não reabriu")
        self.retomadas.append(renovar)
        self.pausada = False


def bloco(segundos, e=0.1, d=0.1):
    n = int(segundos * TAXA)
    b = np.zeros((n, 2), dtype=np.float32)
    b[:, 0], b[:, 1] = e, d
    return b.reshape(-1)


# ------------------------------------------------------------------------------------------------ captura
class TestCaptura(unittest.TestCase):
    def test_reamostrador_razao_exata_e_continuidade(self):
        for taxa in (48000, 44100):
            t = np.arange(taxa * 3) / taxa
            x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            r = captura.Reamostrador(taxa)
            saida_ = np.concatenate([r.processar(x[i:i + 4800]) for i in range(0, len(x), 4800)])
            esperado = len(x) * 16000 // taxa
            self.assertLessEqual(esperado - len(saida_), 400, taxa)   # só a folga final (~10 a 25 ms) fica retida
            ref = 0.5 * np.sin(2 * np.pi * 440 * np.arange(len(saida_)) / 16000)
            meio = slice(2000, len(saida_) - 2000)   # fora das bordas do início e do fim
            self.assertLess(float(np.max(np.abs(saida_[meio] - ref[meio]))), 0.02, taxa)   # sem emendas entre pedaços

    def test_preenche_silencio_pelo_relogio(self):
        rel = Relogio()
        inter = captura.Intercalador(rel)
        rel.t += 2.5
        inter.anexar(0, np.full(int(2 * TAXA), 0.3, dtype=np.float32))   # só o microfone entregou (o loopback calou)
        b = inter.coletar()
        self.assertIsNotNone(b)
        self.assertEqual(len(b) // 2, int((2.5 - captura.ATRASO_S) * TAXA))
        self.assertTrue(np.all(b[1::2] == 0.0))
        self.assertTrue(np.all(b[0::2] == np.float32(0.3)))
        self.assertGreater(inter.preenchido[1], 0)
        self.assertEqual(inter.preenchido[0], 0)

    def test_intercala_e_d_alinhados(self):
        rel = Relogio()
        inter = captura.Intercalador(rel)
        rel.t += 2.0
        inter.anexar(0, np.full(2 * TAXA, 0.5, dtype=np.float32))
        inter.anexar(1, np.full(2 * TAXA, -0.25, dtype=np.float32))
        b = inter.coletar()
        self.assertTrue(np.all(b[0::2] == np.float32(0.5)))
        self.assertTrue(np.all(b[1::2] == np.float32(-0.25)))
        self.assertEqual(len(b) % 2, 0)

    def test_sem_bloco_antes_do_tempo_e_deriva_limitada(self):
        rel = Relogio()
        inter = captura.Intercalador(rel)
        rel.t += 0.8
        self.assertIsNone(inter.coletar())   # 0,8 s menos a folga de 0,5 s: pouco para um bloco de 1 s
        inter.anexar(0, np.ones(10 * TAXA, dtype=np.float32))   # canal adiantado demais: o excesso é descartado
        inter.anexar(1, np.ones(10 * TAXA, dtype=np.float32))
        rel.t += 1.0
        inter.coletar()
        self.assertGreater(inter.descartado[0], 0)
        self.assertLessEqual(len(inter._buf[0]), int(captura.MANTER_S * TAXA))

    def test_energia_do_canal_do_computador(self):
        b = bloco(1.0, e=0.5, d=0.0)
        self.assertLess(captura.rms(b[1::2]), captura.LIMIAR_RMS_SILENCIO)
        self.assertGreater(captura.rms(b[0::2]), 0.4)


# ------------------------------------------------------------------------------------------- sessão direta
class TestSessaoDireta(unittest.TestCase):
    def test_anexar_pcm_sem_decodificador_e_wav_em_disco(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ger = aovivo.Gerenciador(lambda fn, *a: None)   # nada roda na fila: só a recepção
            s = ger.criar_direta(Path(tmp) / "a.wav", "pt")
            self.addCleanup(s.liberar)
            self.assertTrue(s.estereo and s.pcm_direto)
            s.anexar_pcm(bloco(3.0, e=0.2, d=0.4))
            self.assertEqual(s.pcm.n, 3 * TAXA)
            e, d = s.pcm.canais()
            self.assertAlmostEqual(float(e[0]), 0.2, places=5)
            self.assertAlmostEqual(float(d[0]), 0.4, places=5)
            s.marcar_fim()
            s.anexar_pcm(bloco(1.0))   # depois do fim: ignorado
            self.assertEqual(s.pcm.n, 3 * TAXA)
            self.assertTrue(s._eof.is_set())
            with wave.open(str(s.arquivo), "rb") as w:
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getnframes()), (2, TAXA, 3 * TAXA))
            outra = aovivo.Sessao("x", Path(tmp) / "b.webm", "pt", None, lambda *a: None)
            self.addCleanup(outra.liberar)
            with self.assertRaises(aovivo.AoVivoIndisponivel):
                outra.anexar_pcm(bloco(0.1))
            s.liberar()
            outra.liberar()


# --------------------------------------------------------------------------------------------- controle
FALAS = [{"inicio": 1.0, "fim": 5.0, "locutor": "Locutor 1", "texto": "Bom dia a todos, vamos começar a reunião de hoje."},
         {"inicio": 6.0, "fim": 9.0, "locutor": "Locutor 2", "texto": "Bom dia, tenho os números do projeto prontos aqui."}]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        self.rel = Relogio()
        self.agora = datetime(2026, 12, 1, 10, 0, 0)
        self.jobs: dict = {}
        self.ger = aovivo.Gerenciador(lambda fn, *a: None)

        def executar(job_id, sessao):   # no lugar da transcrição: entrega as falas prontas
            self.jobs[job_id].update(status="pronto", progresso=1.0, falas=[dict(f) for f in FALAS])

        self.ctl = controle_mod.Controle(self.ger, executar, self.jobs, lambda fn, *a: fn(*a), self.raiz / "grav", self.raiz / "saida",
                                         CapturaFalsa, agora=lambda: self.agora, relogio=self.rel)
        # AVEIA_APOS_SAIDA vazio: o ambiente do usuário pode ter o comando real, que não pode rodar sobre pastas de teste
        p = mock.patch.dict(os.environ, {"AVEIA_IA": "0", "AVEIA_CONTROLE_GUARDAR_AUDIO": "", "AVEIA_APOS_SAIDA": ""})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.ctl.encerrar)
        self.addCleanup(lambda: self.ctl._pos and self.ctl._pos.update(saida_feita=True))   # solta a espera da thread de pós-processamento
        self.addCleanup(lambda: [x.liberar() for x in list(self.ger.sessoes.values())])

    def iniciar(self, fim_min=60):
        return self.ctl.iniciar({"evento_id": "ev-1", "titulo": "Reunião de Teste", "participantes": [{"nome": "Ana Teste", "email": "ana@exemplo.test"}],
                                 "fim_previsto": (self.agora + timedelta(minutes=fim_min)).isoformat()})

    def esperar_flag(self, pasta, limite=10.0):
        fim = time.time() + limite
        while time.time() < fim and not (Path(pasta) / "concluido.flag").exists():
            time.sleep(0.05)
        return (Path(pasta) / "concluido.flag").exists()


class TestRotas(Base):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(aplicacao, "controle", self.ctl)
        p.start()
        self.addCleanup(p.stop)
        self.cli = TestClient(aplicacao.app, base_url="http://127.0.0.1:8765")
        self.addCleanup(self.cli.close)
        self.h = {"X-Aveia-Token": aplicacao.TOKEN_CONTROLE}

    def test_sem_token_ou_token_errado_401(self):
        for metodo, rota in (("get", "estado"), ("post", "iniciar"), ("post", "parar")):
            self.assertEqual(getattr(self.cli, metodo)(f"/api/controle/{rota}").status_code, 401, rota)
            self.assertEqual(getattr(self.cli, metodo)(f"/api/controle/{rota}", headers={"X-Aveia-Token": "errado"}).status_code, 401, rota)
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")

    def test_estado_iniciar_parar_com_token(self):
        self.assertEqual(self.cli.get("/api/controle/estado", headers=self.h).json()["estado"], "ocioso")
        r = self.cli.post("/api/controle/iniciar", headers=self.h, json={
            "evento_id": "ev-1", "titulo": "Reunião de Teste", "participantes": [], "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["ok"] and r.json()["pasta_saida"].endswith("reuniao-de-teste"))
        est = self.cli.get("/api/controle/estado", headers=self.h).json()
        self.assertEqual((est["estado"], est["evento_id"], est["titulo"]), ("gravando", "ev-1", "Reunião de Teste"))
        self.assertTrue(CapturaFalsa.ultima.iniciada)
        self.assertEqual(self.cli.post("/api/controle/parar", headers=self.h, json={}).json()["ok"], True)
        self.assertTrue(CapturaFalsa.ultima.parada)
        self.assertTrue(self.esperar_flag(r.json()["pasta_saida"]))

    def test_dupla_gravacao_409(self):
        corpo = {"evento_id": "ev-1", "titulo": "A", "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()}
        self.assertEqual(self.cli.post("/api/controle/iniciar", headers=self.h, json=corpo).status_code, 200)
        r = self.cli.post("/api/controle/iniciar", headers=self.h, json={**corpo, "evento_id": "ev-2"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual((r.json()["motivo"], r.json()["evento_id"]), ("ja-gravando", "ev-1"))

    def test_painel_sem_token_so_com_campos_permitidos(self):
        self.assertEqual(self.cli.get("/api/controle/painel").json()["estado"], "ocioso")
        self.cli.post("/api/controle/iniciar", headers=self.h, json={
            "evento_id": "ev-1", "titulo": "Reunião de Teste", "participantes": [{"nome": "Ana", "email": "ana@exemplo.test"}],
            "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()})
        self.agora += timedelta(seconds=75)
        r = self.cli.get("/api/controle/painel")
        self.assertEqual(r.status_code, 200)
        p = r.json()
        self.assertEqual(set(p), {"estado", "titulo", "inicio", "fim_previsto", "segundos", "evento_id", "sessao", "job", "assumida", "minha",
                                  "pausado", "motivo_pausa", "canais", "avisos", "mic_nome", "mic_caiu_no_padrao"})
        self.assertEqual((p["pausado"], p["motivo_pausa"]), (False, None))
        self.assertEqual((p["estado"], p["titulo"], p["segundos"]), ("gravando", "Reunião de Teste", 75))
        self.assertEqual((p["evento_id"], p["job"], p["assumida"]), ("ev-1", None, False))
        self.assertEqual(p["sessao"], list(self.ger.sessoes)[0])
        self.assertNotIn("ana@exemplo.test", r.text)

    def test_parar_tela_exige_origin_local(self):
        self.cli.post("/api/controle/iniciar", headers=self.h, json={"evento_id": "e", "titulo": "A", "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()})
        self.assertEqual(self.cli.post("/api/controle/parar-tela").status_code, 403)   # sem Origin
        self.assertEqual(self.cli.post("/api/controle/parar-tela", headers={"Origin": "http://127.0.0.1:3000"}).status_code, 403)
        self.assertEqual(self.cli.post("/api/controle/parar-tela", headers={"Origin": "https://exemplo.com"}).status_code, 403)
        self.assertEqual(self.ctl.estado()["estado"], "gravando")
        r = self.cli.post("/api/controle/parar-tela", headers={"Origin": "http://127.0.0.1:8765"})
        self.assertEqual((r.status_code, r.json()["ok"]), (200, True))
        self.assertNotEqual(self.ctl.estado()["estado"], "gravando")

    def test_iniciar_409_com_gravacao_da_tela(self):
        s = self.ger.criar(self.raiz / "tela.wav", "pt", None)
        self.assertIsNotNone(s)
        r = self.cli.post("/api/controle/iniciar", headers=self.h, json={"evento_id": "e", "titulo": "A", "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()})
        self.assertEqual((r.status_code, r.json()["motivo"]), (409, "tela-gravando"))
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")

    # ---- a tela assume a gravação ------------------------------------------------------------------------
    ORIGEM = {"Origin": "http://127.0.0.1:8765"}

    def iniciar_http(self, evento="ev-1"):
        r = self.cli.post("/api/controle/iniciar", headers=self.h, json={
            "evento_id": evento, "titulo": "Reunião de Teste", "participantes": [{"nome": "Ana Teste", "email": "ana@exemplo.test"}],
            "usuario": "Davi", "fim_previsto": (self.agora + timedelta(hours=1)).isoformat()})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_assumir_primeira_aceita_segunda_409_sem_origin_403(self):
        ini = self.iniciar_http()
        sessao = ini["sessao"]
        self.assertEqual(self.cli.post("/api/controle/assumir", json={"sessao": sessao, "pagina": "a"}).status_code, 403)   # sem Origin
        r = self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": sessao, "pagina": "a"})
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        self.assertEqual((j["evento_id"], j["titulo"], j["participantes"], j["usuario"]), ("ev-1", "Reunião de Teste", ["Ana Teste"], "Davi"))
        self.assertNotIn("ana@exemplo.test", r.text)
        self.assertEqual(self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": sessao, "pagina": "b"}).status_code, 409)
        self.assertEqual(self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": sessao, "pagina": "a"}).status_code, 200)   # recarregar
        self.assertEqual(self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": "outra", "pagina": "a"}).status_code, 404)
        self.assertTrue(self.cli.get("/api/controle/painel").json()["assumida"])
        self.rel.t += controle_mod.DONO_SUMIDO_S + 1   # a dona sumiu: outra página pode assumir
        self.assertEqual(self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": sessao, "pagina": "b"}).status_code, 200)

    def test_pausar_e_continuar_exigem_token(self):
        self.iniciar_http()
        for rota in ("pausar", "continuar"):
            self.assertEqual(self.cli.post(f"/api/controle/{rota}").status_code, 401, rota)
            self.assertEqual(self.cli.post(f"/api/controle/{rota}", headers={"X-Aveia-Token": "errado"}).status_code, 401, rota)
        self.assertFalse(self.ctl.estado()["pausado"])
        r = self.cli.post("/api/controle/pausar", headers=self.h)
        self.assertEqual((r.status_code, r.json()["estado"], r.json()["motivo_pausa"]), (200, "pausado", "manual"))
        self.assertTrue(self.cli.get("/api/controle/estado", headers=self.h).json()["pausado"])
        p = self.cli.get("/api/controle/painel").json()
        self.assertEqual((p["estado"], p["pausado"], p["motivo_pausa"]), ("gravando", True, "manual"))
        r = self.cli.post("/api/controle/continuar", headers=self.h)
        self.assertEqual((r.status_code, r.json()["estado"]), (200, "gravando"))
        self.assertFalse(self.cli.get("/api/controle/painel").json()["pausado"])

    def test_pausar_tela_e_continuar_tela_exigem_origin_local(self):
        self.iniciar_http()
        for rota in ("pausar-tela", "continuar-tela"):
            self.assertEqual(self.cli.post(f"/api/controle/{rota}").status_code, 403, rota)   # sem Origin
            self.assertEqual(self.cli.post(f"/api/controle/{rota}", headers={"Origin": "https://exemplo.com"}).status_code, 403, rota)
        self.assertFalse(self.ctl.estado()["pausado"])
        r = self.cli.post("/api/controle/pausar-tela", headers=self.ORIGEM)
        self.assertEqual((r.status_code, r.json()["estado"], r.json()["motivo_pausa"]), (200, "pausado", "tela"))
        self.assertEqual(self.cli.get("/api/controle/painel").json()["motivo_pausa"], "tela")
        r = self.cli.post("/api/controle/continuar-tela", headers=self.ORIGEM)
        self.assertEqual((r.status_code, r.json()["estado"]), (200, "gravando"))

    def test_pausar_sem_gravacao_404(self):
        self.assertEqual(self.cli.post("/api/controle/pausar", headers=self.h).status_code, 404)
        self.assertEqual(self.cli.post("/api/controle/continuar-tela", headers=self.ORIGEM).status_code, 404)

    def test_parar_devolve_job(self):
        self.iniciar_http()
        r = self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        self.assertEqual(r.status_code, 200)
        job = r.json()["job"]
        self.assertTrue(job.startswith("controle-") and job in self.jobs)
        self.assertEqual(self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM).json()["job"], job)   # repetido: o mesmo job

    def test_painel_expoe_o_job_depois_da_parada_automatica(self):
        self.iniciar_http()
        self.ctl.parar("silencio")
        p = self.cli.get("/api/controle/painel").json()
        self.assertTrue(p["job"].startswith("controle-"))
        self.assertIsNone(p["sessao"])

    def test_servidor_nao_posprocessa_quando_assumido(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        with mock.patch.object(self.ctl, "nomear_e_resumir", side_effect=AssertionError("o servidor processou")):
            self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
            time.sleep(0.6)
            self.assertFalse((Path(ini["pasta_saida"]) / "concluido.flag").exists())
            self.assertEqual(self.ctl.estado()["estado"], "processando")

    def test_pagina_que_some_cai_na_reserva_do_servidor(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        time.sleep(0.4)
        self.assertFalse((Path(ini["pasta_saida"]) / "concluido.flag").exists())
        self.rel.t += controle_mod.PAGINA_SUMIU_S + 1
        self.assertTrue(self.esperar_flag(ini["pasta_saida"]))
        meta = json.loads((Path(ini["pasta_saida"]) / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["processado_por"], "servidor")

    def test_consulta_do_painel_mantem_a_pagina_viva(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        for _ in range(3):
            self.rel.t += 40
            self.cli.get("/api/controle/painel?pagina=a")
            time.sleep(0.3)
        self.assertFalse((Path(ini["pasta_saida"]) / "concluido.flag").exists())   # 120 s no total, mas a página consultou sempre

    def corpo_saida(self, **extra):
        return {"evento_id": "ev-1", "pagina": "a", "titulo": "Título final da tela", "ia": True,
                "falas": [dict(f) for f in FALAS], "locutores": {"Locutor 1": "Davi", "Locutor 2": "Ana Teste"},
                "resumo": {"resumo": "Resumo da tela.", "topicos": ["Ponto A"], "decisoes": ["Decisão B"],
                           "acoes": [{"tarefa": "Fazer C", "responsavel": "Ana Teste", "prazo": "sexta"}]}, **extra}

    def test_saida_da_pagina_grava_a_pasta_com_flag_por_ultimo_e_recusa_a_segunda(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.assertEqual(self.cli.post("/api/controle/saida", json=self.corpo_saida()).status_code, 403)   # sem Origin
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        pasta = Path(ini["pasta_saida"])
        ordem = []
        real = saida._atomico

        def espiao(destino, conteudo):
            ordem.append(destino.name)
            real(destino, conteudo)

        with mock.patch.object(saida, "_atomico", espiao):
            r = self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(ordem[-1], "concluido.flag")
        self.assertTrue((pasta / "concluido.flag").exists())
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["titulo"], meta["ia"], meta["processado_por"], meta["locutores"]["Locutor 2"]), ("Título final da tela", True, "tela", "Ana Teste"))
        self.assertIn("] Ana Teste: Bom dia, tenho", (pasta / "transcricao.md").read_text(encoding="utf-8"))
        self.assertEqual(json.loads((pasta / "falas.json").read_text(encoding="utf-8"))[1]["locutor"], "Locutor 2")   # rótulos originais
        resumo = (pasta / "resumo.md").read_text(encoding="utf-8")
        for trecho in ("## Resumo\nResumo da tela.", "- Ponto A", "- Decisão B", "- Fazer C (Ana Teste) (sexta)"):
            self.assertIn(trecho, resumo)
        # segunda saída do mesmo evento: recusada; a pasta não muda
        antes = (pasta / "meta.json").read_text(encoding="utf-8")
        r2 = self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida(titulo="Outro"))
        self.assertEqual((r2.status_code, r2.json()["motivo"]), (409, "saida-ja-gravada"))
        self.assertEqual((pasta / "meta.json").read_text(encoding="utf-8"), antes)
        self.assertTrue(self.ctl._eventos_gravados)
        for _ in range(40):
            if self.ctl.estado()["estado"] == "ocioso":
                break
            time.sleep(0.05)
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")

    def test_saida_nao_vira_duas_com_a_reserva(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        self.rel.t += controle_mod.PAGINA_SUMIU_S + 1
        self.assertTrue(self.esperar_flag(ini["pasta_saida"]))   # a reserva gravou
        r = self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida())
        self.assertEqual((r.status_code, r.json()["motivo"]), (409, "saida-ja-gravada"))

    def test_saida_sem_gravacao_ou_de_outra_pagina(self):
        self.assertEqual(self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida()).status_code, 404)
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        self.assertEqual(self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida(pagina="b")).status_code, 403)
        self.assertEqual(self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida(falas=[{"x": 1}])).status_code, 400)
        self.assertFalse((Path(ini["pasta_saida"]) / "concluido.flag").exists())

    def test_desistir_passa_para_a_reserva_do_servidor(self):
        ini = self.iniciar_http()
        self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
        self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
        r = self.cli.post("/api/controle/saida", headers=self.ORIGEM, json={"evento_id": "ev-1", "pagina": "a", "desistir": True})
        self.assertEqual(r.json(), {"ok": True, "desistiu": True})
        self.assertTrue(self.esperar_flag(ini["pasta_saida"]))
        self.assertEqual(json.loads((Path(ini["pasta_saida"]) / "meta.json").read_text(encoding="utf-8"))["processado_por"], "servidor")

    def test_pagina_aberta_no_estado(self):
        self.assertIs(self.cli.get("/api/controle/estado", headers=self.h).json()["pagina_aberta"], False)
        # consulta sem identificação (aba antiga ou script) não conta como página aberta
        self.cli.get("/api/controle/painel")
        self.assertIs(self.cli.get("/api/controle/estado", headers=self.h).json()["pagina_aberta"], False)
        self.cli.get("/api/controle/painel?pagina=aba1")
        self.assertIs(self.cli.get("/api/controle/estado", headers=self.h).json()["pagina_aberta"], True)
        self.rel.t += controle_mod.PAGINA_ABERTA_S + 1
        self.assertIs(self.cli.get("/api/controle/estado", headers=self.h).json()["pagina_aberta"], False)

    def test_apos_saida_roda_uma_vez_com_a_pasta(self):
        marca = self.raiz / "marca.txt"
        script = self.raiz / "apos.py"
        script.write_text("import os\nopen(os.environ['MARCA'], 'a').write(os.environ['AVEIA_SAIDA_PASTA'] + '\\n')\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"AVEIA_APOS_SAIDA": f'"{sys.executable}" "{script}"', "MARCA": str(marca)}):
            ini = self.iniciar_http()
            self.cli.post("/api/controle/assumir", headers=self.ORIGEM, json={"sessao": ini["sessao"], "pagina": "a"})
            self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
            self.assertEqual(self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida()).status_code, 200)
            self.assertEqual(self.cli.post("/api/controle/saida", headers=self.ORIGEM, json=self.corpo_saida()).status_code, 409)
            fim = time.time() + 15
            while time.time() < fim and not marca.exists():
                time.sleep(0.1)
            time.sleep(1.0)   # uma segunda execução (indevida) teria tempo de aparecer
        self.assertEqual(marca.read_text(encoding="utf-8").splitlines(), [ini["pasta_saida"]])

    def test_apos_saida_que_falha_so_vai_para_o_log(self):
        with mock.patch.dict(os.environ, {"AVEIA_APOS_SAIDA": "x"}), mock.patch("subprocess.Popen", side_effect=OSError("sem comando")):
            ini = self.iniciar_http()
            self.cli.post("/api/controle/parar-tela", headers=self.ORIGEM)
            self.assertTrue(self.esperar_flag(ini["pasta_saida"]))   # a saída existe mesmo com o comando falhando

    def test_delete_aovivo_nao_derruba_a_sessao_do_controle(self):
        ini = self.iniciar_http()
        with mock.patch.object(aplicacao, "aovivo_sessoes", self.ger):
            self.assertEqual(self.cli.delete(f"/api/aovivo/{ini['sessao']}").json().get("controlada"), True)
        self.assertIn(ini["sessao"], self.ger.sessoes)

    def test_fim_previsto_invalido_400(self):
        r = self.cli.post("/api/controle/iniciar", headers=self.h, json={"evento_id": "x", "fim_previsto": "amanhã"})
        self.assertEqual(r.status_code, 400)


class TestParada(Base):
    def alimentar(self, segundos, d):
        """Empurra áudio pelo callback da captura (1 s por bloco), com o canal D no nível `d`."""
        for _ in range(int(segundos)):
            CapturaFalsa.ultima.cb(bloco(1.0, e=0.1, d=d), captura.rms(bloco(1.0, d=d)[1::2]), 0.1)

    def test_nao_para_antes_do_fim_previsto(self):
        self.assertEqual(self.iniciar(fim_min=60)[0], 200)
        self.alimentar(700, d=0.0)   # silêncio longo, mas ainda antes do fim
        self.assertIsNone(self.ctl.tick())
        self.assertEqual(self.ctl.estado()["estado"], "gravando")

    def test_para_por_silencio_depois_do_fim(self):
        self.iniciar(fim_min=60)
        self.alimentar(5, d=0.3)
        self.alimentar(601, d=0.0)
        self.agora += timedelta(minutes=61)
        self.assertEqual(self.ctl.tick(), "silencio")
        self.assertTrue(CapturaFalsa.ultima.parada)

    def test_som_no_computador_zera_a_contagem_do_silencio(self):
        self.iniciar(fim_min=1)
        self.alimentar(500, d=0.0)
        self.alimentar(2, d=0.3)
        self.alimentar(200, d=0.0)
        self.agora += timedelta(minutes=2)
        self.assertIsNone(self.ctl.tick())   # só 200 s de silêncio seguido

    def test_para_por_horario_limite(self):
        self.iniciar(fim_min=60)
        self.alimentar(5, d=0.3)   # ainda há som: o silêncio não manda parar
        self.agora += timedelta(minutes=89)
        self.assertIsNone(self.ctl.tick())
        self.agora += timedelta(minutes=2)   # 91 min: passou de fim_previsto + 30 min
        self.assertEqual(self.ctl.tick(), "limite")

    def test_parada_manual_gera_a_saida_com_flag_e_sem_ia(self):
        _, r = self.iniciar()
        self.alimentar(3, d=0.2)
        self.agora += timedelta(minutes=5)
        self.ctl.parar("manual")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))
        pasta = Path(r["pasta_saida"])
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        self.assertIs(meta["ia"], False)
        self.assertEqual((meta["evento_id"], meta["origem_nomes"]), ("ev-1", "canal+pistas"))
        self.assertEqual(meta["locutores"], {"Locutor 1": None, "Locutor 2": None})
        self.assertAlmostEqual(meta["duracao_s"], 3.0, places=1)
        self.assertIn("[00:00:01] Locutor 1: Bom dia", (pasta / "transcricao.md").read_text(encoding="utf-8"))
        resumo = (pasta / "resumo.md").read_text(encoding="utf-8")
        for secao in ("## Resumo", "## Pontos-chave", "## Decisões", "## Próximos passos"):
            self.assertIn(secao, resumo)
        self.assertFalse(list(pasta.glob("*.tmp")))
        self.assertFalse(list((self.raiz / "grav").glob("*.wav")))   # sucesso: o áudio não fica no disco
        self.assertEqual(self.ctl.estado()["estado"], "ocioso")

    def test_ia_desligada_nao_chama_nada(self):
        g = {"titulo": "T", "participantes": [{"nome": "Ana Teste", "email": ""}], "usuario": "", "duracao_s": 9}
        with mock.patch("transcritor.resumo.gerar_resumo", side_effect=AssertionError("chamou a IA")), \
                mock.patch("transcritor.locutores.identificar", side_effect=AssertionError("chamou a IA")):
            nomes, origem, usou, resumo, _ = self.ctl.nomear_e_resumir(g, [dict(f) for f in FALAS])
        self.assertEqual((usou, resumo, origem), (False, None, "canal+pistas"))
        self.assertEqual(nomes, {"Locutor 1": None, "Locutor 2": None})


# ---------------------------------------------------------------------------------------------- saída
# ------------------------------------------------------------------------------------- captura: pausa e espera
class DispositivoFalso:
    def __init__(self, nome):
        self.nome, self.taxa = nome, TAXA
        self.fechado = False

    def ler(self):
        return np.zeros(0, dtype=np.float32)

    def vivo(self):
        return not self.fechado

    def fechar(self):
        self.fechado = True


class FabricaFalsa:
    def __init__(self):
        self.abertos: list[DispositivoFalso] = []
        self.renovou = 0
        self.falha_renovar = False

    def abrir(self, tipo, modo="wasapi"):
        d = DispositivoFalso(tipo)
        self.abertos.append(d)
        return d

    def padroes(self):
        return {"mic": "a", "saida": "b"}

    def renovar(self):
        if self.falha_renovar:
            raise OSError("PortAudio não reiniciou")
        self.renovou += 1

    def encerrar(self):
        pass


class TestCapturaPausa(unittest.TestCase):
    def setUp(self):
        self.rel, self.parede = Relogio(500.0), Relogio(1_700_000_000.0)
        self.fab = FabricaFalsa()
        self.blocos: list[int] = []
        self.c = captura.Captura(lambda pcm, d, e: self.blocos.append(len(pcm)), relogio=self.rel, fabrica=self.fab,
                                 passo_s=3600.0, parede=self.parede, teste_sinal_s=0)   # passo enorme: o laço dorme, o teste chama `_passo_laco`
        self.c.iniciar()
        self.addCleanup(self.c.parar)
        self.esperas: list[float] = []
        self.erros: list[str] = []
        self.c.ao_espera = lambda salto: (self.esperas.append(salto) or True)
        self.c.ao_erro = lambda motivo, e: self.erros.append(motivo)

    def passo(self, s, parede=None):
        self.rel.t += s
        self.parede.t += s if parede is None else parede
        self.c._passo_laco()

    def test_volta_normal_nao_e_espera(self):
        for _ in range(8):
            self.passo(0.25)
        self.assertEqual((self.esperas, self.erros), ([], []))

    def test_salto_do_relogio_de_parede_vira_pausa_e_reabre_com_renovar(self):
        self.passo(0.25)
        antes = len(self.fab.abertos)
        self.passo(0.25, parede=3600.0)   # o PC dormiu 1 h: o monotônico quase não andou, o de parede saltou
        self.assertEqual(len(self.esperas), 1)
        self.assertGreater(self.esperas[0], 3000)
        self.assertEqual(self.fab.renovou, 1)                 # renovou o PortAudio antes de reabrir
        self.assertEqual(len(self.fab.abertos), antes + 2)    # reabriu microfone e computador
        self.assertFalse(self.c.pausada)

    def test_volta_do_laco_que_demorou_demais_tambem_e_espera(self):
        self.passo(30.0)   # os dois relógios andaram 30 s numa só volta
        self.assertEqual(len(self.esperas), 1)

    def test_dono_manda_parar_a_captura_fica_parada(self):
        self.c.ao_espera = lambda salto: (self.esperas.append(salto) or False)
        self.passo(0.25, parede=600.0)
        self.assertTrue(self.c.pausada)
        self.assertEqual(self.fab.renovou, 0)
        self.passo(1.0)   # parada: não lê nem entrega nada
        self.assertEqual(self.blocos, [])

    def test_falha_ao_reabrir_avisa_o_dono_sem_levantar(self):
        self.fab.falha_renovar = True
        self.passo(0.25, parede=600.0)   # não pode propagar
        self.assertEqual(self.erros, ["erro-retomada"])

    def test_pausa_manual_ignora_espera_e_nao_entrega_bloco(self):
        self.c.pausar(entregar_resto=False)
        self.assertTrue(self.c.pausada)
        self.passo(0.25, parede=600.0)
        self.assertEqual(self.esperas, [])
        self.assertTrue(self.c.pausada)   # a pausa de quem pediu continua
        self.assertEqual(self.blocos, [])

    def test_retomar_recomeca_o_relogio_e_nao_preenche_o_tempo_parado(self):
        self.c.pausar(entregar_resto=False)
        self.rel.t += 100.0
        self.parede.t += 100.0
        self.c.retomar()
        self.assertFalse(self.c.pausada)
        self.rel.t += 1.6   # 1,6 s menos a folga de 0,5 s = 1,1 s de áudio, e não 100 s de silêncio
        bloco_ = self.c.inter.coletar()
        self.assertIsNotNone(bloco_)
        self.assertAlmostEqual(len(bloco_) / 2 / TAXA, 1.1, places=2)

    def test_parar_em_pausa_nao_entrega_silencio_do_tempo_parado(self):
        self.c.pausar(entregar_resto=False)
        self.rel.t += 500.0
        self.parede.t += 500.0
        self.c.parar()
        self.assertEqual(self.blocos, [])

    def test_excecao_que_escapa_do_laco_avisa_o_dono(self):
        class Grave(BaseException):
            pass

        c = captura.Captura(lambda *a: None, relogio=self.rel, fabrica=FabricaFalsa(), passo_s=0.01, parede=self.parede, teste_sinal_s=0)
        avisos = []
        c.ao_erro = lambda motivo, e: avisos.append((motivo, type(e).__name__))
        c.iniciar()
        self.addCleanup(c.parar)
        with mock.patch.object(c, "_passo_laco", side_effect=Grave("boom")):
            c._fio.join(timeout=3)
        self.assertEqual(avisos, [("erro", "Grave")])


# ------------------------------------------------------------------------------- controle: pausa e espera
class TestPausa(Base):
    def alimentar(self, segundos, d=0.1):
        for _ in range(int(segundos)):
            CapturaFalsa.ultima.cb(bloco(1.0, e=0.1, d=d), captura.rms(bloco(1.0, d=d)[1::2]), 0.1)

    def esperar(self, cond, limite=5.0):
        fim = time.time() + limite
        while time.time() < fim and not cond():
            time.sleep(0.02)
        return cond()

    def test_pausar_e_continuar_na_mesma_sessao_e_no_mesmo_arquivo(self):
        self.iniciar()
        g = self.ctl._atual
        sessao, arquivo = g["sessao"], g["sessao"].arquivo
        self.alimentar(3)
        c, r = self.ctl.pausar("manual")
        self.assertEqual((c, r["estado"], r["motivo_pausa"]), (200, "pausado", "manual"))
        self.assertTrue(CapturaFalsa.ultima.pausada)
        e = self.ctl.estado()
        self.assertEqual((e["estado"], e["pausado"], e["motivo_pausa"]), ("gravando", True, "manual"))
        self.alimentar(5)   # em pausa nada entra
        self.assertEqual(sessao.pcm.n, 3 * TAXA)
        self.assertEqual(self.ctl.pausar("tela")[1]["motivo_pausa"], "manual")   # idempotente: não troca o motivo
        self.assertEqual(CapturaFalsa.ultima.pausas, 1)
        c, r = self.ctl.continuar("manual")
        self.assertEqual((c, r["estado"]), (200, "gravando"))
        self.assertEqual(self.ctl.continuar()[1]["estado"], "gravando")   # idempotente
        self.assertEqual(CapturaFalsa.ultima.retomadas, [False])
        self.alimentar(2)
        self.assertEqual(sessao.pcm.n, 5 * TAXA)
        self.assertIs(self.ctl._atual["sessao"], sessao)
        self.assertEqual(sessao.arquivo, arquivo)
        self.assertEqual(len(self.ger.sessoes), 1)
        self.assertFalse(self.ctl.estado()["pausado"])

    def test_sem_gravacao_404(self):
        self.assertEqual(self.ctl.pausar("manual")[0], 404)
        self.assertEqual(self.ctl.continuar("manual")[0], 404)

    def test_contador_do_painel_nao_avanca_em_pausa(self):
        self.iniciar()
        self.agora += timedelta(seconds=10)
        self.ctl.pausar("tela")
        self.agora += timedelta(seconds=100)
        self.assertEqual(self.ctl.painel()["segundos"], 10)
        self.ctl.continuar("tela")
        self.agora += timedelta(seconds=5)
        self.assertEqual(self.ctl.painel()["segundos"], 15)

    def test_duracao_final_exclui_o_tempo_pausado(self):
        _, r = self.iniciar()
        self.alimentar(4)
        self.ctl.pausar("manual")
        self.agora += timedelta(minutes=20)
        self.ctl.continuar("manual")
        self.alimentar(2)
        self.ctl.parar("manual")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))
        meta = json.loads((Path(r["pasta_saida"]) / "meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(meta["duracao_s"], 6.0, places=1)

    def test_silencio_congelado_em_pausa(self):
        self.iniciar(fim_min=60)
        self.alimentar(500, d=0.0)
        self.ctl.pausar("manual")
        self.alimentar(300, d=0.0)   # em pausa: não conta
        self.assertAlmostEqual(self.ctl._atual["silencio_s"], 500.0, places=1)
        self.agora += timedelta(minutes=61)   # depois do fim previsto
        self.assertIsNone(self.ctl.tick())    # em pausa o silêncio não para a gravação
        self.ctl.continuar("manual")
        self.alimentar(101, d=0.0)
        self.assertEqual(self.ctl.tick(), "silencio")

    def test_limite_ainda_vale_em_pausa(self):
        self.iniciar(fim_min=60)
        self.ctl.pausar("manual")
        self.agora += timedelta(minutes=89)
        self.assertIsNone(self.ctl.tick())
        self.agora += timedelta(minutes=2)
        self.assertEqual(self.ctl.tick(), "limite")
        self.assertTrue(CapturaFalsa.ultima.parada)

    def test_espera_dentro_do_horario_continua_sozinha(self):
        self.iniciar(fim_min=60)
        self.alimentar(3)
        cap = CapturaFalsa.ultima
        self.agora += timedelta(minutes=45)   # o PC dormiu 45 min, ainda antes do fim previsto
        self.assertTrue(cap.ao_espera(2700.0))
        e = self.ctl.estado()
        self.assertEqual((e["estado"], e["pausado"]), ("gravando", False))
        self.assertAlmostEqual(self.ctl._atual["pausa_total_s"], 45 * 60, delta=2)   # a pausa conta desde o último bloco
        self.assertEqual(self.ctl._atual["sessao"].pcm.n, 3 * TAXA)
        self.alimentar(2)
        self.assertEqual(self.ctl._atual["sessao"].pcm.n, 5 * TAXA)

    def test_espera_no_limite_ainda_dentro_dos_30_min_continua(self):
        self.iniciar(fim_min=10)
        self.agora += timedelta(minutes=35)
        self.assertTrue(CapturaFalsa.ultima.ao_espera(2000.0))

    def test_espera_depois_do_horario_encerra_com_motivo_espera(self):
        _, r = self.iniciar(fim_min=60)
        self.alimentar(3)
        cap = CapturaFalsa.ultima
        self.agora += timedelta(minutes=95)   # passou de fim_previsto + 30 min
        self.assertFalse(cap.ao_espera(5700.0))
        self.assertTrue(self.esperar(lambda: self.ctl._atual is None))
        self.assertEqual(self.ctl._pos["motivo_parada"], "espera")
        self.assertTrue(cap.parada)
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))

    def test_erro_ao_reabrir_pela_captura_gera_nota_com_o_que_existe(self):
        _, r = self.iniciar()
        self.alimentar(3)
        CapturaFalsa.ultima.ao_erro("erro-retomada", OSError("sem dispositivo"))   # nada pode levantar
        self.assertTrue(self.esperar(lambda: self.ctl._atual is None))
        self.assertEqual(self.ctl._pos["motivo_parada"], "erro-retomada")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))
        self.assertIn("OSError", self.ctl.ultimo_erro)

    def test_continuar_que_nao_reabre_para_com_erro_retomada(self):
        _, r = self.iniciar()
        self.alimentar(3)
        self.ctl.pausar("manual")
        CapturaFalsa.ultima.falha_retomar = True
        c, corpo = self.ctl.continuar("manual")   # não levanta
        self.assertEqual((c, corpo["motivo"]), (500, "retomada-falhou"))
        self.assertEqual(self.ctl._pos["motivo_parada"], "erro-retomada")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))

    def test_retomada_depois_da_espera_renova_o_portaudio(self):
        self.iniciar()
        self.ctl.pausar("manual")
        self.ctl._atual["motivo_pausa"] = "espera"
        self.ctl.continuar("manual")
        self.assertEqual(CapturaFalsa.ultima.retomadas, [True])

    def test_excecao_no_vigia_para_a_gravacao_com_motivo_erro(self):
        with mock.patch.object(controle_mod, "VIGIA_S", 0.02), mock.patch.object(self.ctl, "tick", side_effect=RuntimeError("boom")):
            _, r = self.iniciar()
            self.assertTrue(self.esperar(lambda: self.ctl._atual is None))
        self.assertEqual(self.ctl._pos["motivo_parada"], "erro")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))


# ------------------------------------------------------------------------------------- cabeçalho do .wav
class TestCabecalhoWav(unittest.TestCase):
    def test_cabecalho_valido_no_meio_da_gravacao_e_reparo_do_resto(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            ger = aovivo.Gerenciador(lambda fn, *a: None)
            s = ger.criar_direta(Path(tmp) / "a-controle.wav", "pt")
            self.addCleanup(s.liberar)
            s.anexar_pcm(bloco(10.0))   # ~10 s: o cabeçalho é atualizado
            with wave.open(str(s.arquivo), "rb") as w:   # lido no meio da gravação, com o arquivo ainda aberto para escrita
                self.assertEqual((w.getnchannels(), w.getframerate(), w.getnframes()), (2, TAXA, 10 * TAXA))
            s.anexar_pcm(bloco(3.0))   # o cabeçalho acompanha cada escrita (o `writeframes` do wave o reescreve)
            with wave.open(str(s.arquivo), "rb") as w:
                self.assertEqual(w.getnframes(), 13 * TAXA)
            copia = Path(tmp) / "copia.wav"
            copia.write_bytes(s.arquivo.read_bytes())   # como se o processo morresse aqui...
            with open(copia, "r+b") as f:   # ...com o cabeçalho atrasado em 3 s
                f.seek(40)
                f.write((10 * TAXA * 4).to_bytes(4, "little"))
            with wave.open(str(copia), "rb") as w:
                self.assertEqual(w.getnframes(), 10 * TAXA)
            self.assertAlmostEqual(controle_mod.reparar_cabecalho_wav(copia), 13.0, places=3)
            with wave.open(str(copia), "rb") as w:
                self.assertEqual(w.getnframes(), 13 * TAXA)

    def test_reparo_recusa_o_que_nao_e_wav_estereo_16k(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            lixo = Path(tmp) / "x.wav"
            lixo.write_bytes(b"nao e wav" * 20)
            self.assertIsNone(controle_mod.reparar_cabecalho_wav(lixo))
            self.assertIsNone(controle_mod.reparar_cabecalho_wav(Path(tmp) / "nao-existe.wav"))


# ---------------------------------------------------------------------------------------------- recuperação
def escrever_wav(caminho, segundos):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(caminho), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(TAXA)
        w.writeframes(b"\x00\x00" * 2 * int(segundos * TAXA))


class TestRecuperacao(Base):
    def setUp(self):
        super().setUp()
        self.grav = self.raiz / "grav"
        self.chamadas: list[str] = []
        original = self.ctl._executar

        def contar(job_id, sessao):
            self.chamadas.append(str(sessao.arquivo))
            original(job_id, sessao)

        self.ctl._executar = contar

    def pendente(self, nome="20261202-100000-controle", segundos=40, meta=True, **extra):
        wav = self.grav / f"{nome}.wav"
        escrever_wav(wav, segundos)
        if meta:
            dados = {"evento_id": "ev-rec", "titulo": "Reunião Interrompida", "participantes": [{"nome": "Ana Teste", "email": ""}],
                     "fim_previsto": "2026-12-02T11:00:00", "inicio": "2026-12-02T10:00:00", "usuario": "Davi", **extra}
            controle_mod._gravar_meta(controle_mod.caminho_meta(wav), dados)
        return wav

    def esperar_concluido(self, wav, limite=10.0):
        fim = time.time() + limite
        while time.time() < fim:
            m = controle_mod._ler_meta(controle_mod.caminho_meta(wav)) or {}
            if m.get("concluido"):
                return True
            time.sleep(0.05)
        return False

    def test_meta_fica_ao_lado_do_wav_e_vira_concluido_depois_da_saida(self):
        _, r = self.iniciar()
        arq = Path(self.ctl._atual["sessao"].arquivo)
        meta = controle_mod._ler_meta(controle_mod.caminho_meta(arq))
        self.assertEqual(controle_mod.caminho_meta(arq).name, arq.stem + ".meta.json")
        self.assertEqual((meta["evento_id"], meta["titulo"], meta["usuario"]), ("ev-1", "Reunião de Teste", ""))
        self.assertEqual(meta["participantes"], [{"nome": "Ana Teste", "email": "ana@exemplo.test"}])
        self.assertEqual((meta["inicio"], meta["fim_previsto"]), ("2026-12-01T10:00:00", "2026-12-01T11:00:00"))
        self.assertNotIn("concluido", meta)
        self.ctl.parar("manual")
        self.assertTrue(self.esperar_flag(r["pasta_saida"]))
        self.assertTrue(self.esperar_concluido(arq))

    def test_recupera_pendente_de_30_s_ou_mais_como_um_parar_normal(self):
        wav = self.pendente(segundos=40)
        self.assertEqual(self.ctl.recuperar_pendentes(), 1)
        pasta = self.ctl._pos["pasta"]
        self.assertTrue(self.esperar_flag(pasta))
        meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["motivo_parada"], meta["evento_id"], meta["titulo"]), ("recuperada", "ev-rec", "Reunião Interrompida"))
        self.assertAlmostEqual(meta["duracao_s"], 40.0, places=1)
        self.assertTrue(self.esperar_concluido(wav))
        self.assertFalse(wav.exists())   # sucesso: o áudio não fica
        self.assertEqual(len(self.chamadas), 1)
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)   # nada mais pendente

    def test_nao_processa_duas_vezes_o_mesmo_arquivo(self):
        with mock.patch.dict(os.environ, {"AVEIA_CONTROLE_GUARDAR_AUDIO": "1"}):
            wav = self.pendente(segundos=35)
            self.assertEqual(self.ctl.recuperar_pendentes(), 1)
            self.assertTrue(self.esperar_concluido(wav))
            self.assertTrue(wav.exists())
            self.assertEqual(self.ctl.recuperar_pendentes(), 0)
            self.assertEqual(len(self.chamadas), 1)
        # `recuperando` marcado antes de começar: mesmo sem `concluido` (falha no meio) não repete
        w2 = self.pendente("20261202-110000-controle", 35, recuperando="2026-12-02T11:30:00")
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)
        self.assertEqual(len(self.chamadas), 1)
        self.assertTrue(w2.exists())

    def test_descarta_o_curto_e_registra_no_meta(self):
        wav = self.pendente(segundos=12)
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)
        self.assertEqual(self.chamadas, [])
        self.assertEqual(controle_mod._ler_meta(controle_mod.caminho_meta(wav))["descartado"], "curto")
        self.assertTrue(wav.exists())
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)

    def test_wav_sem_meta_e_ignorado(self):
        wav = self.pendente(segundos=60, meta=False)   # gravação antiga
        antes = wav.read_bytes()
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)
        self.assertEqual(self.chamadas, [])
        self.assertEqual(wav.read_bytes(), antes)
        self.assertFalse(controle_mod.caminho_meta(wav).exists())   # nem cria meta para ela

    def test_concluido_ou_descartado_nao_voltam(self):
        self.pendente("20261202-100000-controle", 60, concluido="2026-12-02T10:30:00")
        self.pendente("20261202-110000-controle", 60, descartado="curto")
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)
        self.assertEqual(self.chamadas, [])

    def test_nao_pega_a_gravacao_ativa(self):
        self.iniciar()
        self.alimentar_ativa()
        self.assertEqual(self.ctl.recuperar_pendentes(), 0)
        self.assertEqual(self.chamadas, [])

    def alimentar_ativa(self):
        for _ in range(40):
            CapturaFalsa.ultima.cb(bloco(1.0), 0.1, 0.1)

    def test_cabecalho_atrasado_e_acertado_antes_de_processar(self):
        wav = self.pendente(segundos=50)
        with open(wav, "r+b") as f:   # como se o cabeçalho tivesse ficado ~10 s atrasado
            f.seek(40)
            f.write((40 * TAXA * 4).to_bytes(4, "little"))
        self.assertEqual(self.ctl.recuperar_pendentes(), 1)
        self.assertTrue(self.esperar_flag(self.ctl._pos["pasta"]))
        meta = json.loads((self.ctl._pos["pasta"] / "meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(meta["duracao_s"], 50.0, places=1)


class TestSaida(unittest.TestCase):
    def test_pasta_estavel_e_unica(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            quando = datetime(2026, 12, 1, 9, 30)
            p1 = saida.pasta_para(Path(tmp), quando, "Reunião Semanal: Ações & Metas!")
            self.assertEqual(p1.name, "2026-12-01_0930_reuniao-semanal-acoes-metas")
            p1.mkdir()
            self.assertEqual(saida.pasta_para(Path(tmp), quando, "Reunião Semanal: Ações & Metas!").name, p1.name + "-2")
            self.assertEqual(saida.slug("???"), "reuniao")

    def test_flag_por_ultimo_e_atomico(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pasta = Path(tmp) / "x"
            ordem = []
            real = saida._atomico

            def espiao(destino, conteudo):
                ordem.append(destino.name)
                real(destino, conteudo)

            with mock.patch.object(saida, "_atomico", espiao):
                saida.gravar(pasta, {"titulo": "T"}, [dict(f) for f in FALAS], {"Locutor 1": "Ana", "Locutor 2": None}, saida.montar_resumo(None))
            self.assertEqual(ordem[-1], "concluido.flag")
            self.assertEqual(sorted(p.name for p in pasta.iterdir()),
                             ["concluido.flag", "falas.json", "locutores.json", "meta.json", "resumo.md", "transcricao.md"])
            self.assertIn("Ana: Bom dia", (pasta / "transcricao.md").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------- alinhamento
VTT = """WEBVTT

00:00:10.000 --> 00:00:14.500
<v Ana Teste>Bom dia a todos, vamos começar a reunião de hoje.</v>

00:00:15.000 --> 00:00:18.000
<v Bruno Exemplo>Bom dia, tenho os números do projeto prontos aqui.</v>
"""


class TestAlinhar(unittest.TestCase):
    def test_le_vtt_do_teams(self):
        cortes = alinhar_teams.ler_vtt(VTT)
        self.assertEqual([(c["nome"], c["inicio"], c["fim"]) for c in cortes], [("Ana Teste", 10.0, 14.5), ("Bruno Exemplo", 15.0, 18.0)])

    def test_estima_deslocamento_e_nomeia_pela_sobreposicao(self):
        cortes = alinhar_teams.ler_vtt(VTT)
        desloc, pares = alinhar_teams.estimar_deslocamento(FALAS, cortes)
        self.assertEqual((desloc, pares), (9.0, 2))
        self.assertEqual(alinhar_teams.nomear(FALAS, cortes, desloc), {"Locutor 1": "Ana Teste", "Locutor 2": "Bruno Exemplo"})

    def test_reescreve_os_arquivos_do_contrato(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pasta = Path(tmp) / "reuniao"
            saida.gravar(pasta, {"titulo": "T", "origem_nomes": "canal+pistas", "ia": False}, [dict(f) for f in FALAS],
                         {"Locutor 1": None, "Locutor 2": None}, saida.montar_resumo(None))
            vtt = Path(tmp) / "a.vtt"
            vtt.write_text(VTT, encoding="utf-8")
            r = alinhar_teams.alinhar(pasta, vtt)
            self.assertEqual((r["nomeados"], r["locutores"]), (2, 2))
            meta = json.loads((pasta / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["origem_nomes"], meta["locutores"]["Locutor 2"]), ("teams", "Bruno Exemplo"))
            self.assertEqual(json.loads((pasta / "locutores.json").read_text(encoding="utf-8"))["Locutor 1"], "Ana Teste")
            self.assertIn("] Bruno Exemplo: Bom dia", (pasta / "transcricao.md").read_text(encoding="utf-8"))
            self.assertTrue((pasta / "concluido.flag").exists())


if __name__ == "__main__":
    unittest.main()
