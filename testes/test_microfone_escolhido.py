"""Microfone escolhido na tela: preferência guardada em dados/, rota, busca pelo nome nos três modos, queda no padrão e painel.

    .venv\\Scripts\\python -m unittest testes.test_microfone_escolhido -v

Sem dispositivo real: fábrica falsa e relógio simulado. A pasta de dados é temporária (`AVEIA_DADOS`).
"""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AVEIA_DADOS", tempfile.mkdtemp(prefix="aveia-dados-teste-"))
os.environ["AVEIA_CONTROLE_DIR"] = tempfile.mkdtemp(prefix="aveia-controle-teste-")
from fastapi.testclient import TestClient  # noqa: E402

import app as aplicacao  # noqa: E402
from transcritor import aovivo, captura, controle as controle_mod, preferencias  # noqa: E402
from testes.test_audio_garantido import DispFalso, FabricaAudio, nova_captura  # noqa: E402

PADRAO = "Microfone (Aparelho Padrao)"
FONE = "Headset (Fone Inventado Bluetooth)"      # 33 letras: o MME corta em 31
FONE_MME = FONE[:31]


class FabricaNomes(FabricaAudio):
    """Aparelhos por modo: {modo: {nome: "ok"|"mudo"}}. O padrão do Windows é `PADRAO` (comportamento de FabricaAudio)."""

    def __init__(self, aparelhos, padrao="ok", **kw):
        super().__init__(mic={"wasapi": padrao, "mme": padrao, "directsound": padrao}, **kw)
        self.aparelhos = aparelhos
        self.pedidos_nome: list[tuple[str, str]] = []

    def abrir(self, tipo, modo="wasapi"):
        d = super().abrir(tipo, modo)
        if d is not None and tipo == "mic":
            d.nome = PADRAO
        return d

    def abrir_mic_nomeado(self, nome, modo="wasapi"):
        self.pedidos_nome.append((nome, modo))
        itens = list(self.aparelhos.get(modo, {}).items())
        i = preferencias.escolher(nome, [n for n, _ in itens])
        if i is None:
            return None
        n, como = itens[i]
        d = DispFalso(n, modo, mudo=(como == "mudo"))
        self.abertos.append(d)
        return d


def captura_com(fab, pref):
    return nova_captura(fab, preferencia_mic=lambda: pref)


class TestPreferencia(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"AVEIA_DADOS": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)

    def test_sem_arquivo_e_vazio(self):
        self.assertEqual(preferencias.ler_microfone()["nome"], "")

    def test_grava_le_e_vazio_volta_ao_padrao(self):
        preferencias.gravar_microfone("  " + FONE + " ")
        r = preferencias.ler_microfone()
        self.assertEqual(r["nome"], FONE)
        self.assertTrue(r["atualizado"])
        preferencias.gravar_microfone("")
        self.assertEqual(preferencias.ler_microfone()["nome"], "")
        self.assertEqual(sorted(p.name for p in Path(self.tmp.name).iterdir()), [preferencias.ARQUIVO])   # sem .tmp sobrando

    def test_so_nome_e_data_no_arquivo(self):
        preferencias.gravar_microfone(FONE)
        d = json.loads((Path(self.tmp.name) / preferencias.ARQUIVO).read_text(encoding="utf-8"))
        self.assertEqual(set(d), {"nome", "atualizado"})

    def test_normalizacao(self):
        casos = [
            ("Padrão - Microfone (Aparelho Padrao)", PADRAO),
            ("default - microfone  (APARELHO padrao)", PADRAO),
            ("Comunicações - Microfone (Aparelho Padrao) (0c45:6366)", PADRAO),
            ("Communications - " + FONE + " (1a2b:3c4d)", FONE),
            (FONE, FONE_MME),
            ("Microfone (Aparelho Padrão)", PADRAO),
        ]
        for a, b in casos:
            self.assertTrue(preferencias.nomes_casam(a, b), (a, b))
        self.assertFalse(preferencias.nomes_casam(FONE, PADRAO))
        self.assertFalse(preferencias.nomes_casam("", PADRAO))
        self.assertFalse(preferencias.nomes_casam("Mic", PADRAO))   # início curto demais


class TestNomesParecidos(unittest.TestCase):
    def test_inicio_de_outro_tamanho_nao_casa(self):
        self.assertFalse(preferencias.nomes_casam("Headset Mic 2", "Headset Mic"))
        self.assertFalse(preferencias.nomes_casam("Headset Mic", "Headset Mic 2"))

    def test_identico_tem_prioridade_nos_dois_sentidos(self):
        lista = ["Headset Mic 2", "Headset Mic"]
        self.assertEqual(preferencias.escolher("Headset Mic", lista), 1)
        self.assertEqual(preferencias.escolher("Headset Mic 2", lista), 0)
        lista = ["Headset Mic", "Headset Mic 2"]
        self.assertEqual(preferencias.escolher("Headset Mic", lista), 0)
        self.assertEqual(preferencias.escolher("Headset Mic 2", lista), 1)
        self.assertIsNone(preferencias.escolher("Headset Mic 3", lista))

    def test_corte_do_mme_so_vale_com_31_caracteres(self):
        longo = "Microfone (Headset Inventado 1)"          # 31
        self.assertEqual(len(longo), 31)
        self.assertEqual(preferencias.escolher(longo + " extra", [longo]), 0)
        self.assertIsNone(preferencias.escolher(longo + " extra", [longo[:30]]))

    def test_mais_de_um_inicio_e_nenhum_identico_nao_escolhe(self):
        a = "Microfone (Headset Inventado 1)"
        self.assertIsNone(preferencias.escolher(a + " Bluetooth", [a, a]))

    def test_ambiguo_cai_no_padrao_com_aviso_na_captura(self):
        a = "Microfone (Headset Inventado 1)"
        fab = FabricaNomes({m: {a: "ok", a + " ": "ok"} for m in captura.MODOS_MIC})
        c, _, _ = captura_com(fab, a + " Bluetooth")
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"]), (PADRAO, True))
        self.assertTrue(any("usando o padrão" in x for x in e["avisos"]))

    def test_com_dois_aparelhos_parecidos_usa_o_escolhido_na_captura(self):
        for pref, esperado in (("Padrão - Headset Mic 2", "Headset Mic 2"), ("Headset Mic", "Headset Mic")):
            fab = FabricaNomes({"wasapi": {"Headset Mic": "ok", "Headset Mic 2": "ok"}})
            c, _, _ = captura_com(fab, pref)
            c.iniciar()
            self.addCleanup(c.parar)
            self.assertEqual(c.estado_canais()["mic_nome"], esperado)


class TestConcorrencia(unittest.TestCase):
    def test_escritores_e_leitores_simultaneos_sem_erro_e_sem_leitura_vazia(self):
        import threading
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        erros, vazios = [], []
        fim = threading.Event()
        with mock.patch.dict(os.environ, {"AVEIA_DADOS": tmp.name}):
            preferencias.gravar_microfone(FONE)

            def escreve(k):
                try:
                    for _ in range(60):
                        preferencias.gravar_microfone(f"{FONE} {k}")
                except Exception as e:  # noqa: BLE001
                    erros.append(repr(e))

            def le():
                while not fim.is_set():
                    if not preferencias.ler_microfone()["nome"]:
                        vazios.append(1)

            leitores = [threading.Thread(target=le, daemon=True) for _ in range(3)]
            escritores = [threading.Thread(target=escreve, args=(k,), daemon=True) for k in range(5)]
            for t in leitores + escritores:
                t.start()
            for t in escritores:
                t.join(timeout=120)
            fim.set()
            for t in leitores:
                t.join(timeout=10)
            self.assertEqual(erros, [])
            self.assertEqual(vazios, [])
            self.assertTrue(preferencias.ler_microfone()["nome"].startswith(FONE))
            self.assertEqual([p.name for p in Path(tmp.name).iterdir()], [preferencias.ARQUIVO])

    def test_leitura_tenta_de_novo_com_arquivo_travado(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        with mock.patch.dict(os.environ, {"AVEIA_DADOS": tmp.name}):
            preferencias.gravar_microfone(FONE)
            real = Path.read_text
            n = {"k": 0}

            def trava(self, *a, **kw):
                n["k"] += 1
                if n["k"] <= 3:
                    raise PermissionError("travado")
                return real(self, *a, **kw)

            with mock.patch.object(Path, "read_text", trava):
                self.assertEqual(preferencias.ler_microfone()["nome"], FONE)
            self.assertEqual(n["k"], 4)

    def test_troca_tenta_de_novo_quando_o_windows_recusa(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        real = os.replace
        n = {"k": 0}

        def recusa(a, b):
            n["k"] += 1
            if n["k"] <= 3:
                raise PermissionError("em uso")
            return real(a, b)

        with mock.patch.dict(os.environ, {"AVEIA_DADOS": tmp.name}), mock.patch.object(preferencias.os, "replace", recusa):
            preferencias.gravar_microfone(FONE)
        self.assertEqual(n["k"], 4)
        with mock.patch.dict(os.environ, {"AVEIA_DADOS": tmp.name}):
            self.assertEqual(preferencias.ler_microfone()["nome"], FONE)


class TestRota(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.dict(os.environ, {"AVEIA_DADOS": self.tmp.name})
        p.start()
        self.addCleanup(p.stop)
        self.cli = TestClient(aplicacao.app, base_url="http://127.0.0.1:8765")
        self.addCleanup(self.cli.close)
        self.h = {"Origin": "http://127.0.0.1:8765"}

    def test_grava_e_le_inclusive_vazio(self):
        r = self.cli.post("/api/preferencias/microfone", headers=self.h, json={"nome": FONE})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.cli.get("/api/preferencias/microfone").json()["nome"], FONE)
        r = self.cli.post("/api/preferencias/microfone", headers=self.h, json={"nome": ""})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.cli.get("/api/preferencias/microfone").json()["nome"], "")

    def test_recusa_outra_origem_e_sem_origem(self):
        r = self.cli.post("/api/preferencias/microfone", headers={"Origin": "http://127.0.0.1:9999"}, json={"nome": FONE})
        self.assertEqual(r.status_code, 403)
        r = self.cli.post("/api/preferencias/microfone", headers={"Origin": "https://exemplo.test"}, json={"nome": FONE})
        self.assertEqual(r.status_code, 403)
        r = self.cli.post("/api/preferencias/microfone", json={"nome": FONE})
        self.assertEqual(r.status_code, 403)
        self.assertEqual(self.cli.get("/api/preferencias/microfone").json()["nome"], "")

    def test_nome_longo_ou_com_controle_e_recusado(self):
        for ruim in ("a" * 201, "mic\x00falso", "mic\nlinha", 123, None):
            r = self.cli.post("/api/preferencias/microfone", headers=self.h, json={"nome": ruim})
            self.assertEqual(r.status_code, 400, repr(ruim))
        self.assertEqual(self.cli.get("/api/preferencias/microfone").json()["nome"], "")


class TestBuscaPeloNome(unittest.TestCase):
    def test_achado_em_wasapi(self):
        fab = FabricaNomes({"wasapi": {FONE: "ok"}})
        c, _, _ = captura_com(fab, "Padrão - " + FONE + " (0c45:6366)")
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"], e["modo_mic"]), (FONE, False, "wasapi"))
        self.assertEqual(c.avisos, [])
        self.assertEqual([p for p in fab.pedidos if p[0] == "mic"], [])   # nem tocou no padrão

    def test_so_no_mme_com_nome_cortado_em_31(self):
        fab = FabricaNomes({"mme": {FONE_MME: "ok"}})
        c, _, _ = captura_com(fab, FONE)
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"], e["modo_mic"]), (FONE_MME, False, "mme"))
        self.assertEqual([m for _, m in fab.pedidos_nome], ["wasapi", "mme"])

    def test_wasapi_mudo_e_directsound_com_sinal(self):
        fab = FabricaNomes({"wasapi": {FONE: "mudo"}, "directsound": {FONE: "ok"}})
        c, _, _ = captura_com(fab, FONE)
        c.iniciar()
        self.addCleanup(c.parar)
        self.assertEqual(c.estado_canais()["modo_mic"], "directsound")
        self.assertFalse(c.estado_canais()["mic_caiu_no_padrao"])

    def test_achado_mas_mudo_em_todos_cai_no_padrao_com_aviso(self):
        fab = FabricaNomes({m: {FONE: "mudo"} for m in captura.MODOS_MIC})
        c, _, _ = captura_com(fab, FONE)
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"]), (PADRAO, True))
        self.assertTrue(any("indisponível" in a for a in e["avisos"]), e)
        self.assertTrue(any("microfone escolhido indisponível" in x for x in c.eventos))

    def test_nao_achado_cai_no_padrao_com_aviso(self):
        fab = FabricaNomes({})
        c, _, _ = captura_com(fab, FONE)
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"], e["canais"]["mic"]), (PADRAO, True, "ok"))
        self.assertTrue(any("usando o padrão" in a for a in e["avisos"]))

    def test_padrao_tambem_mudo_levanta(self):
        fab = FabricaNomes({m: {FONE: "mudo"} for m in captura.MODOS_MIC}, padrao="mudo")
        c, _, _ = captura_com(fab, FONE)
        with self.assertRaises(captura.MicrofoneIndisponivel):
            c.iniciar()

    def test_sem_preferencia_comportamento_atual(self):
        fab = FabricaNomes({"wasapi": {FONE: "ok"}})
        c, _, _ = captura_com(fab, "")
        c.iniciar()
        self.addCleanup(c.parar)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"], e["mic_escolhido"]), (PADRAO, False, ""))
        self.assertEqual(fab.pedidos_nome, [])
        self.assertEqual(c.avisos, [])

    def test_preferencia_ilegivel_vira_padrao(self):
        def quebra():
            raise OSError("sem acesso")
        fab = FabricaNomes({})
        c, _, _ = nova_captura(fab, preferencia_mic=quebra)
        c.iniciar()
        self.addCleanup(c.parar)
        self.assertFalse(c.estado_canais()["mic_caiu_no_padrao"])

    def test_reabertura_por_silencio_repete_a_escolha(self):
        fab = FabricaNomes({"wasapi": {FONE: "ok"}})
        c, rel, parede = captura_com(fab, FONE)
        c.iniciar()
        self.addCleanup(c.parar)
        fab.abertos[0].mudo = True
        for _ in range(35):
            rel.t += 1.0
            parede.t += 1.0
            c._passo_laco()
        self.assertEqual(c.reaberturas, 1)
        self.assertEqual(fab.renovou, 1)
        self.assertEqual(c.estado_canais()["mic_nome"], FONE)
        self.assertEqual([p for p in fab.pedidos if p[0] == "mic"], [])   # a reabertura também foi pela preferência
        self.assertGreaterEqual(len(fab.pedidos_nome), 2)


class TestPainel(unittest.TestCase):
    def monta(self, fab, pref):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        raiz = Path(tmp.name)
        ger = aovivo.Gerenciador(lambda fn, *a: None)
        agora = datetime(2026, 12, 1, 10, 0, 0)

        def fabrica(cb):
            return captura.Captura(cb, fabrica=fab, passo_s=3600.0, teste_sinal_s=0.3, dormir=lambda s: None,
                                   preferencia_mic=lambda: pref)

        ctl = controle_mod.Controle(ger, lambda j, s: None, {}, lambda fn, *a: fn(*a), raiz / "grav", raiz / "saida", fabrica,
                                    agora=lambda: agora)
        p = mock.patch.dict(os.environ, {"AVEIA_IA": "0", "AVEIA_CONTROLE_GUARDAR_AUDIO": "", "AVEIA_APOS_SAIDA": ""})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(ctl.encerrar)
        self.addCleanup(lambda: [x.liberar() for x in list(ger.sessoes.values())])
        dados = {"evento_id": "ev-1", "titulo": "Reunião de Teste", "participantes": [],
                 "fim_previsto": (agora + timedelta(hours=1)).isoformat()}
        return ctl, dados

    def test_painel_traz_o_nome_do_microfone(self):
        ctl, dados = self.monta(FabricaNomes({"wasapi": {FONE: "ok"}}), FONE)
        self.assertEqual(ctl.iniciar(dados)[0], 200)
        p = ctl.painel("pag-1")
        self.assertEqual((p["mic_nome"], p["mic_caiu_no_padrao"]), (FONE, False))
        self.assertEqual(ctl.estado()["mic_nome"], FONE)
        ctl.parar("manual")

    def test_painel_traz_a_queda_no_padrao(self):
        ctl, dados = self.monta(FabricaNomes({}), FONE)
        self.assertEqual(ctl.iniciar(dados)[0], 200)
        p = ctl.painel("pag-1")
        self.assertEqual((p["mic_nome"], p["mic_caiu_no_padrao"]), (PADRAO, True))
        self.assertTrue(any("padrão" in a for a in p["avisos"]))
        ctl.parar("manual")

    def test_sem_microfone_escolhido_painel_traz_o_padrao_sem_queda(self):
        ctl, dados = self.monta(FabricaNomes({}), "")
        self.assertEqual(ctl.iniciar(dados)[0], 200)
        p = ctl.painel()
        self.assertEqual((p["mic_nome"], p["mic_caiu_no_padrao"]), (PADRAO, False))
        ctl.parar("manual")


if __name__ == "__main__":
    unittest.main()
