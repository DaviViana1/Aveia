"""Tela do Aveia dentro do Cockpit: moldura só local, gravar pelo Python (`iniciar-tela`), microfones do servidor e ajustes no rodapé.

    .venv\\Scripts\\python -m unittest testes.test_tela_cockpit -v

Sem som: capturas falsas e controle simulado. Nada do Aveia real é tocado.
"""
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AVEIA_DADOS", tempfile.mkdtemp(prefix="aveia-dados-teste-"))
os.environ["AVEIA_CONTROLE_DIR"] = tempfile.mkdtemp(prefix="aveia-controle-teste-")
from fastapi.testclient import TestClient  # noqa: E402

import app as aplicacao  # noqa: E402
from transcritor import captura  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
HTML = (RAIZ / "static" / "index.html").read_text(encoding="utf-8")
MIC_JS = (RAIZ / "static" / "mic.js").read_text(encoding="utf-8")
LOCAL = "http://127.0.0.1:8765"


class Dispositivo:
    def __init__(self):
        self.fechado = False

    def ler(self):
        return np.full(1600, 0.01, dtype=np.float32)   # 0,01 = -40 dBFS

    def fechar(self):
        self.fechado = True


class Fabrica:
    def __init__(self):
        self.pedidos = []
        self.disp = Dispositivo()
        self.encerrada = False

    def abrir_mic_nomeado(self, nome, modo="wasapi"):
        self.pedidos.append(nome)
        return self.disp

    def abrir(self, tipo, modo="wasapi"):
        self.pedidos.append(tipo)
        return self.disp

    def encerrar(self):
        self.encerrada = True


class TestServidor(unittest.TestCase):
    def setUp(self):
        self.cli = TestClient(aplicacao.app, base_url=LOCAL)
        self.addCleanup(self.cli.close)
        self.h = {"Origin": LOCAL}

    def test_moldura_so_local(self):
        r = self.cli.get("/")
        self.assertNotIn("X-Frame-Options", r.headers)
        csp = r.headers["Content-Security-Policy"]
        self.assertIn("http://127.0.0.1:*", csp)
        self.assertIn("http://localhost:*", csp)
        fontes = csp.split("frame-ancestors", 1)[1].split()
        for f in fontes:   # só a própria origem e endereços locais; nenhum curinga solto nem site externo
            self.assertTrue(f == "'self'" or f.startswith(("http://127.0.0.1:", "http://localhost:", "http://[::1]:")), f)
        self.assertNotIn("'none'", csp)
        outro = self.cli.get("/api/ia")   # fora da tela: segue barrado
        self.assertEqual(outro.headers["X-Frame-Options"], "DENY")
        self.assertIn("frame-ancestors 'none'", outro.headers["Content-Security-Policy"])

    def test_iniciar_tela(self):
        with mock.patch.object(aplicacao.controle, "iniciar", return_value=(200, {"ok": True, "sessao": "s1"})) as ini:
            r = self.cli.post("/api/controle/iniciar-tela", headers=self.h, json={"titulo": "Gravação 10:00"})
            self.assertEqual((r.status_code, r.json()["sessao"]), (200, "s1"))
            dados = ini.call_args[0][0]
            self.assertEqual(dados["titulo"], "Gravação 10:00")
            self.assertTrue(dados["fim_previsto"])
            for cab in ({}, {"Origin": "https://exemplo.test"}, {"Origin": "http://127.0.0.1:9999"}):
                self.assertEqual(self.cli.post("/api/controle/iniciar-tela", headers=cab, json={}).status_code, 403, cab)
            self.assertEqual(ini.call_count, 1)   # só a chamada local chegou à captura
        with mock.patch.object(aplicacao.controle, "iniciar", return_value=(503, {"ok": False, "motivo": "microfone"})):
            self.assertEqual(self.cli.post("/api/controle/iniciar-tela", headers=self.h, json={}).status_code, 503)

    def test_microfones_do_servidor(self):
        with mock.patch.object(captura, "listar_microfones", return_value=["Microfone A", "Headset B"]):
            self.assertEqual(self.cli.get("/api/microfones").json(), {"microfones": ["Microfone A", "Headset B"]})
        saida = json.dumps(["Mic A", "Mic A", "", "Mic B"])
        self.assertEqual(captura.listar_microfones(executar=lambda: "ruido\n" + saida), ["Mic A", "Mic B"])
        self.assertEqual(captura.listar_microfones(executar=lambda: "nao e json"), [])

    def test_testar_microfone_so_mede(self):
        fab = Fabrica()
        r = captura.testar_microfone("Mic A", fabrica=fab, duracao_s=0.3, dormir=lambda s: None)
        self.assertTrue(r["ok"])
        self.assertAlmostEqual(r["pico_db"], -40.0, delta=0.2)
        self.assertTrue(fab.disp.fechado)
        with mock.patch.object(captura, "testar_microfone", return_value={"ok": True, "pico_db": -20.0}) as t:
            r = self.cli.post("/api/microfones/testar", headers=self.h, json={"nome": "Mic A"})
            self.assertEqual(r.json()["pico_db"], -20.0)
            t.assert_called_once_with("Mic A")
            self.assertEqual(self.cli.post("/api/microfones/testar", json={"nome": "x"}).status_code, 403)


class TestTela(unittest.TestCase):
    def test_audio_do_pc_marcado_por_padrao_e_escolha_guardada(self):
        self.assertRegex(HTML, r"const PADRAO = \{[^}]*\baudioSistema: true\b")
        self.assertIn("sistemaPadrao2", HTML)                                   # migração única: o false antigo era só o padrão
        self.assertIn("state.cfg.audioSistema = e.target.checked; salvar();", HTML)   # desmarcar fica guardado

    def test_modo_cockpit(self):
        self.assertIn("get('cockpit') === '1'", MIC_JS)
        self.assertIn("if (Mic.cockpit) return iniciarPeloPython();", HTML)
        self.assertIn("/api/controle/iniciar-tela", HTML)
        self.assertIn("(COCKPIT ? '' : '<label", MIC_JS)                        # sem "Processamento" no Cockpit
        self.assertRegex(HTML, r"if \(Mic\.cockpit\) \{[^}]*cfg-audiosistema'\)\.closest\('label'\)\.classList\.add\('hidden'\)")
        self.assertIn("/api/microfones", MIC_JS)
        self.assertIn("if (COCKPIT) return listarServidor(sel);", MIC_JS)

    def test_ajustes_no_rodape_sem_textos(self):
        topo = HTML[HTML.index("<header"):HTML.index("</header>")]
        self.assertNotIn("alternarAjustes", topo)
        self.assertNotIn('id="ajustes"', topo)
        rodape = HTML[HTML.index("<footer"):HTML.index("</footer>")]
        self.assertIn('onclick="alternarAjustes(event)"', rodape)
        painel = HTML[HTML.index('<div id="ajustes"'):HTML.index("<!-- Toast -->")]
        for texto in ("Ajuda o Whisper", "Usa o processador", "Envia o texto da gravação", "0 = automático"):
            self.assertNotIn(texto, HTML, texto)
        self.assertNotIn('id="iaauto-aviso"', painel)
        self.assertIn("key === 'Escape'", HTML)

    def test_sem_travessao_longo_nem_emoji(self):
        longos = (chr(0x2014), chr(0x2013))
        for arq in ("static/index.html", "static/mic.js", "app.py", "transcritor/captura.py", "testes/test_tela_cockpit.py"):
            texto = (RAIZ / arq).read_text(encoding="utf-8")
            for t in longos:
                self.assertNotIn(t, texto, arq)
            self.assertIsNone(re.search("[\U0001F300-\U0001FAFF\u2600-\u27BF]", texto), arq)


if __name__ == "__main__":
    unittest.main()


class SemCaixasDoNavegador(unittest.TestCase):
    def test_sem_alert_confirm_prompt(self):
        """Regra do usuário (2026-12-17): nenhuma caixa alert/confirm/prompt do navegador no Aveia."""
        import re
        for nome in ("index.html", "mic.js", "nomes.js", "motion.js"):
            texto = (RAIZ / "static" / nome).read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"(?<![.\w])(?:window\.)?(?:alert|confirm|prompt)\(", texto), [], nome)

