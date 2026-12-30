"""Ruído alto e sem fala no canal do computador não pode calar a voz do microfone; gravação com som e sem fala deixa
diagnóstico e áudio; o registro vai para o aveia.log mesmo dentro de outro programa.

    .venv\\Scripts\\python -m unittest testes.test_voz_abafada -v

A voz é sintética (SAPI do Windows, gravada em arquivo temporário; nada toca). Sem SAPI, esses casos são pulados.
"""
import io
import os
import subprocess
import sys
import tempfile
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
from transcritor import aovivo, canais, captura, controle as controle_mod, horalog  # noqa: E402

TAXA = captura.TAXA


def voz_sintetica() -> np.ndarray | None:
    if sys.platform != "win32":
        return None
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        destino = Path(tmp) / "voz.wav"
        script = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                  "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
                  "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
                  f"$s.SetOutputToWaveFile('{destino}', $f); "
                  "$s.Speak('Teste de gravacao com voz sintetica. Vamos conferir o relatorio do mes e os proximos passos.'); "
                  "$s.Dispose()")
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, capture_output=True, timeout=90,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            with wave.open(str(destino)) as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        except Exception:  # noqa: BLE001
            return None
    return x * (10 ** (-35 / 20) / captura.rms(x))   # nível de microfone visto neste tipo de PC


def ronco(n: int, db: float = -10.0) -> np.ndarray:
    """Ruído alto e sem fala como o medido no áudio do computador: quase tudo abaixo de 100 Hz, um resto na faixa da voz."""
    g = np.random.default_rng(1)
    hz = np.fft.rfftfreq(n, 1 / TAXA)
    x = np.zeros(n)
    for lo, hi, rel in ((20, 90, -0.5), (100, 1000, -10.0), (1000, 4000, -17.0)):
        f = np.fft.rfft(g.standard_normal(n))
        f[(hz < lo) | (hz >= hi)] = 0
        y = np.fft.irfft(f, n)
        x += y * 10 ** ((db + rel) / 20) / np.sqrt(np.mean(y ** 2))
    return np.clip(x, -1, 1).astype(np.float32)


def estereo(esq, dir):
    a = np.zeros(2 * len(esq), dtype=np.float32)
    a[0::2], a[1::2] = esq, dir
    return a


class TestRuidoNoComputador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.voz = voz_sintetica()
        if cls.voz is None:
            raise unittest.SkipTest("sem voz sintética (SAPI) nesta máquina")

    def fala(self, audio):
        return sum(b - a for a, b in aovivo._fala_vad(audio)) / TAXA

    def test_ruido_alto_no_computador_nao_cala_o_microfone(self):
        pcm = aovivo._PcmDuplo()
        pcm.anexar(estereo(self.voz, ronco(len(self.voz))))
        self.assertGreater(self.fala(self.voz), 3.0)
        self.assertLess(self.fala(canais.misturar(self.voz, ronco(len(self.voz)))), aovivo.FALA_MIN_S)   # a causa
        self.assertGreater(self.fala(pcm.fatia(0, pcm.n)), 3.0)                                          # o conserto
        self.assertIsNotNone(canais.voz_sem_abafo(ronco(len(self.voz)), self.voz))                       # vale nos dois lados

    def test_soma_de_sempre_quando_nao_ha_o_que_abafar(self):
        for dir in (np.zeros_like(self.voz), ronco(len(self.voz), -70), self.voz[::-1].copy()):
            self.assertIsNone(canais.voz_sem_abafo(self.voz, dir))
        r = ronco(len(self.voz))
        self.assertIsNone(canais.voz_sem_abafo(r, r[::-1].copy()))   # ninguém fala: nada a escolher

    def test_classico_tambem_usa_so_o_canal_com_voz(self):
        from transcritor import motores, pipeline
        r = ronco(len(self.voz))
        vistos = []
        with mock.patch.object(pipeline, "decode_audio", lambda *a, **k: (self.voz, r) if k.get("split_stereo") else 0.5 * (self.voz + r)), \
                mock.patch.object(motores, "palavras", lambda audio, *a, **k: vistos.append(audio) or iter(())):
            pipeline.transcrever("x.wav", canais="mic+sistema", diarizacao=False)
        self.assertGreater(self.fala(vistos[0]), 3.0)


class TestSomSemFala(unittest.TestCase):
    """Caminho inteiro (captura, controle, sessão, finalização) com som sem fala no microfone."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.raiz = Path(self.tmp.name)
        p = mock.patch.dict(os.environ, {"AVEIA_IA": "0", "AVEIA_APOS_SAIDA": "", "AVEIA_CONTROLE_GUARDAR_AUDIO": ""})
        p.start()
        self.addCleanup(p.stop)

    def gravar(self):
        from testes.test_microfone_sinal import Fabrica
        ger = aovivo.Gerenciador(lambda fn, *a: None)
        rel = [500.0]

        def fabrica(cb):
            return captura.Captura(cb, fabrica=Fabrica({"Microfone (Teste)": 0.1}, "Microfone (Teste)"), relogio=lambda: rel[0],
                                   passo_s=3600.0, teste_sinal_s=0.3, dormir=lambda s: None, preferencia_mic=lambda: "")

        ctl = controle_mod.Controle(ger, aplicacao._executar_aovivo, aplicacao.jobs, lambda fn, *a: fn(*a),
                                    self.raiz / "g", self.raiz / "s", fabrica)
        ctl._pos_processar = lambda g: None
        self.addCleanup(ctl.encerrar)
        agora = datetime.now()
        with mock.patch.object(aplicacao, "aovivo_sessoes", ger), mock.patch.object(aplicacao.metricas, "registrar_gravacao"):
            self.assertEqual(ctl.iniciar({"titulo": "t", "fim_previsto": (agora + timedelta(hours=1)).isoformat()})[0], 200)
            g = ctl._atual
            rel[0] += 3.0
            job = ctl.parar("manual")["job"]
        return ctl, g, aplicacao.jobs[job], job

    def test_avisa_registra_e_guarda_o_audio(self):
        ctl, g, job, job_id = self.gravar()
        self.assertEqual((job["status"], job["falas"], job["sem_fala"]), ("pronto", [], True))
        self.assertIn("Há som, mas nenhuma fala reconhecida. Áudio guardado.", job["avisos"])
        meta = ctl._meta_base(dict(g, sem_fala=job["sem_fala"]))
        self.assertEqual((meta["sem_fala"], meta["diagnostico"]["vad_mic_s"], meta["diagnostico"]["com_som"]), (True, 0.0, True))
        self.assertEqual(set(meta["perdas"]), {"preenchido_s", "descartado_s"})
        arquivo = Path(g["sessao"].arquivo)
        cli = TestClient(aplicacao.app, base_url="http://127.0.0.1:8765")
        self.addCleanup(cli.close)
        self.assertEqual(cli.post(f"/api/jobs/{job_id}/confirmar", json={"base": "20261230-000000-t"}).status_code, 200)
        g["sem_fala"] = True
        ctl._limpar_audio(g)
        self.assertTrue(arquivo.exists())
        self.assertTrue(controle_mod._ler_meta(controle_mod.caminho_meta(arquivo))["sem_fala"])
        with mock.patch.dict(os.environ, {"AVEIA_CONTROLE_GUARDAR_AUDIO": "0"}):
            ctl._limpar_audio(g)
        self.assertFalse(arquivo.exists())

    def test_so_os_ultimos_sem_fala_ficam(self):
        ctl = controle_mod.Controle(aovivo.Gerenciador(lambda fn, *a: None), None, {}, None, self.raiz, self.raiz)
        for i in range(8):
            w = self.raiz / f"20261230-10000{i}-controle.wav"
            w.write_bytes(b"x")
            controle_mod._gravar_meta(controle_mod.caminho_meta(w), {"sem_fala": True})
        ctl._podar_sem_fala()
        self.assertEqual([w.name[9:15] for w in sorted(self.raiz.glob("*.wav"))], [f"10000{i}" for i in range(3, 8)])


class TestRegistroEmArquivo(unittest.TestCase):
    def test_print_vai_para_o_arquivo_e_para_o_fluxo_original(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            log = Path(tmp) / "aveia.log"
            original = io.StringIO()
            with mock.patch.object(sys, "stdout", original), mock.patch.object(sys, "stderr", None):
                horalog.registrar_em_arquivo(log)
                horalog.registrar_em_arquivo(log)
                print("linha de teste", flush=True)
                sys.stderr.write("linha de erro\n")
                arquivo = sys.stdout._arq
            arquivo.close()
            texto = log.read_text(encoding="utf-8")
        self.assertEqual(original.getvalue().count("linha de teste"), 1)
        self.assertEqual(texto.count("linha de teste"), 1)
        self.assertIn("linha de erro", texto)


if __name__ == "__main__":
    unittest.main()
