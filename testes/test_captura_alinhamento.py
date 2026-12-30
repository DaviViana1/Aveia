"""O laço da captura atrasado (primeira reamostragem, máquina ocupada) não pode trocar áudio por silêncio, e em uma hora
os dois canais seguem alinhados com o relógio.

    .venv\\Scripts\\python -m unittest testes.test_captura_alinhamento -v

Sem dispositivo real: os aparelhos falsos entregam, por amostra, a hora em que ela foi "captada" (relógio simulado).
"""
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("AVEIA_DADOS", tempfile.mkdtemp(prefix="aveia-dados-teste-"))

from transcritor import captura  # noqa: E402

TAXA = captura.TAXA
INICIO = 500.0


class Relogio:
    def __init__(self):
        self.t = INICIO

    def __call__(self):
        return self.t


class Disp:
    """Fila como a do PortAudio: a leitura entrega tudo o que se acumulou até agora. `ritmo` != 1 simula o relógio do
    aparelho adiantado ou atrasado."""

    def __init__(self, rel, ritmo=1.0):
        self.rel, self.ritmo, self.taxa, self.nome, self.n = rel, ritmo, TAXA, "aparelho", 0
        self.t0 = rel()

    def ler(self):
        total = int((self.rel() - self.t0) * TAXA * self.ritmo)
        x = (self.t0 - INICIO + 1.0 + np.arange(self.n, total) / (TAXA * self.ritmo)).astype(np.float32)
        self.n = total
        return x

    def vivo(self):
        return True

    def fechar(self):
        pass


class Fabrica:
    def __init__(self, rel, ritmos=(1.0, 1.0)):
        self.rel, self.ritmos = rel, ritmos

    def abrir(self, tipo, modo="wasapi"):
        return Disp(self.rel, self.ritmos[0 if tipo == "mic" else 1])

    def padroes(self):
        return {}

    def renovar(self):
        pass

    def encerrar(self):
        pass


class Base(unittest.TestCase):
    def monta(self, ritmos=(1.0, 1.0), passo_de_atraso=None):
        rel = Relogio()
        blocos = []
        c = captura.Captura(lambda p, d, e: blocos.append(p.copy()), relogio=rel, fabrica=Fabrica(rel, ritmos), passo_s=3600.0,
                            parede=rel, teste_sinal_s=0, preferencia_mic=lambda: "")
        c.iniciar()
        self.addCleanup(c.parar)
        return c, rel, blocos

    @staticmethod
    def atrasar(c, canal, rel, segundos):
        """O processamento do próximo bloco deste canal demora `segundos` (o que acontece com o laço parado)."""
        real = c._amost[canal].processar

        def lento(x):
            c._amost[canal].processar = real
            rel.t += segundos
            return real(x)

        c._amost[canal].processar = lento


class TestLacoAtrasado(Base):
    def test_atraso_no_processamento_nao_perde_audio(self):
        for canal in (0, 1):
            for atraso in (0.8, 1.5, 3.0):
                c, rel, blocos = self.monta()
                for k in range(24):
                    rel.t += 0.25
                    if k == 2:
                        self.atrasar(c, canal, rel, atraso)
                    c._passo_laco()
                c.parar()
                zero = {"preenchido_s": [0.0, 0.0], "descartado_s": [0.0, 0.0]}
                self.assertEqual(c.perdas(), zero, (canal, atraso))
                a = np.concatenate(blocos)
                for i in (0, 1):
                    passos = np.diff(a[i::2])
                    self.assertGreater(passos.min(), 0.0, (canal, atraso, i))     # sem silêncio enfiado no meio
                    self.assertLess(passos.max(), 0.001, (canal, atraso, i))      # nem salto

    def test_scipy_ja_vem_carregado(self):
        self.assertIn("scipy.signal", sys.modules)


class TestUmaHora(Base):
    def test_alinhado_com_o_relogio_apesar_de_deriva_e_atrasos(self):
        for ritmos in ((1.0, 1.0), (1.0005, 0.9995), (0.9995, 1.0005)):
            c, rel, blocos = self.monta(ritmos)
            sorteio = random.Random(7)
            emitidas, pior = 0, [0.0, 0.0]
            while rel.t - INICIO < 3600.0:
                rel.t += 0.25
                if sorteio.random() < 0.002:
                    self.atrasar(c, sorteio.randrange(2), rel, sorteio.uniform(0.5, 2.0))
                c._passo_laco()
                for b in blocos:
                    n = len(b) // 2
                    for i in (0, 1):   # última amostra do bloco: hora em que foi captada x posição dela na gravação
                        if b[2 * (n - 1) + i]:
                            pior[i] = max(pior[i], abs((b[2 * (n - 1) + i] - 1.0) - (emitidas + n - 1) / TAXA))
                    emitidas += n
                blocos.clear()
            self.assertLess(abs(emitidas / TAXA - (rel.t - INICIO)), 4.0, ritmos)
            self.assertLess(max(pior), 1.1, (ritmos, pior))
            if ritmos == (1.0, 1.0):
                self.assertEqual(c.perdas(), {"preenchido_s": [0.0, 0.0], "descartado_s": [0.0, 0.0]})


if __name__ == "__main__":
    unittest.main()
