"""Microfone sem som: chiado de 1 bit não passa por sinal, sinal baixo passa, queda para outra entrada, aviso, vigia e o
último trecho ao parar.

    .venv\\Scripts\\python -m unittest testes.test_microfone_sinal -v

Sem dispositivo real: fábrica falsa e relógio simulado.
"""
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

from transcritor import aovivo, captura, controle as controle_mod  # noqa: E402
from testes.test_audio_garantido import TAXA, nova_captura  # noqa: E402

VIRTUAL = "Microfone (Aparelho Virtual)"
REAL = "Microfone (Aparelho Real)"
UM_BIT = 1.0 / 32768           # -90,3 dBFS


def db(v):
    return 10 ** (v / 20)


class Disp:
    def __init__(self, nome, modo, nivel):
        self.nome, self.modo, self.nivel, self.taxa, self.fechado = nome, modo, nivel, TAXA, False

    def ler(self):
        x = np.zeros(TAXA // 10, dtype=np.float32)
        x[::4] = self.nivel                      # o resto é zero, como no chiado observado (77% de zeros)
        return x

    def vivo(self):
        return not self.fechado

    def fechar(self):
        self.fechado = True


class Fabrica:
    """`niveis`: nome -> nível de pico (linear) em todos os modos, ou {modo: nível}. `padrao`: nome do padrão do Windows."""

    def __init__(self, niveis, padrao):
        self.niveis, self.padrao = dict(niveis), padrao
        self.abertos: list[Disp] = []
        self.renovou = 0

    def _disp(self, nome, modo):
        n = self.niveis.get(nome)
        if isinstance(n, dict):
            n = n.get(modo)
        if n is None:
            return None
        d = Disp(nome, modo, n)
        self.abertos.append(d)
        return d

    def abrir(self, tipo, modo="wasapi"):
        if tipo == "sistema":
            d = Disp("sistema", "wasapi", 0.01)
            self.abertos.append(d)
            return d
        return self._disp(self.padrao, modo)

    def abrir_mic_nomeado(self, nome, modo="wasapi"):
        return self._disp(nome, modo)

    def entradas(self):
        return list(self.niveis)

    def padroes(self):
        return {"mic": self.padrao, "saida": "s"}

    def renovar(self):
        self.renovou += 1

    def encerrar(self):
        pass


def abrir(teste, niveis, padrao, pref=""):
    fab = Fabrica(niveis, padrao)
    c, rel, parede = nova_captura(fab, preferencia_mic=lambda: pref)
    teste.addCleanup(c.parar)
    return c, fab, rel, parede


def passar(c, rel, parede, segundos):
    for _ in range(segundos):
        rel.t += 1.0
        parede.t += 1.0
        c._passo_laco()


class TestLimiar(unittest.TestCase):
    def test_niveis(self):
        for nivel, esperado in ((0.0, False), (UM_BIT, False), (2 * UM_BIT, False), (db(-84), False),
                                (db(-79), True), (db(-75), True), (db(-60), True), (db(-20), True)):
            self.assertEqual(captura.tem_sinal(np.array([nivel, 0.0], dtype=np.float32)), esperado, nivel)
        self.assertFalse(captura.tem_sinal(np.zeros(0, dtype=np.float32)))

    def test_microfone_real_em_sala_quieta_e_aceito(self):
        c, _, _, _ = abrir(self, {REAL: db(-75)}, REAL)
        c.iniciar()
        e = c.estado_canais()
        self.assertEqual((e["canais"]["mic"], e["mic_nome"], e["avisos"]), ("ok", REAL, []))

    def test_chiado_de_um_bit_e_recusado_sem_outra_entrada(self):
        c, _, _, _ = abrir(self, {VIRTUAL: UM_BIT}, VIRTUAL)
        with self.assertRaises(captura.MicrofoneIndisponivel) as cm:
            c.iniciar()
        self.assertIn("sem som", str(cm.exception))


class TestQueda(unittest.TestCase):
    def test_escolhido_com_chiado_cai_no_padrao_e_diz_qual(self):
        c, fab, _, _ = abrir(self, {VIRTUAL: {"wasapi": 0.0, "mme": UM_BIT, "directsound": UM_BIT}, REAL: db(-30)}, REAL, VIRTUAL)
        c.iniciar()
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"], e["canais"]["mic"]), (REAL, True, "ok"))
        self.assertIn("Microfone escolhido indisponível: usando o padrão.", e["avisos"])
        self.assertIn(f"Sem som em: {VIRTUAL}.", e["avisos"])
        self.assertTrue(all(d.fechado for d in fab.abertos if d.nome == VIRTUAL))

    def test_padrao_sem_som_usa_outra_entrada(self):
        for pref in ("", VIRTUAL):
            c, _, _, _ = abrir(self, {VIRTUAL: UM_BIT, REAL: db(-30)}, VIRTUAL, pref)
            c.iniciar()
            e = c.estado_canais()
            self.assertEqual((e["mic_nome"], e["mic_caiu_no_padrao"]), (REAL, False), pref)
            self.assertTrue(any("usando outro" in a for a in e["avisos"]), e)
            self.assertIn(f"Sem som em: {VIRTUAL}.", e["avisos"])

    def test_mesmo_aparelho_por_outro_modo_nao_e_aviso(self):
        c, _, _, _ = abrir(self, {REAL: {"wasapi": 0.0, "mme": db(-30)}}, REAL)
        c.iniciar()
        self.assertEqual(c.estado_canais()["avisos"], [])


class TestVigia(unittest.TestCase):
    def test_sinal_vira_chiado_fica_mudo_reabre_e_recua(self):
        c, fab, rel, parede = abrir(self, {REAL: db(-30)}, REAL)
        c.iniciar()
        passar(c, rel, parede, 3)
        fab.niveis[REAL] = UM_BIT
        for d in fab.abertos:
            if d.nome == REAL:
                d.nivel = UM_BIT
        passar(c, rel, parede, 12)
        self.assertEqual(c.estado_canais()["canais"]["mic"], "mudo")
        passar(c, rel, parede, 20)
        self.assertEqual(c.reaberturas, 1)
        e = c.estado_canais()                       # sem sinal em lugar nenhum: não larga o microfone
        self.assertEqual(e["canais"]["mic"], "mudo")
        self.assertIn("Microfone sem som.", e["avisos"])
        passar(c, rel, parede, 75)                  # sem recuo seriam mais 3 ou 4 reaberturas
        self.assertEqual(c.reaberturas, 2)

    def test_reabertura_troca_para_a_entrada_com_som(self):
        c, fab, rel, parede = abrir(self, {REAL: db(-30), VIRTUAL: db(-30)}, VIRTUAL)
        c.iniciar()
        for d in fab.abertos:
            if d.nome == VIRTUAL:
                d.nivel = UM_BIT
        fab.niveis[VIRTUAL] = UM_BIT
        passar(c, rel, parede, 35)
        e = c.estado_canais()
        self.assertEqual((e["mic_nome"], e["canais"]["mic"]), (REAL, "ok"))


class TestMedidor(unittest.TestCase):
    def test_sem_som_e_ok(self):
        for nivel, sinal in ((UM_BIT, False), (db(-75), True)):
            r = captura.testar_microfone(REAL, fabrica=Fabrica({REAL: nivel}, REAL), duracao_s=0.2, dormir=lambda s: None)
            self.assertEqual((r["ok"], r["sinal"]), (True, sinal))

    def test_mede_outro_modo_quando_o_primeiro_nao_tem_som(self):
        r = captura.testar_microfone(REAL, fabrica=Fabrica({REAL: {"wasapi": 0.0, "mme": db(-30)}}, REAL), duracao_s=0.2,
                                     dormir=lambda s: None)
        self.assertEqual((r["sinal"], r["modo"]), (True, "mme"))


class TestUltimoTrecho(unittest.TestCase):
    def test_parar_grava_o_trecho_que_ainda_estava_no_buffer(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        raiz = Path(tmp.name)
        ger = aovivo.Gerenciador(lambda fn, *a: None)
        rel = [500.0]

        def fabrica(cb):
            return captura.Captura(cb, fabrica=Fabrica({REAL: db(-30)}, REAL), relogio=lambda: rel[0], passo_s=3600.0,
                                   teste_sinal_s=0.3, dormir=lambda s: None, preferencia_mic=lambda: "")

        vistos = {}

        def submeter(fn, job, sessao):
            vistos["amostras"] = sessao.pcm.n

        ctl = controle_mod.Controle(ger, lambda j, s: None, {}, submeter, raiz / "g", raiz / "s", fabrica)
        ctl._pos_processar = lambda g: None
        p = mock.patch.dict(os.environ, {"AVEIA_IA": "0", "AVEIA_APOS_SAIDA": ""})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(ctl.encerrar)
        self.addCleanup(lambda: [x.liberar() for x in list(ger.sessoes.values())])
        agora = datetime.now()
        self.assertEqual(ctl.iniciar({"titulo": "t", "fim_previsto": (agora + timedelta(hours=1)).isoformat()})[0], 200)
        g = ctl._atual
        rel[0] += 0.9                               # menos que um bloco: só o `parar` entrega
        ctl.parar("manual")
        self.assertGreater(vistos["amostras"], int(0.8 * TAXA))
        self.assertEqual((g["microfone"]["nome"], g["microfone"]["pico_db"]), (REAL, -30.0))
        self.assertEqual(ctl._meta_base(g)["microfone"]["nome"], REAL)


if __name__ == "__main__":
    unittest.main()
