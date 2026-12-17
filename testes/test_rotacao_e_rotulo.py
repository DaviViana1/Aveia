"""Pasta cheia apaga só o arquivo mais antigo e grava o novo; rodapé mostra o nome do microfone sem alerta.

    .venv\\Scripts\\python -m unittest testes.test_rotacao_e_rotulo -v
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from transcritor import arquivos  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
HTML = (RAIZ / "static" / "index.html").read_text(encoding="utf-8")


class RotacaoTest(unittest.TestCase):
    def test_pasta_cheia_apaga_so_o_mais_antigo_da_propria_pasta(self):
        raiz = Path(tempfile.mkdtemp(prefix="aveia-rot-"))
        self.addCleanup(shutil.rmtree, raiz, True)
        arquivos.criar_pastas(raiz)
        pasta = raiz / arquivos.PASTAS["transcricao"]
        for i in range(arquivos.LIMITE):   # a05 é o mais novo, a01 o mais antigo (fora de ordem de nome de propósito)
            f = pasta / f"b{arquivos.LIMITE - i}.txt"
            f.write_text("x", encoding="utf-8")
            os.utime(f, (1_000_000 + i * 100, 1_000_000 + i * 100))
        outra = raiz / arquivos.PASTAS["analise"] / "intacta.md"
        outra.write_text("y", encoding="utf-8")
        falas = [{"inicio": 0, "fim": 1, "locutor": "A", "texto": "oi"}]
        self.assertTrue(arquivos.guardar_transcricao(raiz, "novo", "T", 1, falas))
        nomes = sorted(f.name for f in pasta.iterdir())
        self.assertEqual(len(nomes), arquivos.LIMITE)
        self.assertIn("novo.txt", nomes)
        self.assertNotIn(f"b{arquivos.LIMITE}.txt", nomes)   # o mais antigo (i=0)
        self.assertTrue(outra.exists())
        arquivos.guardar_transcricao(raiz, "novo", "T2", 1, falas)   # reescrever não apaga ninguém
        self.assertEqual(len(list(pasta.iterdir())), arquivos.LIMITE)


class RotuloMicTest(unittest.TestCase):
    def test_rodape_mostra_o_nome_do_microfone_mesmo_no_padrao_e_sem_alerta(self):
        trecho = re.search(r"function canaisAuto\(p\) \{.*?\n        \}\n", HTML, re.S).group(0)
        js = trecho + """
        const base = { canais: { mic: 'ok', sistema: 'ok' }, mic_nome: 'Headset (JBL Wave Buds 2)' };
        console.log(JSON.stringify([canaisAuto(base), canaisAuto({ ...base, mic_caiu_no_padrao: true }),
            canaisAuto({ ...base, mic_nome: '' }), canaisAuto({ ...base, canais: { mic: 'mudo', sistema: 'ok' } })]));"""
        r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=20, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stderr)
        ok, caiu, sem_nome, mudo = json.loads(r.stdout)
        self.assertEqual((ok["texto"], ok["problema"]), ("Headset (JBL Wave Buds 2)", False))
        self.assertEqual((caiu["texto"], caiu["problema"]), ("Headset (JBL Wave Buds 2)", False))
        self.assertEqual(sem_nome["texto"], "Microfone")
        self.assertTrue(mudo["problema"])   # problema real continua alertando
        self.assertNotIn("Sem vaga", HTML)


if __name__ == "__main__":
    unittest.main()
