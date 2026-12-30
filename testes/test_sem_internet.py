"""A tela do Aveia desenha sem internet: nada externo no index e todo arquivo de vendor citado existe.

    .venv\\Scripts\\python -m unittest testes.test_sem_internet -v
"""
import re
import unittest
from pathlib import Path

STATIC = Path(__file__).resolve().parent.parent / "static"
EXTERNO = re.compile(r"""(?:<(?:script|link)\b[^>]*?\b(?:src|href)\s*=\s*["']?|@import\s+(?:url\()?\s*["']?|url\(\s*["']?)(?:https?:)?//""", re.I)


class SemInternet(unittest.TestCase):
    def test_nada_externo(self):
        arquivos = [STATIC / "index.html", STATIC / "motion.css", *(STATIC / "vendor").rglob("*.css")]
        for a in arquivos:
            self.assertEqual(EXTERNO.findall(a.read_text(encoding="utf-8")), [], a.name)

    def test_vendor_citado_existe(self):
        citados = re.findall(r'(?:src|href)="/static/(vendor/[^"]+)"', (STATIC / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(len(citados), 5)
        for nome in citados:
            css = STATIC / nome
            self.assertTrue(css.is_file(), nome)
            if css.suffix == ".css":
                fontes = re.findall(r'url\(["\']?\./([^)"\']+)', css.read_text(encoding="utf-8"))
                self.assertTrue(fontes, nome)
                for f in fontes:
                    self.assertTrue((css.parent / f).is_file(), f)


if __name__ == "__main__":
    unittest.main()
