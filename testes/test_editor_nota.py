"""Editor da nota com Markdown ao vivo (`static/editor-nota.js`): a lógica pura, executada no Node.

    .venv\\Scripts\\python -m unittest testes.test_editor_nota -v

Cobre: ida e volta exata do texto (marcas continuam no DOM), cada elemento, linha ativa contra inativa, continuação de lista,
atalhos, histórico, colar e casos com acento. O comportamento na tela (cursor, seleção, composição) é conferido no navegador.
"""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ARQUIVO = RAIZ / "static" / "editor-nota.js"
NODE = shutil.which("node")

AUXILIARES = """
const E = require(%s);
const linhasDe = t => t.split('\\n');
const info = t => { const l = linhasDe(t); const x = E.analisar(l); return l.map((s, i) => ({ ...x[i], pedacos: E.pedacosDaLinha(s, x[i]) })); };
const st = (texto, ini = texto.length, fim = ini) => ({ texto, ini, fim });
"""


def js(expr: str):
    codigo = AUXILIARES % json.dumps(str(ARQUIVO)) + f"process.stdout.write(JSON.stringify({expr}));"
    r = subprocess.run([NODE, "-"], input=codigo, capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


AMOSTRA = "\n".join([
    "# Subtítulo padrão", "## Dois ##", "###### Seis", "#semespaco", "**Teste** e __outro__ e ** Teste ** fora", "*Itálico* _também_ snake_case_aqui",
    "~~riscado~~ `a*b*c` [site](https://exemplo.com/a_b) https://exemplo.com.", "[mau](javascript:alert)", "- um", "  - dois", "1. três", "2) quatro",
    "- [ ] tarefa", "  * [x] feita **já**", "- ", "> citação", "> > dupla", "> - item citado", "---", "```js", "**não formata**", "```",
    "| a | b |", "|---|:-:|", "| 1 | **2** |", "", "   ", "ação, coração, é ü ñ", "e\u0301 decomposto", "\ttab",
])


@unittest.skipUnless(NODE, "Node não encontrado")
class Texto(unittest.TestCase):
    def test_ida_e_volta_exata_linha_a_linha(self):
        r = js(f"(() => {{ const t = {json.dumps(AMOSTRA)}; return info(t).map(x => E.textoDe(x.pedacos)).join('\\n') === t; }})()")
        self.assertTrue(r)

    def test_ida_e_volta_em_texto_aleatorio(self):
        r = js("""(() => {
            const pecas = ['*', '**', '_', '__', '~~', '`', '[', '](', 'https://a.b', ')', '# ', '- ', '1. ', '[ ] ', '> ', '|', '---', '```', ' ', '  ', 'á', 'x', '\\n', '\\t'];
            let s = 12345; const rnd = n => (s = (s * 1103515245 + 12345) % 2147483648) % n;
            for (let k = 0; k < 1500; k++) {
                let t = ''; for (let i = rnd(30); i >= 0; i--) t += pecas[rnd(pecas.length)];
                if (info(t).map(x => E.textoDe(x.pedacos)).join('\\n') !== t) return t;
            }
            return true;
        })()""")
        self.assertIs(r, True, r)


@unittest.skipUnless(NODE, "Node não encontrado")
class Elementos(unittest.TestCase):
    def tipos(self, texto):
        return js(f"info({json.dumps(texto)}).map(x => x.cls)")

    def test_titulos(self):
        self.assertEqual(self.tipos("# a\n## b\n### c\n#### d\n##### e\n###### f"), [f"md-h h{i}" for i in range(1, 7)])
        self.assertEqual(self.tipos("#semespaco\n####### sete"), ["md-p", "md-p"])
        p = js("info('# Subtítulo padrão')[0].pedacos")
        self.assertEqual((p[0]["marca"], p[0]["cls"], p[1]), ("# ", "mk", "Subtítulo padrão"))

    def test_negrito_italico_riscado_codigo(self):
        for t, tag, marca in (("**Teste**", "strong", "**"), ("__Teste__", "strong", "__"), ("*Itálico*", "em", "*"), ("_Itálico_", "em", "_"),
                              ("~~x~~", "del", "~~"), ("`x`", "code", "`")):
            p = js(f"E.tokensInline({json.dumps(t)})")
            self.assertEqual(p[0]["tag"], tag, t)
            self.assertEqual([p[0]["filhos"][0]["marca"], p[0]["filhos"][-1]["marca"]], [marca, marca], t)

    def test_marcas_com_espaco_por_dentro_nao_formatam(self):
        for t in ("** Teste **", "~~ a ~~", "* a *", "snake_case_aqui", "2 * 3 * 4"):
            self.assertEqual(js(f"E.tokensInline({json.dumps(t)})"), [t], t)

    def test_codigo_nao_formata_por_dentro(self):
        p = js("E.tokensInline('`a **b** c`')")
        self.assertEqual(p[0]["filhos"][1], "a **b** c")

    def test_links_so_http_https_mailto(self):
        p = js("E.tokensInline('[a](https://x.com) [b](mailto:a@b.c) http://y.com.')")
        self.assertEqual([x["href"] for x in p if isinstance(x, dict)], ["https://x.com", "mailto:a@b.c", "http://y.com"])
        self.assertEqual(p[0]["filhos"][-1]["marca"], "](https://x.com)")
        self.assertEqual(js("E.tokensInline('[a](javascript:alert(1)) [b](file:///c) data:text/html,x')"),
                         ["[a](javascript:alert(1)) [b](file:///c) data:text/html,x"])
        self.assertEqual([js(f"E.linkSeguro({json.dumps(u)})") for u in ("https://a", "mailto:a@b", "javascript:1", "data:x")],
                         [True, True, False, False])

    def test_listas_aninhadas_e_numeradas(self):
        r = js("info('- a\\n  - b\\n    1. c\\n  - d\\n- e\\n\\n  - f').map(x => [x.tipo, x.nivel])")
        self.assertEqual(r, [["lista", 0], ["lista", 1], ["lista", 2], ["lista", 1], ["lista", 0], ["vazia", 0], ["lista", 0]])
        self.assertEqual(js("info('- a')[0].pedacos[0]"), {"marca": "- ", "cls": "mk-li"})
        self.assertEqual(js("info('12. a')[0].pedacos[0]"), {"marca": "12. ", "cls": "mk-num"}, "número continua visível fora da linha ativa")

    def test_tarefas(self):
        a, b = js("info('- [ ] um\\n- [X] dois')")
        self.assertEqual((a["cls"], a["pedacos"][0]["marca"], a["pedacos"][1]["cls"]), ("li md-tarefa", "- [ ] ", "txt"))
        self.assertEqual(b["pedacos"][1]["cls"], "txt md-feito")
        self.assertEqual(js("E.alternarTarefa('a\\n- [ ] b\\n- [x] c', 1)"), "a\n- [x] b\n- [x] c")
        self.assertEqual(js("E.alternarTarefa('- [x] c', 0)"), "- [ ] c")

    def test_citacao_e_linha(self):
        r = js("info('> a\\n> > b\\n> # t\\n> - i\\n---\\n* * *').map(x => [x.tipo, x.cita, x.prefixo])")
        self.assertEqual(r, [["p", 1, "> "], ["p", 2, "> > "], ["titulo", 1, "> "], ["lista", 1, "> "], ["hr", 0, ""], ["hr", 0, ""]])

    def test_bloco_de_codigo_e_tabela(self):
        r = js("info('```\\n# a\\n\\n```\\nfim').map(x => [x.tipo, x.bloco])")
        self.assertEqual(r, [["cerca", 0], ["codigo", 0], ["codigo", 0], ["cerca", 0], ["p", None]])
        self.assertEqual(js("info('~~~\\nsem fim').map(x => x.tipo)"), ["cerca", "codigo"])
        r = js("info('x\\n| a | b |\\n|---|---|\\n| 1 | 2 |\\n\\ny').map(x => [x.tipo, x.bloco])")
        self.assertEqual(r, [["p", None], ["tabela", 1], ["tabela", 1], ["tabela", 1], ["vazia", None], ["p", None]])
        self.assertEqual(js("E.celulas('| a | b |')"), ["a", "b"])

    def test_linha_ativa_contra_inativa(self):
        t = "# a\n```\nb\n```\nc"
        ativas = lambda a, b: js(f"[...E.linhasAtivas(E.analisar(linhasDe({json.dumps(t)})), {a}, {b})].sort()")
        self.assertEqual(ativas(0, 0), [0])
        self.assertEqual(ativas(2, 2), [1, 2, 3], "cursor no bloco mostra o bloco inteiro cru")
        self.assertEqual(ativas(0, 4), [0, 1, 2, 3, 4], "seleção de várias linhas")
        css = js("E.CSS")
        self.assertIn(".ed-nota .ln:not(.ativa) .mk,.ed-nota .previa .mk{display:none}", css)
        self.assertIn(".md-linha-tabela:not(.ativa){display:none}", css)


@unittest.skipUnless(NODE, "Node não encontrado")
class Edicao(unittest.TestCase):
    def test_enter_continua_a_lista(self):
        for antes, depois in (("- a", "- a\n- "), ("  * a", "  * a\n  * "), ("9. a", "9. a\n10. "), ("2) a", "2) a\n3) "), ("- [x] a", "- [x] a\n- [ ] "), ("texto", "texto\n")):
            r = js(f"E.enter(st({json.dumps(antes)}))")
            self.assertEqual((r["texto"], r["ini"]), (depois, len(depois)), antes)

    def test_enter_em_item_vazio_encerra(self):
        for antes, depois in (("- a\n- ", "- a\n"), ("- [ ] ", ""), ("  1. ", "")):
            self.assertEqual(js(f"E.enter(st({json.dumps(antes)}))")["texto"], depois, antes)

    def test_enter_no_meio_e_shift_enter(self):
        self.assertEqual(js("E.enter(st('- ab', 3))")["texto"], "- a\n- b")
        self.assertEqual(js("E.enter(st('- ab', 0))")["texto"], "\n- ab", "antes do marcador só quebra")
        self.assertEqual(js("E.enter(st('- a'), true)")["texto"], "- a\n")
        self.assertEqual(js("E.enter(st('- abc', 2, 4))")["texto"], "- \nc", "com seleção, só quebra")

    def test_tab_e_shift_tab(self):
        r = js("E.tab(st('x\\n- a', 5), false)")
        self.assertEqual((r["texto"], r["ini"]), ("x\n  - a", 7))
        r = js("E.tab(st('x\\n  - a', 7), true)")
        self.assertEqual((r["texto"], r["ini"]), ("x\n- a", 5))
        self.assertEqual(js("E.tab(st('- a'), true)")["texto"], "- a")
        self.assertIsNone(js("E.tab(st('texto'), false)"), "fora de lista o Tab é do navegador")

    def test_atalhos(self):
        r = js("E.formatar(st('um dois', 3, 7), 'b')")
        self.assertEqual((r["texto"], r["ini"], r["fim"]), ("um **dois**", 5, 9))
        r = js("E.formatar(st('ação', 0, 4), 'i')")
        self.assertEqual((r["texto"], r["ini"], r["fim"]), ("*ação*", 1, 5))
        r = js("E.formatar(st('ver aqui', 4, 8), 'k')")
        self.assertEqual(r["texto"], "ver [aqui](https://)")
        self.assertEqual(r["texto"][r["ini"]:r["fim"]], "https://")
        self.assertEqual(js("E.formatar(st('a'), 'b')"), {"texto": "a****", "ini": 3, "fim": 3})

    def test_botao_item_de_lista(self):
        for antes, depois in (("", "- "), ("a", "a\n- "), ("a\n", "a\n- ")):
            self.assertEqual(js(f"E.topico(st({json.dumps(antes)}, 0))")["texto"], depois, repr(antes))

    def test_apagar(self):
        self.assertEqual(js("E.apagar(st('ação'), 'deleteContentBackward')")["texto"], "açã")
        self.assertEqual(js("E.apagar(st('e\\u0301'), 'deleteContentBackward')")["texto"], "", "letra com acento combinado sai inteira")
        self.assertEqual(js("E.apagar(st('a\\nb', 2), 'deleteContentBackward')")["texto"], "ab")
        self.assertEqual(js("E.apagar(st('a\\nb', 1), 'deleteContentForward')")["texto"], "ab")
        self.assertEqual(js("E.apagar(st('a', 0), 'deleteContentBackward')")["texto"], "a")
        self.assertEqual(js("E.apagar(st('um coração'), 'deleteWordBackward')")["texto"], "um ")
        self.assertEqual(js("E.apagar(st('um dois', 0), 'deleteWordForward')")["texto"], " dois")
        self.assertEqual(js("E.apagar(st('a\\nbc'), 'deleteSoftLineBackward')")["texto"], "a\n")
        r = js("E.apagar(st('um\\ndois\\ntrês', 1, 9), 'deleteByCut')")
        self.assertEqual((r["texto"], r["ini"]), ("urês", 1), "seleção de várias linhas")

    def test_colar_normaliza_quebra_de_linha_e_fica_texto_puro(self):
        r = js("E.substituir(st('ab', 1), '# é\\r\\n<b>x</b>\\r')")
        self.assertEqual((r["texto"], r["ini"]), ("a# é\n<b>x</b>\nb", 14))
        self.assertIn("<b>x</b>", js("E.tokensInline('<b>x</b>')")[0])

    def test_posicoes(self):
        self.assertEqual(js("E.posicaoParaLinha('ab\\ncd\\n', 3)"), {"linha": 1, "coluna": 0})
        self.assertEqual(js("E.posicaoParaLinha('ab\\ncd\\n', 2)"), {"linha": 0, "coluna": 2})
        self.assertEqual(js("E.posicaoParaLinha('ab\\ncd\\n', 6)"), {"linha": 2, "coluna": 0})
        self.assertEqual(js("E.linhaParaPosicao(['ab','cd',''], 1, 2)"), 5)


@unittest.skipUnless(NODE, "Node não encontrado")
class Historico(unittest.TestCase):
    def test_digitacao_junta_por_palavra_e_refaz(self):
        r = js("""(() => {
            let t = 0; const h = new E.Historico(() => t); let e = st('');
            const digitar = c => { const n = E.substituir(e, c); h.registrar(e, n, 'digitar', c); e = n; t += 100; };
            [...'olá você'].forEach(digitar);
            const a = h.desfazer(e), b = h.desfazer(a), c = h.desfazer(b), r1 = h.refazer(b);
            return [a.texto, b.texto, c, r1.texto];
        })()""")
        self.assertEqual(r, ["olá", "", None, "olá"])

    def test_pausa_lugar_e_outro_tipo_separam_passos_e_editar_apaga_o_refazer(self):
        r = js("""(() => {
            let t = 0; const h = new E.Historico(() => t); let e = st('');
            const passo = (n, tipo) => { h.registrar(e, n, tipo, 'x'); e = n; };
            passo(st('a'), 'digitar'); t = 5000; passo(st('ab'), 'digitar'); passo(st('a'), 'apagar');
            const v = []; let x = h.desfazer(e); v.push(x.texto);
            e = x; passo(st('abz'), 'digitar'); v.push(h.refazer(e));
            v.push(h.desfazer(e).texto);
            return v;
        })()""")
        self.assertEqual(r, ["ab", None, "ab"])


@unittest.skipUnless(NODE, "Node não encontrado")
class Desempenho(unittest.TestCase):
    def test_analise_de_2000_linhas(self):
        ms = js("(() => { const l = Array.from({length: 2000}, (_, i) => '- item **' + i + '** com [x](https://a.b)'); const a = Date.now(); for (let k = 0; k < 20; k++) E.analisar(l); return (Date.now() - a) / 20; })()")
        self.assertLess(ms, 50)


class Seguranca(unittest.TestCase):
    def test_sem_innerhtml_sem_caixas_e_sem_travessao(self):
        fonte = ARQUIVO.read_text(encoding="utf-8")
        for proibido in ("innerHTML", "insertAdjacentHTML", "outerHTML", "alert(", "confirm(", "prompt(", "\u2013", "\u2014"):
            self.assertNotIn(proibido, fonte)


class Integracao(unittest.TestCase):
    """O editor é o único da nota: sem a antiga caixa de texto, com as ligações que a tela usa."""

    def test_tela_usa_o_editor(self):
        html = (RAIZ / "static" / "index.html").read_text(encoding="utf-8")
        self.assertLess(html.index("/static/editor-nota.js"), html.index("EditorNota.criar($('note-view')"))
        for morto in ("note-edit", "mdRender", "mdInline", "autoAltura", "inserirNoEditor"):
            self.assertNotIn(morto, html, morto)
        for vivo in ('id="note-view"', 'id="md-dica"', "editorNota.definir(n.texto, n.id)", "editorNota.focar(noFim)", "editorNota.topico()",
                     "e.target.closest?.('#note-view')"):
            self.assertIn(vivo, html, vivo)

    def test_animacoes_acompanham(self):
        self.assertNotIn("note-edit", (RAIZ / "static" / "motion.js").read_text(encoding="utf-8"))
        css = (RAIZ / "static" / "motion.css").read_text(encoding="utf-8")
        self.assertNotIn("li.md-tarefa", css)
        self.assertIn(".md .md-tarefa input", css)
        self.assertIn(".ed-nota .ln.vazia{height:.75rem", ARQUIVO.read_text(encoding="utf-8"), "linha em branco não muda de altura com o cursor")


if __name__ == "__main__":
    unittest.main()
