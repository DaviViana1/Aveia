/* Editor de nota em Markdown com formatação ao vivo (como a edição ao vivo do Obsidian).
 *
 * Um contenteditable com um elemento por linha. O textContent de cada linha é EXATAMENTE a linha do Markdown: as marcas
 * ficam no DOM, em spans, e o CSS as esconde fora da linha ativa. O texto (string) é a única fonte da verdade; o DOM é
 * sempre montado a partir dele, com createElement e textContent. As regras de reconhecimento são as do renderizador antigo.
 *
 * Primeira metade: lógica pura (sem DOM), testada no Node. Segunda metade: ligação com o navegador.
 */
(function (raiz) {
    'use strict';

    // ---------- Regras (as mesmas do renderizador da nota) ----------
    const MD_LISTA = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
    const MD_LISTA_ED = /^(\s*)([-*+]|\d+[.)])\s+(\[[ xX]\]\s+)?(.*)$/;
    const MD_TABELA_SEP = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;
    const MD_CERCA = /^\s*(```|~~~)/;
    const MD_TITULO = /^(#{1,6})\s+(.+?)(?:\s+#+)?\s*$/;
    const MD_HR = /^\s{0,3}([-*_])(\s*\1){2,}\s*$/;
    const MD_CITA = /^\s{0,3}>/;
    const MD_CITA_PREFIXO = /^\s{0,3}>\s?/;
    const MD_INLINE = [
        { re: /`([^`\n]+)`/, tag: 'code', cru: true },
        { re: /\[([^\]\n]+)\]\(((?:https?:\/\/|mailto:)[^\s)]+)\)/, tag: 'a' },
        { re: /\*\*(?=\S)(.+?)(?<=\S)\*\*|__(?=\S)(.+?)(?<=\S)__/, tag: 'strong' },
        { re: /~~(?=\S)(.+?)(?<=\S)~~/, tag: 'del' },
        { re: /\*(?=[^\s*])(.+?)(?<=[^\s*])\*|(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)/, tag: 'em' },
        { re: /https?:\/\/[^\s<]*[^\s<.,;:!?)\]]/, tag: 'a', auto: true },
    ];
    const linkSeguro = u => /^(https?:\/\/|mailto:)/i.test(u);

    // ---------- Texto para pedaços ----------
    // Pedaço: string | { marca: 'texto', cls } (marca de Markdown) | { tag, cls?, href?, filhos: [] }
    const marca = (texto, cls = 'mk') => ({ marca: texto, cls });

    function tokensInline(texto) {
        const saida = [];
        while (texto) {
            let melhor = null;
            for (const r of MD_INLINE) {
                const m = r.re.exec(texto);
                if (m && (!melhor || m.index < melhor.m.index)) melhor = { r, m };
            }
            if (!melhor) { saida.push(texto); break; }
            const { r, m } = melhor;
            if (m.index) saida.push(texto.slice(0, m.index));
            const todo = m[0];
            if (r.auto) saida.push({ tag: 'a', href: todo, filhos: [todo] });
            else if (r.tag === 'a') {
                saida.push({ tag: 'a', href: m[2], filhos: [marca('['), ...tokensInline(m[1]), marca(todo.slice(1 + m[1].length))] });
            } else {
                const dentro = m[1] ?? m[2];
                const n = r.cru ? 1 : (r.tag === 'em' ? 1 : 2);
                saida.push({ tag: r.tag, filhos: [marca(todo.slice(0, n)), ...(r.cru ? [dentro] : tokensInline(dentro)), marca(todo.slice(todo.length - n))] });
            }
            texto = texto.slice(m.index + todo.length);
        }
        return saida;
    }

    const textoDe = pedacos => pedacos.map(p => typeof p === 'string' ? p : p.marca !== undefined ? p.marca : textoDe(p.filhos)).join('');

    function iniciaBloco(t, prox) {
        return MD_CERCA.test(t) || /^#{1,6}\s/.test(t) || MD_CITA.test(t) || MD_LISTA.test(t) || MD_HR.test(t)
            || (t.includes('|') && prox !== undefined && MD_TABELA_SEP.test(prox) && prox.includes('-'));
    }
    const ehTabela = (t, prox) => t.includes('|') && prox !== undefined && MD_TABELA_SEP.test(prox) && prox.includes('-');

    // Uma informação por linha: { tipo, cls, nivel, cita, bloco, prefixo, corpo }. `bloco` é o índice da primeira linha de um bloco
    // de código ou tabela (tudo nele fica ativo junto); `prefixo` são as marcas de citação; `corpo` é a linha sem elas.
    function analisar(linhas) {
        const saida = linhas.map(l => ({ tipo: 'p', cls: '', nivel: 0, cita: 0, bloco: null, prefixo: '', corpo: l }));
        analisarTrecho(saida.map((_, i) => i), saida, 0);
        for (const x of saida) {
            x.cls = [x.tipo === 'titulo' ? 'md-h h' + x.grau : {
                p: 'md-p', vazia: 'vazia', hr: 'md-hr-ln', lista: 'li', tarefa: 'li md-tarefa', cerca: 'md-cerca', codigo: 'md-codigo',
                tabela: 'md-linha-tabela',
            }[x.tipo], x.cita ? 'md-quote' : '', x.borda || ''].filter(Boolean).join(' ');
        }
        return saida;
    }

    function analisarTrecho(ids, saida, cita) {
        let k = 0, pilha = [];
        const t = j => saida[ids[j]].corpo;
        while (k < ids.length) {
            const linha = t(k), x = saida[ids[k]];
            let m;
            if (!linha.trim()) { x.tipo = 'vazia'; pilha = []; k++; continue; }
            if ((m = MD_CERCA.exec(linha))) {
                const cerca = m[1], bloco = ids[k];
                x.tipo = 'cerca'; x.bloco = bloco; x.borda = 'abre'; k++;
                while (k < ids.length && !t(k).trim().startsWith(cerca)) { const c = saida[ids[k++]]; c.tipo = 'codigo'; c.bloco = bloco; }
                if (k < ids.length) { const f = saida[ids[k++]]; f.tipo = 'cerca'; f.bloco = bloco; f.borda = 'fecha'; }
                pilha = []; continue;
            }
            if ((m = MD_TITULO.exec(linha))) { x.tipo = 'titulo'; x.grau = m[1].length; pilha = []; k++; continue; }
            if (MD_HR.test(linha)) { x.tipo = 'hr'; pilha = []; k++; continue; }
            if (MD_CITA.test(linha)) {
                const grupo = [];
                while (k < ids.length && MD_CITA.test(t(k))) {
                    const q = saida[ids[k]], pre = MD_CITA_PREFIXO.exec(q.corpo)[0];
                    q.prefixo += pre; q.corpo = q.corpo.slice(pre.length); q.cita = cita + 1; grupo.push(ids[k]); k++;
                }
                analisarTrecho(grupo, saida, cita + 1);
                pilha = []; continue;
            }
            if (ehTabela(linha, k + 1 < ids.length ? t(k + 1) : undefined)) {
                const bloco = ids[k];
                const linhaT = () => { const c = saida[ids[k++]]; c.tipo = 'tabela'; c.bloco = bloco; };
                linhaT(); linhaT();
                while (k < ids.length && t(k).trim() && t(k).includes('|')) linhaT();
                pilha = []; continue;
            }
            if ((m = MD_LISTA.exec(linha))) {
                const largura = m[1].replace(/\t/g, '    ').length;
                while (pilha.length && largura < pilha[pilha.length - 1]) pilha.pop();
                if (!pilha.length || largura > pilha[pilha.length - 1]) pilha.push(largura);
                x.nivel = pilha.length - 1;
                x.tipo = /^\[( |x|X)\]\s+(.*)$/.test(m[3]) ? 'tarefa' : 'lista';
                k++; continue;
            }
            pilha = [];
            x.tipo = 'p'; k++;
            while (k < ids.length && t(k).trim() && !iniciaBloco(t(k), k + 1 < ids.length ? t(k + 1) : undefined)) k++;   // demais linhas já são 'p'
        }
    }

    // Os pedaços de uma linha analisada. textoDe(pedacosDaLinha(linha, info)) === linha, sempre.
    function pedacosDaLinha(linha, info) {
        const pre = info.prefixo ? [marca(info.prefixo)] : [];
        const c = info.corpo;
        let m;
        switch (info.tipo) {
            case 'titulo': {
                m = MD_TITULO.exec(c);
                const ini = c.indexOf(m[2], m[1].length), fim = ini + m[2].length;
                return [...pre, marca(c.slice(0, ini)), ...tokensInline(m[2]), ...(fim < c.length ? [marca(c.slice(fim))] : [])];
            }
            case 'hr': return [...pre, marca(c)];
            case 'cerca': return [...pre, marca(c)];
            case 'codigo': case 'tabela': return c ? [...pre, c] : pre;
            case 'lista': case 'tarefa': {
                m = MD_LISTA.exec(c);
                const ind = m[1], resto = m[3];
                const sinal = c.slice(ind.length, c.length - resto.length);
                const saida = [...pre];
                if (ind) saida.push({ tag: 'span', cls: 'ind', filhos: [ind] });
                if (info.tipo === 'lista') {
                    saida.push(marca(sinal, /\d/.test(m[2]) ? 'mk-num' : 'mk-li'));
                    saida.push(...tokensInline(resto));
                } else {
                    const tf = /^\[( |x|X)\]\s+(.*)$/.exec(resto);
                    saida.push(marca(sinal + resto.slice(0, resto.length - tf[2].length), 'mk mk-tarefa'));
                    saida.push({ tag: 'span', cls: tf[1] !== ' ' ? 'txt md-feito' : 'txt', filhos: tokensInline(tf[2]) });
                }
                return saida;
            }
            default: return [...pre, ...tokensInline(c)];
        }
    }

    const celulas = s => s.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());

    // Linhas ativas (mostram as marcas): as tocadas pela seleção, mais o bloco inteiro quando é código ou tabela.
    function linhasAtivas(infos, linhaIni, linhaFim) {
        const ativas = new Set(), blocos = new Set();
        for (let i = linhaIni; i <= linhaFim && i < infos.length; i++) { ativas.add(i); if (infos[i].bloco !== null) blocos.add(infos[i].bloco); }
        if (blocos.size) infos.forEach((x, i) => { if (blocos.has(x.bloco)) ativas.add(i); });
        return ativas;
    }

    // ---------- Posições ----------
    function posicaoParaLinha(texto, pos) {
        let linha = 0, inicio = 0, i = texto.indexOf('\n');
        while (i >= 0 && i < pos) { linha++; inicio = i + 1; i = texto.indexOf('\n', inicio); }
        return { linha, coluna: pos - inicio };
    }
    function linhaParaPosicao(linhas, linha, coluna) {
        let p = 0;
        for (let i = 0; i < linha; i++) p += linhas[i].length + 1;
        return p + coluna;
    }

    // ---------- Edição: tudo é (estado { texto, ini, fim }) => novo estado ----------
    const limpar = s => String(s ?? '').replace(/\r\n?/g, '\n');
    function substituir(e, txt, a = e.ini, b = e.fim) {
        txt = limpar(txt);
        return { texto: e.texto.slice(0, a) + txt + e.texto.slice(b), ini: a + txt.length, fim: a + txt.length };
    }

    function linhaEm(texto, pos) {
        const ini = pos > 0 ? texto.lastIndexOf('\n', pos - 1) + 1 : 0;
        const f = texto.indexOf('\n', pos), fim = f < 0 ? texto.length : f;
        return { ini, fim, texto: texto.slice(ini, fim) };
    }

    // Enter: continua a lista; em item vazio, encerra. `simples` (Shift+Enter) só quebra a linha.
    function enter(e, simples = false) {
        const l = linhaEm(e.texto, e.ini), item = MD_LISTA_ED.exec(l.texto);
        if (!simples && e.ini === e.fim && item && e.ini - l.ini >= l.texto.length - item[4].length) {
            if (!item[4].trim()) return substituir(e, '', l.ini, l.fim);
            const prox = /\d/.test(item[2]) ? (parseInt(item[2], 10) + 1) + item[2].slice(-1) : item[2];
            return substituir(e, '\n' + item[1] + prox + ' ' + (item[3] ? '[ ] ' : ''));
        }
        return substituir(e, '\n');
    }

    // Tab / Shift+Tab: recuam e avançam o item de lista. Devolve null fora de uma lista (o Tab segue para o navegador).
    function tab(e, voltar) {
        const l = linhaEm(e.texto, e.ini), item = MD_LISTA_ED.exec(l.texto);
        if (!item) return null;
        if (voltar) {
            const tirar = Math.min(2, item[1].length);
            return { texto: e.texto.slice(0, l.ini) + e.texto.slice(l.ini + tirar), ini: Math.max(l.ini, e.ini - tirar), fim: Math.max(l.ini, e.fim - tirar) };
        }
        return { texto: e.texto.slice(0, l.ini) + '  ' + e.texto.slice(l.ini), ini: e.ini + 2, fim: e.fim + 2 };
    }

    // Ctrl+B, Ctrl+I, Ctrl+K
    function formatar(e, tecla) {
        const trecho = e.texto.slice(e.ini, e.fim);
        if (tecla === 'b' || tecla === 'i') {
            const m = tecla === 'b' ? '**' : '*';
            const r = substituir(e, m + trecho + m);
            return { texto: r.texto, ini: e.ini + m.length, fim: e.ini + m.length + trecho.length };
        }
        if (tecla === 'k') {
            const r = substituir(e, `[${trecho}](https://)`);
            return { texto: r.texto, ini: e.ini + trecho.length + 3, fim: e.ini + trecho.length + 11 };
        }
        return null;
    }

    // Apagar. tipo: inputType do navegador (deleteContentBackward, deleteWordForward...).
    function apagar(e, tipo) {
        if (e.ini !== e.fim) return substituir(e, '');
        const t = e.texto, p = e.ini, frente = /Forward$/.test(tipo);
        let alvo;
        if (/Word/.test(tipo)) {
            const m = frente ? /^(\s*(?:[\p{L}\p{M}\p{N}_]+|[^\s\p{L}\p{M}\p{N}_]+)|\s+)/u.exec(t.slice(p))
                : /((?:[\p{L}\p{M}\p{N}_]+|[^\s\p{L}\p{M}\p{N}_]+)[^\S\n]*|\n|[^\S\n]+)$/u.exec(t.slice(0, p));
            alvo = m ? (frente ? p + m[0].length : p - m[0].length) : p;
        } else if (/Line/.test(tipo)) {
            const l = linhaEm(t, p);
            alvo = frente ? (p === l.fim ? p + 1 : l.fim) : (p === l.ini ? p - 1 : l.ini);
        } else {
            const pedaco = frente ? t.slice(p, p + 32) : t.slice(Math.max(0, p - 32), p);
            const g = typeof Intl !== 'undefined' && Intl.Segmenter ? [...new Intl.Segmenter().segment(pedaco)].map(s => s.segment) : Array.from(pedaco);
            const n = g.length ? (frente ? g[0] : g[g.length - 1]).length : 0;
            alvo = frente ? p + n : p - n;
        }
        alvo = Math.max(0, Math.min(t.length, alvo));
        return substituir(e, '', Math.min(p, alvo), Math.max(p, alvo));
    }

    // Botão "item de lista"
    function topico(e) {
        const fim = e.texto.length;
        return substituir({ texto: e.texto, ini: fim, fim }, (!e.texto || e.texto.endsWith('\n') ? '' : '\n') + '- ');
    }

    function alternarTarefa(texto, linha) {
        const ls = texto.split('\n');
        ls[linha] = ls[linha].replace(/\[( |x|X)\]/, (_, c) => c === ' ' ? '[x]' : '[ ]');
        return ls.join('\n');
    }

    // ---------- Histórico (desfazer e refazer) ----------
    // Guarda o estado ANTES de cada passo. Digitação seguida, sem pausa e no mesmo lugar, vira um passo só (por palavra).
    class Historico {
        constructor(agora = () => Date.now(), limite = 500) { this.agora = agora; this.limite = limite; this.limpar(); }
        limpar() { this.passado = []; this.futuro = []; this.ultimo = null; }
        registrar(antes, depois, tipo = '', digitado = '') {
            const t = this.agora(), u = this.ultimo;
            const junta = tipo === 'digitar' && u && u.tipo === 'digitar' && t - u.t < 1000 && antes.ini === u.fim && antes.ini === antes.fim
                && !(/\s/.test(digitado) && !/\s/.test(u.digitado));
            if (!junta) { this.passado.push({ ...antes }); if (this.passado.length > this.limite) this.passado.shift(); }
            this.futuro = [];
            this.ultimo = { tipo, t, fim: depois.ini, digitado };
        }
        desfazer(atual) { if (!this.passado.length) return null; this.futuro.push({ ...atual }); this.ultimo = null; return this.passado.pop(); }
        refazer(atual) { if (!this.futuro.length) return null; this.passado.push({ ...atual }); this.ultimo = null; return this.futuro.pop(); }
    }

    // ---------- Aparência (complementa as classes .md do index.html; mesmas fontes e cores) ----------
    const CSS = `
.ed-nota{outline:none;white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;caret-color:#B18A65;min-height:3rem;cursor:text;position:relative}
.md.ed-nota>*+*{margin-top:0}
.ed-nota.sem-texto::before{content:attr(data-placeholder);position:absolute;left:0;top:0;right:0;pointer-events:none;color:rgba(177,138,101,.5)}
.ed-nota .ln{min-height:1lh}
/* Linha em branco vale o espaço entre blocos (.75rem), com ou sem o cursor: o texto não pula ao passar por ela */
.ed-nota .ln.vazia{height:.75rem;min-height:.75rem;line-height:.75rem}
.ed-nota .ln.vazia:last-child{height:auto;min-height:1lh;line-height:inherit}
.ed-nota .ln:not(.ativa) .mk,.ed-nota .previa .mk{display:none}
.ed-nota .mk,.ed-nota .ln.ativa .mk-li{color:rgba(38,47,58,.35)}
.ed-nota .md-h{margin-top:.5rem}
.ed-nota>.md-h:first-child{margin-top:0}
.ed-nota .md-h.h1{font-size:1.75rem}.ed-nota .md-h.h2{font-size:1.45rem}.ed-nota .md-h.h3{font-size:1.2rem}
.ed-nota .md-h.h4,.ed-nota .md-h.h5,.ed-nota .md-h.h6{font-family:'Inter',sans-serif;font-size:1.05rem;font-weight:600}
.ed-nota .md-quote{margin-top:0}
/* Blocos diferentes encostados (sem linha em branco) mantêm o mesmo respiro do renderizador antigo */
.ed-nota .md-h+.ln:not(.vazia):not(.md-h),.ed-nota .md-p+.li,.ed-nota .li+.md-p,.ed-nota .ln:not(.vazia)+.previa,.ed-nota .md-linha-tabela+.ln:not(.vazia):not(.md-linha-tabela),.ed-nota .ln:not(.vazia):not(.md-quote)+.ln.md-quote,.ed-nota .md-quote+.ln:not(.vazia):not(.md-quote){margin-top:.75rem}
.ed-nota .ln:not(.vazia)+.md-h{margin-top:1.25rem}
.ed-nota .li{--recuo:calc((var(--nivel) + 1) * 1.4rem);padding-left:var(--recuo);text-indent:calc(-1 * var(--recuo))}
.ed-nota .li.md-quote{padding-left:calc(var(--recuo) + 1rem)}
.ed-nota .li *{text-indent:0}
.ed-nota .ind{display:inline-block;width:calc(var(--nivel) * 1.4rem);overflow:hidden;white-space:pre;vertical-align:top}
.ed-nota .mk-li,.ed-nota .mk-num{display:inline-block;min-width:1.4rem;white-space:pre;position:relative}
.ed-nota .mk-num{color:#B18A65}
.ed-nota .ln:not(.ativa) .mk-li{color:transparent}
.ed-nota .ln:not(.ativa) .mk-li::after{content:'\\2022';position:absolute;left:.25rem;top:0;color:#B18A65}
.ed-nota .ln:not(.ativa):not([data-nivel="0"]) .mk-li::after{content:'\\25E6'}
.ed-nota .li+.li{margin-top:.25rem}
.ed-nota .li.md-tarefa:not(.ativa){--recuo:calc(var(--nivel) * 1.4rem + 1.7rem)}
.ed-nota .md-tarefa .caixa{display:inline-block;width:1.7rem;user-select:none}
.ed-nota .md-tarefa .caixa input{accent-color:#B18A65;display:inline-grid;width:1.1rem;height:1.1rem;vertical-align:middle;position:relative;top:-1px;cursor:pointer;margin:0}
.ed-nota .md-tarefa.ativa .caixa{display:none}
.ed-nota .md-tarefa .mk-tarefa{display:inline}
.ed-nota .md-tarefa:not(.ativa) .mk-tarefa{display:none}
.ed-nota .md-tarefa.ativa{--recuo:calc(var(--nivel) * 1.4rem)}
.ed-nota .md-hr-ln:not(.ativa){position:relative}
.ed-nota .md-hr-ln:not(.ativa)::after{content:'';position:absolute;left:0;right:0;top:50%;border-top:1px solid rgba(177,138,101,.3)}
.ed-nota .md-cerca,.ed-nota .md-codigo{background:rgba(38,47,58,.05);padding-left:1rem;padding-right:1rem;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.9rem}
.ed-nota .md-cerca.abre{border-radius:.75rem .75rem 0 0}.ed-nota .md-cerca.fecha{border-radius:0 0 .75rem .75rem}
.ed-nota .md-cerca:not(.ativa){min-height:.75rem;height:.75rem;overflow:hidden}
.ed-nota .md-linha-tabela:not(.ativa){display:none}
.ed-nota .previa{white-space:normal;user-select:none}
`;

    const api = {
        tokensInline, textoDe, analisar, pedacosDaLinha, linhasAtivas, posicaoParaLinha, linhaParaPosicao, celulas, linkSeguro,
        substituir, enter, tab, formatar, apagar, topico, alternarTarefa, Historico, CSS,
    };
    if (typeof module !== 'undefined' && module.exports) module.exports = api;

    // ---------- Navegador ----------
    function criar(el, opcoes = {}) {
        const doc = el.ownerDocument, win = doc.defaultView;
        const { aoMudar = () => {}, aoFocar = () => {}, aoSair = () => {} } = opcoes;
        if (!doc.getElementById('ed-nota-css')) {
            const s = doc.createElement('style'); s.id = 'ed-nota-css'; s.textContent = CSS; doc.head.append(s);
        }
        el.classList.add('md', 'ed-nota');
        el.contentEditable = 'true';
        el.spellcheck = true;
        el.setAttribute('role', 'textbox');
        el.setAttribute('aria-multiline', 'true');
        el.setAttribute('translate', 'no');
        if (opcoes.placeholder) { el.dataset.placeholder = opcoes.placeholder; el.setAttribute('aria-label', 'Texto da nota'); }

        const historico = new Historico();
        let original = '', texto = '', sel = { ini: 0, fim: 0 }, chave;
        let linhas = [''], infos = [], els = [], chaves = [], ativas = new Set();
        let compondo = false, apertado = false, linkClicado = null;

        const no = (tag, cls) => { const e = doc.createElement(tag); if (cls) e.className = cls; return e; };
        const estado = () => ({ texto, ini: sel.ini, fim: sel.fim });
        const focado = () => doc.activeElement === el;

        function montar(pai, pedacos) {
            for (const p of pedacos) {
                if (typeof p === 'string') pai.append(doc.createTextNode(p));
                else if (p.marca !== undefined) { const s = no('span', p.cls); s.textContent = p.marca; pai.append(s); }
                else {
                    const e = no(p.tag, p.cls);
                    if (p.tag === 'a' && linkSeguro(p.href)) { e.href = p.href; e.target = '_blank'; e.rel = 'noopener noreferrer'; }
                    montar(e, p.filhos); pai.append(e);
                }
            }
        }

        function montarLinha(i) {
            const x = infos[i], d = no('div', 'ln ' + x.cls);
            if (x.tipo === 'lista' || x.tipo === 'tarefa') { d.style.setProperty('--nivel', x.nivel); d.dataset.nivel = x.nivel; }
            montar(d, pedacosDaLinha(linhas[i], x));
            if (x.tipo === 'tarefa') {
                const caixa = no('span', 'caixa'), cb = no('input');
                caixa.contentEditable = 'false';
                cb.type = 'checkbox'; cb.checked = d.querySelector('.txt').classList.contains('md-feito');
                caixa.append(cb);
                d.insertBefore(caixa, d.querySelector('.mk-tarefa'));
            }
            if (!linhas[i].length) d.append(no('br'));
            return d;
        }

        function desenhar() {
            linhas = texto.split('\n');
            infos = analisar(linhas);
            const novas = linhas.map((l, i) => `${infos[i].cls}\u0001${infos[i].nivel}\u0001${infos[i].prefixo.length}\u0001${l}`);
            el.querySelectorAll(':scope > .previa').forEach(p => p.remove());
            const nossos = new Set(els);
            [...el.childNodes].forEach(n => { if (!nossos.has(n)) n.remove(); });
            els.forEach((d, i) => { if (d.parentNode !== el) chaves[i] = null; });
            // Só as linhas que mudaram são refeitas (nota longa continua fluida)
            let ini = 0, fimA = chaves.length, fimB = novas.length;
            while (ini < fimA && ini < fimB && chaves[ini] === novas[ini]) ini++;
            while (fimA > ini && fimB > ini && chaves[fimA - 1] === novas[fimB - 1]) { fimA--; fimB--; }
            const depois = els[fimA] && els[fimA].parentNode === el ? els[fimA] : null;
            els.slice(ini, fimA).forEach(d => d.remove());
            const bloco = doc.createDocumentFragment(), feitas = [];
            for (let i = ini; i < fimB; i++) { const d = montarLinha(i); feitas.push(d); bloco.append(d); }
            el.insertBefore(bloco, depois);
            els.splice(ini, fimA - ini, ...feitas);
            chaves = novas;
            infos.forEach((x, i) => {
                els[i].classList.toggle('ativa', ativas.has(i));
                if (x.tipo === 'tarefa') els[i].querySelector('input').dataset.linha = i;
                if (x.tipo === 'tabela' && x.bloco === i) els[i].before(montarTabela(i));
            });
            el.classList.toggle('sem-texto', !texto);
        }

        // Tabela formatada, mostrada quando o cursor está fora dela (as linhas cruas ficam escondidas)
        function montarTabela(i) {
            const caixa = no('div', 'previa overflow-x-auto'), tb = no('table', 'md-tabela'), cab = no('thead'), corpo = no('tbody');
            caixa.contentEditable = 'false'; caixa.dataset.bloco = i;
            const alinh = celulas(infos[i + 1].corpo).map(c => c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : '');
            for (let k = i; k < infos.length && infos[k].bloco === i; k++) {
                if (k === i + 1) continue;
                const tr = no('tr'); tr.dataset.linha = k;
                celulas(infos[k].corpo).forEach((c, j) => { const x = no(k === i ? 'th' : 'td'); if (alinh[j]) x.style.textAlign = alinh[j]; montar(x, tokensInline(c)); tr.append(x); });
                (k === i ? cab : corpo).append(tr);
            }
            tb.append(cab, corpo); caixa.append(tb);
            caixa.hidden = ativas.has(i);
            return caixa;
        }

        function marcarAtivas() {
            let novas = new Set();
            if (focado()) novas = linhasAtivas(infos, posicaoParaLinha(texto, sel.ini).linha, posicaoParaLinha(texto, sel.fim).linha);
            ativas.forEach(i => { if (!novas.has(i)) els[i]?.classList.remove('ativa'); });
            novas.forEach(i => els[i]?.classList.add('ativa'));
            ativas = novas;
            el.querySelectorAll(':scope > .previa').forEach(p => { p.hidden = ativas.has(+p.dataset.bloco); });
        }

        // ----- Seleção: posição no DOM <-> posição no texto -----
        function posDoDom(alvo, desloc) {
            if (alvo === el) {
                for (let k = desloc; k < el.childNodes.length; k++) { const i = els.indexOf(el.childNodes[k]); if (i >= 0) return linhaParaPosicao(linhas, i, 0); }
                return texto.length;
            }
            let d = alvo;
            while (d && d.parentNode !== el) d = d.parentNode;
            if (!d) return null;
            if (d.classList && d.classList.contains('previa')) return linhaParaPosicao(linhas, +d.dataset.bloco, 0);
            const i = els.indexOf(d);
            if (i < 0) return null;
            const r = doc.createRange(); r.setStart(d, 0); r.setEnd(alvo, desloc);
            return linhaParaPosicao(linhas, i, Math.min(r.toString().length, linhas[i].length));
        }

        function lerSelecao() {
            const s = doc.getSelection();
            if (!s || !s.rangeCount || !el.contains(s.anchorNode) || !el.contains(s.focusNode)) return false;
            const a = posDoDom(s.anchorNode, s.anchorOffset), f = posDoDom(s.focusNode, s.focusOffset);
            if (a === null || f === null) return false;
            sel = { ini: Math.min(a, f), fim: Math.max(a, f) };
            return true;
        }

        function pontoNoDom(pos) {
            const { linha, coluna } = posicaoParaLinha(texto, pos), d = els[linha];
            const w = doc.createTreeWalker(d, 4 /* SHOW_TEXT */);
            let resta = coluna, t = null;
            while ((t = w.nextNode())) { if (resta <= t.length) return [t, resta]; resta -= t.length; }
            return [d, 0];
        }

        function porSelecao() {
            const s = doc.getSelection();
            const [a, i] = pontoNoDom(sel.ini), [b, f] = pontoNoDom(sel.fim);
            s.setBaseAndExtent(a, i, b, f);
        }

        function mostrarCursor() {
            const s = doc.getSelection();
            if (!s.rangeCount) return;
            let r = s.getRangeAt(0).getClientRects()[0];
            if (!r) r = els[posicaoParaLinha(texto, sel.fim).linha].getBoundingClientRect();
            const topo = 72, base = win.innerHeight - 120;
            if (r.bottom > base) win.scrollBy(0, r.bottom - base);
            else if (r.top < topo) win.scrollBy(0, r.top - topo);
        }

        // Aplica um estado novo: registra no histórico, redesenha, repõe o cursor e avisa quem salva
        function aplicar(novo, tipo = '', digitado = '') {
            if (!novo) return;
            const mudou = novo.texto !== texto;
            if (mudou && tipo !== 'historico') historico.registrar(estado(), novo, tipo, digitado);
            texto = novo.texto; sel = { ini: novo.ini, fim: novo.fim };
            desenhar();
            if (focado()) { marcarAtivas(); porSelecao(); mostrarCursor(); }
            if (mudou) { original = texto; aoMudar(texto, chave); }
        }

        const desfazer = () => aplicar(historico.desfazer(estado()), 'historico');
        const refazer = () => aplicar(historico.refazer(estado()), 'historico');

        // Plano B: o navegador mexeu no DOM sem pedir licença (composição, IME). Relê o texto a partir das linhas.
        function lerDom() {
            const partes = [];
            el.childNodes.forEach(n => { if (!(n.classList && n.classList.contains('previa'))) partes.push(n.textContent); });
            return limpar(partes.join('\n'));
        }
        function sincronizarDoDom() {
            const novo = lerDom();
            const s = doc.getSelection();
            let col = null, i = -1;
            if (s.rangeCount && el.contains(s.focusNode)) {
                let d = s.focusNode;
                while (d && d.parentNode !== el) d = d.parentNode;
                if (d) {
                    i = [...el.childNodes].filter(n => !(n.classList && n.classList.contains('previa'))).indexOf(d);
                    const r = doc.createRange(); r.setStart(d, 0); r.setEnd(s.focusNode, s.focusOffset); col = r.toString().length;
                }
            }
            chaves = chaves.map((c, k) => els[k] && els[k].textContent === linhas[k] && k !== i ? c : null);
            const pos = i >= 0 ? linhaParaPosicao(novo.split('\n'), i, col) : Math.min(sel.ini, novo.length);
            aplicar({ texto: novo, ini: pos, fim: pos }, 'digitar');
        }

        // ----- Eventos -----
        el.addEventListener('beforeinput', e => {
            const tipo = e.inputType;
            if (compondo || tipo === 'insertCompositionText' || e.isComposing) return;
            e.preventDefault();
            lerSelecao();
            if (tipo === 'insertText') return aplicar(substituir(estado(), e.data ?? ''), 'digitar', e.data ?? '');
            if (tipo === 'insertParagraph') return aplicar(enter(estado()));
            if (tipo === 'insertLineBreak') return aplicar(enter(estado(), true));
            if (tipo.startsWith('delete')) return aplicar(apagar(estado(), tipo), 'apagar');
            if (tipo === 'historyUndo') return desfazer();
            if (tipo === 'historyRedo') return refazer();
            if (tipo === 'insertReplacementText' || tipo === 'insertFromYank') {   // correção do dicionário
                const r = e.getTargetRanges()[0];
                if (r) { const a = posDoDom(r.startContainer, r.startOffset), b = posDoDom(r.endContainer, r.endOffset); sel = { ini: a, fim: b }; }
                return aplicar(substituir(estado(), e.dataTransfer?.getData('text/plain') ?? e.data ?? ''));
            }
        });
        el.addEventListener('input', e => { if (!compondo && !e.isComposing) sincronizarDoDom(); else { const t = lerDom(); if (t !== original) { original = t; aoMudar(t, chave); } } });

        let antesDaComposicao = null, passosDaComposicao = 0;
        el.addEventListener('compositionstart', () => {
            lerSelecao();
            antesDaComposicao = estado();
            passosDaComposicao = historico.passado.length;
            if (sel.ini !== sel.fim) aplicar(substituir(estado(), ''));
            compondo = true;
        });
        el.addEventListener('compositionend', () => {
            if (!compondo) return;
            compondo = false;
            const antes = antesDaComposicao, passos = passosDaComposicao;
            sincronizarDoDom();
            // Um acento (tecla morta) junta com a digitação em volta, em vez de virar um passo estranho
            if (antes && historico.passado.length > passos) historico.passado.splice(passos, Infinity, antes);
        });

        el.addEventListener('keydown', e => {
            if (e.isComposing || compondo) return;
            const ctrl = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
            if (e.key === 'Escape') { el.blur(); return; }
            lerSelecao();
            if (e.key === 'Tab' && !ctrl && !e.altKey) {
                const r = tab(estado(), e.shiftKey);
                if (r) { e.preventDefault(); aplicar(r); }
                return;
            }
            if (ctrl && !e.altKey) {
                if (k === 'z') { e.preventDefault(); return e.shiftKey ? refazer() : desfazer(); }
                if (k === 'y' && !e.shiftKey) { e.preventDefault(); return refazer(); }
                if (!e.shiftKey && (k === 'b' || k === 'i' || k === 'k')) { e.preventDefault(); return aplicar(formatar(estado(), k)); }
                if (k === 'u') e.preventDefault();
            }
            // Setas não entram sozinhas em linhas escondidas (tabela e cercas de código fora de foco)
            if (!ctrl && !e.shiftKey && !e.altKey && sel.ini === sel.fim && /^Arrow/.test(e.key)) {
                const { linha, coluna } = posicaoParaLinha(texto, sel.ini);
                let alvo = -1, col = coluna;
                if (e.key === 'ArrowDown') alvo = linha + 1;
                else if (e.key === 'ArrowUp') alvo = linha - 1;
                else if (e.key === 'ArrowRight' && coluna === linhas[linha].length) { alvo = linha + 1; col = 0; }
                else if (e.key === 'ArrowLeft' && coluna === 0) { alvo = linha - 1; col = Infinity; }
                const x = infos[alvo];
                if (x && x.bloco !== null && !ativas.has(alvo) && (x.tipo === 'tabela' || x.tipo === 'cerca')) {
                    e.preventDefault();
                    const p = linhaParaPosicao(linhas, alvo, Math.min(col, linhas[alvo].length));
                    sel = { ini: p, fim: p }; marcarAtivas(); porSelecao(); mostrarCursor();
                }
            }
        });

        // Copiar e recortar saem como Markdown; colar e soltar entram sempre como texto puro
        const copiarEm = e => {
            if (!lerSelecao() || sel.ini === sel.fim) return false;   // sem seleção, não mexe na área de transferência
            e.clipboardData.setData('text/plain', texto.slice(sel.ini, sel.fim)); e.preventDefault(); return true;
        };
        el.addEventListener('copy', copiarEm);
        el.addEventListener('cut', e => { if (copiarEm(e)) aplicar(substituir(estado(), '')); });
        el.addEventListener('paste', e => {
            e.preventDefault(); lerSelecao();
            const t = e.clipboardData.getData('text/plain');
            if (t) aplicar(substituir(estado(), t));
        });
        el.addEventListener('dragstart', e => e.preventDefault());
        el.addEventListener('drop', e => {
            e.preventDefault();
            const t = e.dataTransfer.getData('text/plain');
            const r = doc.caretRangeFromPoint?.(e.clientX, e.clientY);
            const p = r ? posDoDom(r.startContainer, r.startOffset) : null;
            if (!t || p === null) return;
            el.focus(); sel = { ini: p, fim: p }; aplicar(substituir(estado(), t));
        });

        el.addEventListener('mousedown', e => {
            linkClicado = null;
            const t = e.target;
            if (t.closest('input[type=checkbox]')) { e.preventDefault(); return; }   // marcar não entra em edição
            const a = t.closest('a');
            const d = t.closest('.ln, .previa');
            if (a && el.contains(a) && d && (!d.classList.contains('ativa') || e.ctrlKey || e.metaKey)) { e.preventDefault(); linkClicado = a; return; }
            const previa = t.closest('.previa');
            if (previa) {
                e.preventDefault();
                const i = +(t.closest('tr')?.dataset.linha ?? previa.dataset.bloco);
                const p = linhaParaPosicao(linhas, i, linhas[i].length);
                sel = { ini: p, fim: p }; el.focus(); marcarAtivas(); porSelecao();
                return;
            }
            apertado = true;   // as marcas só aparecem ao soltar o botão, para a seleção com o mouse não escorregar
        });
        el.addEventListener('click', e => {
            const cb = e.target.closest('input[type=checkbox]');
            if (cb) {
                const t = alternarTarefa(texto, +cb.dataset.linha);
                aplicar({ texto: t, ini: Math.min(sel.ini, t.length), fim: Math.min(sel.fim, t.length) });
                return;
            }
            const a = e.target.closest('a');
            if (a) { e.preventDefault(); if (a === linkClicado && linkSeguro(a.href)) win.open(a.href, '_blank', 'noopener'); }
        });
        doc.addEventListener('mouseup', () => {
            if (!apertado) return;
            apertado = false;
            setTimeout(() => { if (focado() && lerSelecao()) marcarAtivas(); }, 0);
        });
        doc.addEventListener('selectionchange', () => { if (!compondo && !apertado && focado() && lerSelecao()) marcarAtivas(); });
        el.addEventListener('focus', () => {
            if (!apertado) { porSelecao(); marcarAtivas(); }
            aoFocar();
        });
        el.addEventListener('blur', () => { apertado = false; if (compondo) { compondo = false; sincronizarDoDom(); } marcarAtivas(); aoSair(); });

        // ----- Interface -----
        const instancia = {
            elemento: el,
            // Sem digitação, texto() devolve exatamente o que foi definido. `id` troca de nota (zera o histórico).
            definir(novo, id) {
                novo = String(novo ?? '');
                if (id === chave && (novo === original || novo === texto) && els.length) return;
                compondo = false;
                chave = id; original = novo; texto = limpar(novo);
                historico.limpar(); sel = { ini: texto.length, fim: texto.length }; ativas = new Set();
                desenhar();
                if (focado()) { marcarAtivas(); porSelecao(); }
            },
            texto: () => original,
            focar(noFim = true) {
                if (noFim) sel = { ini: texto.length, fim: texto.length };
                el.focus({ preventScroll: true });
                porSelecao(); marcarAtivas(); mostrarCursor();
            },
            inserir(txt) { aplicar(substituir(estado(), txt)); },
            topico() { instancia.focar(true); aplicar(topico(estado())); },
            selecao: () => ({ ...sel }),
            desfazer, refazer,
        };
        instancia.definir(opcoes.texto ?? '');
        return instancia;
    }

    api.criar = criar;
    if (raiz && raiz.document) raiz.EditorNota = api;
})(typeof window !== 'undefined' ? window : null);
