"""Gravação automática por controle: outro programa local manda iniciar e parar, sem nenhum clique na tela.

Fluxo: `iniciar` abre uma sessão ao vivo de PCM direto (`aovivo.Sessao`) e a captura do servidor (`captura.Captura`); cada bloco
de ~1 s vai para `Sessao.anexar_pcm`. A gravação para por `parar` ou sozinha: depois de `fim_previsto`, com 10 min seguidos de
silêncio no canal do computador, ou no máximo em `fim_previsto + 30 min`. Ao parar, a cauda e os locutores seguem em
segundo plano (job). Se uma página da tela "assumiu" a gravação (`assumir`), é ela quem faz nomes, resumo e título e manda o
resultado final por `saida`; sem página (ou se ela some por 4 min depois da parada) o servidor faz tudo sozinho (reserva).
Em qualquer caso a pasta `saida/...` sai uma vez só, com o `concluido.flag` por último; depois dela roda `AVEIA_APOS_SAIDA`.

Pausa: `pausar`/`continuar` (manual, pela tela ou pelo script) fecham e reabrem a captura sem encerrar a sessão: o WAV só recebe
áudio fora da pausa, então duração e transcrição excluem o tempo pausado, e o silêncio não conta em pausa. Se o Windows entra em
espera (tampa fechada), a captura detecta o salto do relógio, vira pausa "espera" e, na volta, continua sozinha se ainda estiver
no horário (até `fim_previsto + 30 min`); fora do horário a gravação para com motivo "espera". Falha ao reabrir ou exceção
inesperada na captura ou no vigia para a gravação (motivos "erro-retomada" e "erro"), nunca em silêncio.

Recuperação: ao lado de cada `AAAAMMDD-HHMMSS-controle.wav` fica `AAAAMMDD-HHMMSS-controle.meta.json` (evento, título,
participantes, horários). O sufixo é `.meta.json` porque o `.json` do mesmo nome é das falas (`_executar_aovivo` o grava).
Ao terminar a saída o meta ganha `concluido: true` (o arquivo fica, só marcado). Na subida do app, `recuperar_pendentes`
processa como um Parar normal (motivo "recuperada") o WAV que tem meta sem `concluido`, sem `descartado` e sem `recuperando`
(duração menor que 30 s vira `descartado: "curto"`); um WAV sem meta (gravação antiga) é ignorado. O cabeçalho do WAV é
atualizado durante a gravação (`aovivo.Sessao.anexar_pcm`: o `writeframes` do módulo wave reescreve o cabeçalho a cada chamada e
o patch com flush a cada ~10 s reforça) e conferido pelo tamanho do arquivo na recuperação.

IA: tudo respeita o interruptor existente (`ia.configurada()`): desligada = nenhuma chamada e `meta.ia = false`.
Nada aqui envia e-mail ou mensagem; o texto da reunião só é gravado em `saida/` (fora do Git).
"""
from __future__ import annotations

import json
import os
import secrets
import struct
import subprocess
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import numpy as np

from . import aovivo, canais, captura, ia, saida
from . import pipeline

SILENCIO_PARADA_S = 600.0            # 10 min seguidos sem som no computador, depois do fim previsto
LIMITE_APOS_FIM = timedelta(minutes=30)
VIGIA_S = 5.0
PAGINA_ABERTA_S = 90.0              # alguma página consultou o painel há menos que isto (aba em segundo plano consulta ~1 vez por minuto)
DONO_SUMIDO_S = 90.0                # a página dona não consulta há isto: outra página pode assumir
PAGINA_SUMIU_S = 240.0              # depois da parada, sem consulta há isto: o servidor processa sozinho
RECUPERAR_MIN_S = 30.0              # gravação interrompida mais curta que isto é descartada em vez de recuperada
MOTIVOS_PAUSA = ("tela", "manual", "espera")
DIAG_MAX_S = 600                     # o diagnóstico de fala olha no máximo os primeiros 10 min (o VAD custa CPU)
SEM_FALA_GUARDADOS = 5               # quantos áudios sem fala reconhecida ficam em gravacoes/


def pasta_controle() -> Path:
    base = os.environ.get("AVEIA_CONTROLE_DIR") or os.path.join(os.environ.get("LOCALAPPDATA") or str(Path.home()), "Aveia")
    return Path(base)


def gravar_arquivo_controle(porta: int, token: str) -> Path:
    """`controle.json` = porta, token e pid desta instância (para os scripts locais acharem o servidor)."""
    pasta = pasta_controle()
    pasta.mkdir(parents=True, exist_ok=True)
    destino = pasta / "controle.json"
    tmp = destino.with_name("controle.json.tmp")
    tmp.write_text(json.dumps({"porta": porta, "token": token, "pid": os.getpid()}), encoding="utf-8")
    os.replace(tmp, destino)
    return destino


def apagar_arquivo_controle() -> None:
    """Remove o `controle.json` só se for desta instância."""
    destino = pasta_controle() / "controle.json"
    try:
        if json.loads(destino.read_text(encoding="utf-8")).get("pid") == os.getpid():
            destino.unlink()
    except Exception:  # noqa: BLE001
        pass


def diagnostico(sessao) -> dict | None:
    """Números do áudio da sessão, sem áudio nem texto: nível e segundos de fala por canal e na mistura que foi transcrita.
    None quando não há dois canais na memória (recuperação, dublê de teste)."""
    par = getattr(getattr(sessao, "pcm", None), "canais", None)
    if par is None:
        return None
    esq, dir = par()
    n = min(len(esq), len(dir), DIAG_MAX_S * captura.TAXA)
    esq, dir = esq[:n], dir[:n]
    d = {"analisado_s": round(n / captura.TAXA, 1), "mic_pico_db": captura.pico_db(captura.pico(esq)),
         "mic_rms_db": captura.pico_db(captura.rms(esq)), "sistema_rms_db": captura.pico_db(captura.rms(dir)),
         "com_som": captura.tem_sinal(esq) or captura.tem_sinal(dir)}
    try:
        janelas = [(i, i + 30 * captura.TAXA) for i in range(0, n, 30 * captura.TAXA)]
        d["vad_mic_s"] = round(sum(canais.segundos_de_fala(esq[a:b]) for a, b in janelas), 1)
        d["vad_sistema_s"] = round(sum(canais.segundos_de_fala(dir[a:b]) for a, b in janelas), 1)
        d["vad_transcrito_s"] = round(sum(canais.segundos_de_fala(canais.misturar_para_voz(esq[a:b], dir[a:b]))
                                          for a, b in janelas), 1)
    except Exception as e:  # noqa: BLE001
        d["vad_erro"] = type(e).__name__
    return d


def novo_token() -> str:
    return secrets.token_hex(24)


def caminho_meta(wav: Path) -> Path:
    """`AAAA-controle.wav` -> `AAAA-controle.meta.json` (o `.json` simples do mesmo nome é das falas)."""
    return Path(wav).with_suffix(".meta.json")


def _ler_meta(p: Path) -> dict | None:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _gravar_meta(p: Path, dados: dict) -> None:
    tmp = Path(p).with_name(Path(p).name + ".tmp")
    tmp.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, p)


def reparar_cabecalho_wav(wav: Path) -> float | None:
    """Acerta os tamanhos RIFF e data do cabeçalho (44 bytes, estéreo 16 bits, 16 kHz, como o `aovivo.Sessao` grava) pelo
    tamanho real do arquivo, para ler tudo o que chegou ao disco mesmo que o cabeçalho tenha ficado até ~10 s atrasado.
    Devolve a duração em segundos, ou None se não for um WAV nesse formato."""
    try:
        tam = Path(wav).stat().st_size
        if tam < 44:
            return None
        with open(wav, "r+b") as f:
            cab = f.read(44)
            if (cab[0:4], cab[8:12], cab[12:16], cab[36:40]) != (b"RIFF", b"WAVE", b"fmt ", b"data"):
                return None
            canais, = struct.unpack("<H", cab[22:24])
            taxa, = struct.unpack("<I", cab[24:28])
            bits, = struct.unpack("<H", cab[34:36])
            if (canais, taxa, bits) != (2, captura.TAXA, 16):
                return None
            dados = (tam - 44) // 4 * 4
            f.seek(4)
            f.write(struct.pack("<I", 36 + dados))
            f.seek(40)
            f.write(struct.pack("<I", dados))
        return dados / 4 / captura.TAXA
    except OSError:
        return None


class _SessaoArquivo:
    """No lugar de `aovivo.Sessao` na recuperação: só há o WAV em disco. `concluir` recusa de propósito: o `_executar`
    (app._executar_aovivo) cai então na transcrição clássica do arquivo inteiro, com os dois canais."""

    def __init__(self, arquivo: Path, duracao: float) -> None:
        self.id = "rec-" + secrets.token_hex(6)
        self.arquivo = Path(arquivo)
        self.idioma = "pt"
        self.locutores = None
        self.canais = pipeline.CANAIS_MIC_SISTEMA
        self.glossario = ""
        self.pcm = type("PcmArquivo", (), {"n": int(duracao * captura.TAXA)})()

    def marcar_fim(self, duracao: float = 0.0) -> None:
        pass

    def concluir(self, *a, **k):
        raise aovivo.AoVivoIndisponivel("gravação recuperada: transcrição clássica do arquivo")

    def metricas(self) -> dict:
        return {"duracao_s": self.pcm.n / captura.TAXA}

    def liberar(self) -> None:
        pass


def _participantes(v) -> list[dict]:
    saida_ = []
    for p in v if isinstance(v, list) else []:
        if isinstance(p, dict) and str(p.get("nome") or "").strip():
            saida_.append({"nome": str(p["nome"]).strip(), "email": str(p.get("email") or "").strip()})
    return saida_


class Controle:
    def __init__(self, gerenciador: aovivo.Gerenciador, executar: Callable[[str, aovivo.Sessao], None],
                 jobs: dict, submeter: Callable[..., object], gravacoes: Path, raiz_saida: Path,
                 fabrica_captura: Callable[[Callable], captura.Captura] | None = None,
                 agora: Callable[[], datetime] = datetime.now, relogio: Callable[[], float] = time.monotonic) -> None:
        self._ger = gerenciador
        self._executar = executar        # app._executar_aovivo(job_id, sessao): termina o ao vivo e põe as falas em jobs[job_id]
        self._jobs = jobs
        self._submeter = submeter        # fila do Whisper
        self._gravacoes = Path(gravacoes)
        self._raiz_saida = Path(raiz_saida)
        self._injetada = fabrica_captura is not None   # teste: dispensa a checagem da máquina
        self._fabrica = fabrica_captura or (lambda cb: captura.Captura(cb))
        self._agora = agora
        self._relogio = relogio
        self._trava = threading.RLock()
        self._atual: dict | None = None      # gravação em curso
        self._pos: dict | None = None        # última gravação em processamento (ou já processada)
        self._pos_ativos = 0
        self.ultimo_erro = ""
        self._vigia: threading.Thread | None = None
        self._encerrar_vigia = threading.Event()
        self._painel_visto: float | None = None   # última consulta ao painel (qualquer página)
        self._eventos_gravados: set[str] = set()  # evento_id com saída já gravada (nunca duas)
        self._trava_meta = threading.Lock()       # leitura e escrita do .meta.json ao lado do WAV

    # ---- estado ---------------------------------------------------------------------------------------
    def estado(self) -> dict:
        with self._trava:
            if self._atual is not None:
                g, est = self._atual, "gravando"
            elif self._pos_ativos and self._pos is not None:
                g, est = self._pos, "processando"
            else:
                g, est = (self._pos if self._pos else None), "ocioso"
            r = {"estado": est, "evento_id": None, "titulo": None, "inicio": None, "fim_previsto": None, "pasta_saida": None,
                 "sessao": None, "job": None, "assumida": False, "pagina_aberta": self.pagina_aberta(),
                 "pausado": est == "gravando" and bool(g["pausado"]), "motivo_pausa": None}
            if r["pausado"]:
                r["motivo_pausa"] = g["motivo_pausa"]
            if g is not None and est != "ocioso":
                r.update(evento_id=g["evento_id"], titulo=g["titulo"], inicio=g["inicio"].isoformat(timespec="seconds"),
                         fim_previsto=g["fim_previsto"].isoformat(timespec="seconds"), pasta_saida=str(g["pasta"]),
                         sessao=g["sessao"].id if est == "gravando" else None, job=g.get("job"), assumida=bool(g.get("assumida_por")))
            if est == "gravando":
                r.update(self._canais(g))
            if self.ultimo_erro:
                r["ultimo_erro"] = self.ultimo_erro
            return r

    @staticmethod
    def _canais(g: dict) -> dict:
        """Estado real dos canais da captura em curso: {"canais": {"mic": ok|mudo|falhou|pausa, "sistema": ...}, "avisos": [...]}.
        Captura sem esse método (dublê de teste) fica sem a chave: a tela mostra o rótulo padrão."""
        c = g.get("captura")
        fn = getattr(c, "estado_canais", None)
        if fn is None:
            return {}
        try:
            r = fn()
            return {"canais": r.get("canais"), "avisos": r.get("avisos") or [], "mic_nome": str(r.get("mic_nome") or ""),
                    "mic_caiu_no_padrao": bool(r.get("mic_caiu_no_padrao"))}
        except Exception as e:  # noqa: BLE001
            print(f"[controle] não leu o estado dos canais: {type(e).__name__}: {e}", flush=True)
            return {}

    def pagina_aberta(self) -> bool:
        return self._painel_visto is not None and self._relogio() - self._painel_visto < PAGINA_ABERTA_S

    def painel(self, pagina: str = "") -> dict:
        """Só o que a tela mostra (sem participantes, e-mails, pasta nem token). Só a consulta de uma página que se
        identifica (`pagina`) vale como sinal de página aberta: aba antiga, de antes desta versão, ou consulta de script
        não conta (senão o disparador deixaria de abrir a página e ninguém assumiria a nota). Se `pagina` é a dona da
        gravação, renova o "visto" dela."""
        minha = False
        with self._trava:
            agora = self._relogio()
            if pagina:
                self._painel_visto = agora
                for g in (self._atual, self._pos):
                    if g is not None and g.get("assumida_por") == pagina:
                        g["pagina_vista"] = agora
                        minha = True
        e = self.estado()
        seg = 0
        if e["estado"] != "ocioso" and e["inicio"]:
            with self._trava:
                g = self._atual if e["estado"] == "gravando" else self._pos
                seg = self._segundos(g) if g is not None else 0
        return {"estado": e["estado"], "titulo": e["titulo"], "inicio": e["inicio"], "fim_previsto": e["fim_previsto"], "segundos": seg,
                "evento_id": e["evento_id"], "sessao": e["sessao"], "job": e["job"], "assumida": e["assumida"],
                "minha": minha and e["estado"] != "ocioso", "pausado": e["pausado"], "motivo_pausa": e["motivo_pausa"],
                "canais": e.get("canais"), "avisos": e.get("avisos") or [], "mic_nome": e.get("mic_nome") or "",
                "mic_caiu_no_padrao": bool(e.get("mic_caiu_no_padrao"))}

    def _segundos(self, g: dict) -> int:
        """Tempo gravado até agora: desde o início, menos o tempo pausado (o contador da tela não avança em pausa)."""
        agora = self._agora()
        pausa = float(g.get("pausa_total_s") or 0.0)
        if g.get("pausado") and g.get("pausa_desde") is not None:
            pausa += (agora - g["pausa_desde"]).total_seconds()
        return max(0, int((agora - g["inicio"]).total_seconds() - pausa))

    def _tela_gravando(self) -> bool:
        """Há gravação manual do navegador (sessão ao vivo que não é a captura do servidor)?"""
        return any(not s.pcm_direto and not (s.finalizando or s.degradada or s.liberada) for s in list(self._ger.sessoes.values()))

    # ---- iniciar --------------------------------------------------------------------------------------
    def iniciar(self, dados: dict) -> tuple[int, dict]:
        with self._trava:
            if self._atual is not None:
                return 409, {"ok": False, "motivo": "ja-gravando", "evento_id": self._atual["evento_id"]}
            if self._tela_gravando():
                return 409, {"ok": False, "motivo": "tela-gravando"}
            ok, motivo = (True, "") if self._injetada else captura.disponivel()
            if not ok:
                return 503, {"ok": False, "motivo": "captura-indisponivel", "detalhe": motivo}
            agora = self._agora()
            try:
                fim = datetime.fromisoformat(str(dados["fim_previsto"])) if dados.get("fim_previsto") else agora + timedelta(hours=1)
            except ValueError:
                return 400, {"ok": False, "motivo": "fim-previsto-invalido"}
            if fim.tzinfo is not None:
                fim = fim.astimezone().replace(tzinfo=None)
            titulo = " ".join(str(dados.get("titulo") or "").split()) or "Reunião"
            pasta = saida.pasta_para(self._raiz_saida, agora, titulo)
            self._gravacoes.mkdir(parents=True, exist_ok=True)
            arquivo = self._gravacoes / f"{agora:%Y%m%d-%H%M%S}-controle.wav"
            sessao = self._ger.criar_direta(arquivo, "pt")
            if sessao is None:
                return 409, {"ok": False, "motivo": "sessoes-demais"}
            g = {"evento_id": str(dados.get("evento_id") or "") or f"sessao-{sessao.id[:12]}",   # sem id de evento: a própria sessão identifica
                 "titulo": titulo, "participantes": _participantes(dados.get("participantes")),
                 "usuario": str(dados.get("usuario") or os.environ.get("AVEIA_NOME_USUARIO") or "").strip(),
                 "inicio": agora, "fim_previsto": fim, "pasta": pasta, "sessao": sessao, "captura": None,
                 "silencio_s": 0.0, "parando": False, "assumida_por": None, "pagina_vista": 0.0, "t_parada": 0.0,
                 "saida_feita": False, "trava_saida": threading.Lock(), "falas": None,
                 "pausado": False, "motivo_pausa": "", "pausa_desde": None, "pausa_total_s": 0.0, "ultimo_bloco": None}
            meta_arq = caminho_meta(arquivo)
            try:   # o que a recuperação precisa para gerar a nota se o processo morrer no meio da gravação
                with self._trava_meta:
                    _gravar_meta(meta_arq, {"evento_id": g["evento_id"], "titulo": titulo, "participantes": g["participantes"],
                                            "fim_previsto": fim.isoformat(timespec="seconds"),
                                            "inicio": agora.isoformat(timespec="seconds"), "usuario": g["usuario"]})
            except OSError as e:
                print(f"[controle] não gravou o meta da recuperação: {e}", flush=True)
            try:
                g["captura"] = self._fabrica(lambda pcm, rms_d, rms_e, _g=g: self._ao_bloco(_g, pcm, rms_d))
                g["captura"].ao_espera = lambda salto, _g=g: self._ao_espera(_g, salto)
                g["captura"].ao_erro = lambda motivo, e, _g=g: self._ao_erro_captura(_g, motivo, e)
                g["captura"].iniciar()
            except captura.MicrofoneIndisponivel as e:   # sem microfone não há gravação válida: nenhuma sessão fica
                self._ger.remover(sessao.id)
                sessao.apagar()
                meta_arq.unlink(missing_ok=True)
                self.ultimo_erro = f"microfone: {e}"
                print(f"[controle] gravação recusada: {self.ultimo_erro}", flush=True)
                return 503, {"ok": False, "motivo": "microfone", "detalhe": str(e)}
            except Exception as e:  # noqa: BLE001
                self._ger.remover(sessao.id)
                sessao.apagar()
                meta_arq.unlink(missing_ok=True)
                return 500, {"ok": False, "motivo": "captura-falhou", "detalhe": f"{type(e).__name__}: {e}"}
            self._atual = g
            self._iniciar_vigia()
            return 200, {"ok": True, "sessao": sessao.id, "pasta_saida": str(pasta)}

    def _ao_bloco(self, g: dict, pcm: np.ndarray, rms_d: float) -> None:
        if g.get("fechada") or g["pausado"]:   # em pausa nada entra no WAV nem conta como silêncio
            return
        g["sessao"].anexar_pcm(pcm)
        g["ultimo_bloco"] = self._agora()
        dur = len(pcm) / 2 / aovivo.TAXA
        g["silencio_s"] = g["silencio_s"] + dur if rms_d < captura.LIMIAR_RMS_SILENCIO else 0.0

    # ---- pausa ----------------------------------------------------------------------------------------
    def pausar(self, origem: str = "manual") -> tuple[int, dict]:
        """Fecha a captura sem encerrar a sessão (o WAV para de crescer). `origem`: "manual" (script) ou "tela". Idempotente."""
        motivo = origem if origem in MOTIVOS_PAUSA else "manual"
        with self._trava:
            g = self._atual
            if g is None:
                return 404, {"ok": False, "motivo": "sem-gravacao"}
            if g["pausado"]:
                return 200, {"ok": True, "estado": "pausado", "motivo_pausa": g["motivo_pausa"]}
            try:
                g["captura"].pausar()   # entrega o resto do bloco ainda com a gravação aberta
            except Exception as e:  # noqa: BLE001
                print(f"[controle] erro ao pausar a captura: {type(e).__name__}: {e}", flush=True)
                return 500, {"ok": False, "motivo": "pausa-falhou", "detalhe": f"{type(e).__name__}: {e}"}
            g["pausado"], g["motivo_pausa"], g["pausa_desde"] = True, motivo, self._agora()
            return 200, {"ok": True, "estado": "pausado", "motivo_pausa": motivo}

    def continuar(self, origem: str = "manual") -> tuple[int, dict]:
        """Reabre a captura e segue anexando no mesmo WAV. Idempotente. Se não reabrir, a gravação para ("erro-retomada")."""
        with self._trava:
            g = self._atual
            if g is None:
                return 404, {"ok": False, "motivo": "sem-gravacao"}
            if not g["pausado"]:
                return 200, {"ok": True, "estado": "gravando", "motivo_pausa": None}
            try:
                g["captura"].retomar(renovar=g["motivo_pausa"] == "espera")
            except Exception as e:  # noqa: BLE001
                print(f"[controle] não reabriu a captura ao continuar: {type(e).__name__}: {e}", flush=True)
                self.ultimo_erro = f"{type(e).__name__}: {e}"
                r = self.parar("erro-retomada")
                return 500, {"ok": False, "motivo": "retomada-falhou", "job": r.get("job")}
            self._fim_pausa(g, self._agora())
            return 200, {"ok": True, "estado": "gravando", "motivo_pausa": None}

    def _fim_pausa(self, g: dict, agora: datetime) -> None:
        if g["pausa_desde"] is not None:
            g["pausa_total_s"] += max(0.0, (agora - g["pausa_desde"]).total_seconds())
        g["pausado"], g["motivo_pausa"], g["pausa_desde"] = False, "", None

    def _ao_espera(self, g: dict, salto_s: float) -> bool:
        """A captura notou que o PC dormiu (já fechou os dispositivos). True = continuar sozinha; False = o horário passou e a
        gravação vai parar. Chamado de dentro do laço da captura: não pega `_trava` (o `pausar` a segura e espera o laço)."""
        if g["parando"]:
            return False
        agora = self._agora()
        g["pausado"], g["motivo_pausa"] = True, "espera"
        g["pausa_desde"] = g.get("ultimo_bloco") or agora   # a pausa conta desde o último áudio que chegou
        if agora < g["fim_previsto"] + LIMITE_APOS_FIM:
            print(f"[controle] voltou da espera ({int(salto_s)} s): continuando a gravação.", flush=True)
            self._fim_pausa(g, agora)
            return True
        print("[controle] voltou da espera depois do horário: parando a gravação.", flush=True)
        self._parar_em_fio(g, "espera")
        return False

    def _ao_erro_captura(self, g: dict, motivo: str, e: BaseException) -> None:
        self.ultimo_erro = f"{type(e).__name__}: {e}"
        print(f"[controle] falha na captura ({motivo}): {self.ultimo_erro}", flush=True)
        self._parar_em_fio(g, motivo)

    def _parar_em_fio(self, g: dict, motivo: str) -> None:
        """Para a gravação `g` fora da thread da captura (o `parar` espera essa thread terminar)."""
        threading.Thread(target=self._parar_g, args=(g, motivo), name="aveia-controle-parar", daemon=True).start()

    def _parar_g(self, g: dict, motivo: str) -> None:
        try:
            with self._trava:
                if self._atual is not g:
                    return
                self.parar(motivo)
        except Exception as e:  # noqa: BLE001
            print(f"[controle] não conseguiu parar ({motivo}): {type(e).__name__}: {e}", flush=True)

    # ---- página assume a gravação -----------------------------------------------------------------------
    def assumir(self, sessao: str, pagina: str = "") -> tuple[int, dict]:
        """Uma página da tela passa a conduzir a gravação (nota, ao vivo, parar, pós-processamento). Só uma por vez: a mesma
        página (mesmo id) pode assumir de novo ao recarregar; outra recebe 409, salvo se a dona sumiu (sem consultar o painel)."""
        pagina = str(pagina or "").strip()[:64]
        with self._trava:
            g = self._atual
            if g is None or g["sessao"].id != str(sessao or ""):
                return 404, {"ok": False, "motivo": "sem-gravacao"}
            dono = g.get("assumida_por")
            if dono and not (pagina and pagina == dono) and self._relogio() - g["pagina_vista"] < DONO_SUMIDO_S:
                return 409, {"ok": False, "motivo": "ja-assumida"}
            g["assumida_por"] = pagina or "anonima"
            g["pagina_vista"] = self._relogio()
            seg = self._segundos(g)
            return 200, {"ok": True, "evento_id": g["evento_id"], "titulo": g["titulo"], "segundos": seg,
                         "participantes": [p["nome"] for p in g["participantes"]], "usuario": g["usuario"]}

    # ---- parada ---------------------------------------------------------------------------------------
    def tick(self) -> str | None:
        """Regra de parada automática. Devolve o motivo se parou."""
        with self._trava:
            g = self._atual
            if g is None:
                return None
            agora = self._agora()
            if agora >= g["fim_previsto"]:
                if agora >= g["fim_previsto"] + LIMITE_APOS_FIM:
                    motivo = "limite"
                elif g["silencio_s"] >= SILENCIO_PARADA_S and not g["pausado"]:   # em pausa só o limite de horário para
                    motivo = "silencio"
                else:
                    return None
                self.parar(motivo)
                return motivo
        return None

    def parar(self, motivo: str = "manual") -> dict:
        with self._trava:
            g = self._atual
            if g is None:
                return {"ok": True, "estado": self.estado()["estado"], "ja_parado": True,
                        "job": (self._pos or {}).get("job")}
            self._atual = None
            g["parando"] = True
            g["motivo_parada"] = motivo
            g["t_parada"] = self._relogio()
            self._pos, self._pos_ativos = g, self._pos_ativos + 1
        try:
            g["captura"].parar()
        except Exception as e:  # noqa: BLE001
            print(f"[controle] erro ao parar a captura: {e}", flush=True)
        g["fechada"] = True   # só agora: o `parar` da captura ainda entrega o último trecho (até ~1,5 s de fala)
        usado = getattr(g["captura"], "microfone_usado", None)
        g["microfone"] = usado() if usado else None
        perdas = getattr(g["captura"], "perdas", None)
        g["perdas"] = perdas() if perdas else None
        try:   # o que a captura registrou (reaberturas, canal que caiu): fica no meta da saída para o `verificar`
            g["avisos_audio"] = list(getattr(g["captura"], "eventos", None) or [])
        except Exception:  # noqa: BLE001
            g["avisos_audio"] = []
        g["fim"] = self._agora()
        if g["pausado"]:
            self._fim_pausa(g, g["fim"])
        self._processar(g, g["sessao"].pcm.n / aovivo.TAXA)
        return {"ok": True, "job": g["job"]}

    def _processar(self, g: dict, duracao: float) -> None:
        """Depois da parada (ou da recuperação): fecha o ao vivo, põe o job na fila do Whisper e espera o resultado."""
        sessao = g["sessao"]
        sessao.marcar_fim(duracao)
        job_id = f"controle-{sessao.id[:12]}"
        self._jobs[job_id] = {"status": "processando", "progresso": 0.0, "mensagem": "Na fila...", "arquivo": str(sessao.arquivo),
                              "parciais": [], "duracao_s": round(duracao, 2)}
        g["job"] = job_id
        g["duracao_s"] = duracao

        def tarefa(job_id: str, sessao, _g=g) -> None:   # na fila do Whisper, com o áudio ainda na memória
            try:
                _g["diag"] = diagnostico(sessao)
            except Exception as e:  # noqa: BLE001
                print(f"[controle] diagnóstico do áudio falhou: {type(e).__name__}: {e}", flush=True)
            if (_g.get("diag") or {}).get("com_som"):
                self._jobs[job_id]["com_som"] = True
            self._executar(job_id, sessao)

        self._submeter(tarefa, job_id, sessao)
        threading.Thread(target=self._pos_processar, args=(g,), name="aveia-controle-pos", daemon=True).start()

    def _iniciar_vigia(self) -> None:
        if self._vigia and self._vigia.is_alive():
            return
        self._encerrar_vigia.clear()

        def laco() -> None:
            try:
                while not self._encerrar_vigia.wait(VIGIA_S):
                    try:
                        self.tick()
                    except Exception as e:  # noqa: BLE001
                        print(f"[controle] vigia falhou: {type(e).__name__}: {e}", flush=True)
                        self.ultimo_erro = f"{type(e).__name__}: {e}"
                        if self._atual is not None:
                            self._parar_g(self._atual, "erro")
            except BaseException as e:  # noqa: BLE001  (nada mata a thread calado)
                print(f"[controle] o vigia caiu: {type(e).__name__}: {e}", flush=True)
                self.ultimo_erro = f"{type(e).__name__}: {e}"
                if self._atual is not None:
                    self._parar_g(self._atual, "erro")

        self._vigia = threading.Thread(target=laco, name="aveia-controle-vigia", daemon=True)
        self._vigia.start()

    def encerrar(self) -> None:
        """Ao desligar o servidor: para a captura, sem processar (o WAV em disco fica)."""
        self._encerrar_vigia.set()
        with self._trava:
            g, self._atual = self._atual, None
        if g is not None:
            try:
                g["captura"].parar()
            except Exception:  # noqa: BLE001
                pass

    # ---- processamento final -------------------------------------------------------------------------
    def _pos_processar(self, g: dict) -> None:
        """Espera a transcrição. Sem página dona: reserva na hora. Com página dona: espera a `saida` dela; se ela sumir
        (sem consultar o painel por 4 min depois da parada), faz a reserva."""
        try:
            job = self._jobs[g["job"]]
            while job.get("status") == "processando":
                time.sleep(0.1)
            if job.get("status") != "pronto":
                raise RuntimeError(job.get("erro") or "a transcrição falhou")
            g["falas"] = [dict(f) for f in job.get("falas") or []]   # a tela apaga as falas do job ao confirmar: guarda a cópia
            g["sem_fala"] = bool(job.get("sem_fala"))
            print(f"[controle] gravação encerrada: {len(g['falas'])} falas, microfone {g.get('microfone')}, "
                  f"perdas {g.get('perdas')}, áudio {g.get('diag')}" + (" (SEM FALA: áudio guardado)" if g["sem_fala"] else ""),
                  flush=True)
            while g.get("assumida_por") and not g["saida_feita"]:
                if self._relogio() - max(g["pagina_vista"], g["t_parada"]) > PAGINA_SUMIU_S:
                    g["assumida_por"] = None
                    break
                time.sleep(0.1)
            if not g["saida_feita"]:
                self._reserva(g)
        except Exception as e:  # noqa: BLE001
            self.ultimo_erro = f"{type(e).__name__}: {e}"
            print(f"[controle] processamento falhou: {self.ultimo_erro}", flush=True)
            try:
                g["pasta"].mkdir(parents=True, exist_ok=True)
                (g["pasta"] / "meta.json").write_text(json.dumps({"evento_id": g["evento_id"], "titulo": g["titulo"], "erro": self.ultimo_erro},
                                                                   ensure_ascii=False), encoding="utf-8")
            except OSError:
                pass
        finally:
            with self._trava:
                self._pos_ativos = max(0, self._pos_ativos - 1)

    def _meta_base(self, g: dict) -> dict:
        return {"evento_id": g["evento_id"], "titulo": g["titulo"], "participantes": g["participantes"],
                "inicio": g["inicio"].isoformat(timespec="seconds"), "fim": g["fim"].isoformat(timespec="seconds"),
                "duracao_s": round(g["duracao_s"], 1), "motivo_parada": g.get("motivo_parada", "manual"),
                "avisos_audio": list(g.get("avisos_audio") or []),
                **({"microfone": g["microfone"]} if g.get("microfone") else {}),
                **({"perdas": g["perdas"]} if g.get("perdas") else {}),
                **({"diagnostico": g["diag"]} if g.get("diag") else {}),
                **({"sem_fala": True} if g.get("sem_fala") else {})}

    def _gravar_uma_vez(self, g: dict, escrever: Callable[[], None]) -> bool:
        """Grava a saída no máximo uma vez por gravação (e uma por evento). False se alguém já gravou."""
        with g["trava_saida"]:
            if g["saida_feita"] or (g["evento_id"] and g["evento_id"] in self._eventos_gravados):
                return False
            escrever()
            g["saida_feita"] = True
            if g["evento_id"]:
                self._eventos_gravados.add(g["evento_id"])
        self._apos_saida(g["pasta"])
        return True

    def _marcar_concluido(self, g: dict) -> None:
        """A saída saiu: o meta ao lado do WAV ganha `concluido` (a recuperação não toca mais nesta gravação)."""
        try:
            p = caminho_meta(g["sessao"].arquivo)
            with self._trava_meta:
                meta = _ler_meta(p)
                if meta is not None:
                    meta["concluido"] = datetime.now().isoformat(timespec="seconds")
                    if g.get("sem_fala"):
                        meta["sem_fala"] = True
                    _gravar_meta(p, meta)
        except Exception as e:  # noqa: BLE001
            print(f"[controle] não marcou o meta como concluído: {type(e).__name__}: {e}", flush=True)

    # ---- recuperação de gravação interrompida -----------------------------------------------------------
    def recuperar_pendentes(self) -> int:
        """Chamada na subida do app (numa thread): processa como um Parar normal (motivo "recuperada") cada `*-controle.wav` que
        tem `.meta.json` sem `concluido`, `descartado` nem `recuperando`. Sem meta (gravação antiga) é ignorado. Devolve quantas."""
        feitas = 0
        if not self._gravacoes.is_dir():
            return 0
        for wav in sorted(self._gravacoes.glob("*-controle.wav")):
            try:
                if self._recuperar_um(wav):
                    feitas += 1
            except Exception as e:  # noqa: BLE001
                print(f"[controle] recuperação de {wav.name} falhou: {type(e).__name__}: {e}", flush=True)
        return feitas

    def _recuperar_um(self, wav: Path) -> bool:
        with self._trava:
            em_uso = [Path(x["sessao"].arquivo) for x in (self._atual, self._pos if self._pos_ativos else None) if x is not None]
        if wav in em_uso:
            return False
        p = caminho_meta(wav)
        with self._trava_meta:   # conferir e marcar `recuperando` juntos: duas chamadas nunca pegam o mesmo arquivo
            meta = _ler_meta(p)
            if meta is None or meta.get("concluido") or meta.get("descartado") or meta.get("recuperando"):
                return False
            duracao = reparar_cabecalho_wav(wav)
            if duracao is None or duracao < RECUPERAR_MIN_S:
                meta["descartado"] = "curto" if duracao is not None else "ilegivel"
                _gravar_meta(p, meta)
                print(f"[controle] gravação interrompida descartada ({meta['descartado']}): {wav.name}", flush=True)
                return False
            meta["recuperando"] = datetime.now().isoformat(timespec="seconds")
            _gravar_meta(p, meta)
        fim = datetime.fromtimestamp(wav.stat().st_mtime)
        try:
            inicio = datetime.fromisoformat(str(meta["inicio"]))
        except (KeyError, ValueError):
            inicio = fim - timedelta(seconds=duracao)
        try:
            fim_previsto = datetime.fromisoformat(str(meta["fim_previsto"]))
        except (KeyError, ValueError):
            fim_previsto = fim
        titulo = " ".join(str(meta.get("titulo") or "").split()) or "Reunião"
        sessao = _SessaoArquivo(wav, duracao)
        g = {"evento_id": str(meta.get("evento_id") or "") or f"recuperada-{wav.stem}", "titulo": titulo,
             "participantes": _participantes(meta.get("participantes")), "usuario": str(meta.get("usuario") or "").strip(),
             "inicio": inicio, "fim_previsto": fim_previsto, "pasta": saida.pasta_para(self._raiz_saida, inicio, titulo),
             "sessao": sessao, "captura": None, "silencio_s": 0.0, "parando": True, "assumida_por": None, "pagina_vista": 0.0,
             "t_parada": self._relogio(), "saida_feita": False, "trava_saida": threading.Lock(), "falas": None,
             "pausado": False, "motivo_pausa": "", "pausa_desde": None, "pausa_total_s": 0.0, "ultimo_bloco": None,
             "motivo_parada": "recuperada", "fim": fim}
        with self._trava:
            self._pos_ativos += 1
            if self._pos is None or self._pos_ativos == 1:
                self._pos = g
        print(f"[controle] recuperando a gravação interrompida: {wav.name} ({int(duracao)} s)", flush=True)
        self._processar(g, duracao)
        return True

    def _reserva(self, g: dict) -> None:
        """O servidor faz nomes, resumo e a saída sozinho (nenhuma página assumiu, ou a página sumiu)."""
        falas = g["falas"] or []
        nomes, origem, usou_ia, resumo_res, aviso = self.nomear_e_resumir(g, [dict(f) for f in falas])
        meta = {**self._meta_base(g), "ia": usou_ia, "origem_nomes": origem, "processado_por": "servidor"}
        if aviso:
            meta["aviso"] = aviso
        if self._gravar_uma_vez(g, lambda: saida.gravar(g["pasta"], meta, falas, nomes, saida.montar_resumo(resumo_res))):
            self._limpar_audio(g)

    def _podar_sem_fala(self) -> None:
        """Só os `SEM_FALA_GUARDADOS` áudios sem fala mais recentes ficam (o nome começa pela data)."""
        try:
            wavs = [w for w in sorted(self._gravacoes.glob("*-controle.wav"))
                    if (_ler_meta(caminho_meta(w)) or {}).get("sem_fala")]
            for w in wavs[:-SEM_FALA_GUARDADOS]:
                w.unlink(missing_ok=True)
        except OSError:
            pass

    # ---- saída enviada pela página ---------------------------------------------------------------------
    def saida(self, dados: dict) -> tuple[int, dict]:
        """Resultado final montado pela tela: {evento_id, pagina?, titulo, falas (rótulos originais), locutores {rótulo: nome|null},
        resumo (dict: resumo, topicos, decisoes, acoes), ia}. Ou {evento_id, desistir: true} para o servidor assumir a reserva."""
        evento = str(dados.get("evento_id") or "")
        with self._trava:
            g = self._pos
            if g is None or g["evento_id"] != evento or "fim" not in g:
                return 404, {"ok": False, "motivo": "sem-gravacao"}
            if g["saida_feita"] or (evento and evento in self._eventos_gravados):
                return 409, {"ok": False, "motivo": "saida-ja-gravada"}
            pagina = str(dados.get("pagina") or "").strip()[:64]
            if g.get("assumida_por") and pagina and pagina != g["assumida_por"]:
                return 403, {"ok": False, "motivo": "outra-pagina"}
        if dados.get("desistir"):
            g["assumida_por"] = None
            return 200, {"ok": True, "desistiu": True}
        falas = []
        for f in dados.get("falas") if isinstance(dados.get("falas"), list) else []:
            try:
                falas.append({"inicio": float(f["inicio"]), "fim": float(f["fim"]), "locutor": str(f["locutor"]), "texto": str(f["texto"])})
            except (KeyError, TypeError, ValueError):
                return 400, {"ok": False, "motivo": "falas-invalidas"}
        locs = dados.get("locutores") if isinstance(dados.get("locutores"), dict) else {}
        nomes: dict[str, str | None] = {}
        for f in falas:
            v = locs.get(f["locutor"])
            nomes[f["locutor"]] = str(v).strip() if isinstance(v, str) and v.strip() else None
        resumo_res = dados.get("resumo") if isinstance(dados.get("resumo"), dict) else None
        titulo = " ".join(str(dados.get("titulo") or "").split()) or g["titulo"]
        meta = {**self._meta_base(g), "titulo": titulo, "ia": bool(dados.get("ia")), "origem_nomes": "canal+pistas",
                "processado_por": "tela"}
        if not self._gravar_uma_vez(g, lambda: saida.gravar(g["pasta"], meta, falas, nomes, saida.montar_resumo(resumo_res))):
            return 409, {"ok": False, "motivo": "saida-ja-gravada"}
        self._limpar_audio(g)
        return 200, {"ok": True, "pasta_saida": str(g["pasta"])}

    def _apos_saida(self, pasta: Path) -> None:
        """`AVEIA_APOS_SAIDA`: comando de linha executado uma vez, desanexado e sem janela, com `AVEIA_SAIDA_PASTA`. Falha só vai ao log."""
        cmd = (os.environ.get("AVEIA_APOS_SAIDA") or "").strip()
        if not cmd:
            return
        try:
            flags = 0
            if os.name == "nt":
                flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen(cmd, shell=True, env={**os.environ, "AVEIA_SAIDA_PASTA": str(pasta)}, stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        except Exception as e:  # noqa: BLE001
            print(f"[controle] AVEIA_APOS_SAIDA falhou: {type(e).__name__}: {e}", flush=True)

    def nomear_e_resumir(self, g: dict, falas: list[dict]) -> tuple[dict, str, bool, dict | None, str]:
        """(nomes por rótulo, origem_nomes, ia usada, resumo ou None, aviso). Sem IA: só rótulos e resumo vazio."""
        rotulos: list[str] = []
        for f in falas:
            if f["locutor"] not in rotulos:
                rotulos.append(f["locutor"])
        nomes: dict[str, str | None] = {r: None for r in rotulos}
        usuario = g.get("usuario") or ""
        if usuario and "Locutor 1" in nomes:
            nomes["Locutor 1"] = usuario   # canal E = microfone = quem grava
        if not ia.configurada() or not falas:
            return nomes, "canal+pistas", False, None, ""
        from . import locutores as ident
        from . import resumo
        pistas = [f"Participantes convidados: {', '.join(p['nome'] for p in g['participantes'])}."] if g["participantes"] else []
        pistas.append("Locutor 1 é quem grava a reunião (microfone deste computador); os demais locutores vêm do áudio da chamada.")
        aviso = ""
        try:
            fixos = {r: n for r, n in nomes.items() if n}
            r = ident.identificar(g["titulo"], pistas, falas, fixos, {})
            for rot, s in (r.get("sugestoes") or {}).items():
                if rot in nomes and not nomes[rot]:
                    nomes[rot] = s["nome"]
        except Exception as e:  # noqa: BLE001
            aviso = f"nomes por IA falharam ({type(e).__name__})"
        falas_nomeadas = [{**f, "locutor": nomes.get(f["locutor"]) or f["locutor"]} for f in falas]
        try:
            res = resumo.gerar_resumo(g["titulo"], pistas, falas_nomeadas, g["duracao_s"])
        except Exception as e:  # noqa: BLE001
            return nomes, "canal+pistas", False, None, (aviso + "; " if aviso else "") + f"resumo por IA falhou ({type(e).__name__})"
        return nomes, "canal+pistas", True, res, aviso

    def _limpar_audio(self, g: dict) -> None:
        """Sucesso: apaga o WAV e o .json parcial (o áudio de reunião não fica no disco), salvo AVEIA_CONTROLE_GUARDAR_AUDIO=1.
        O `.meta.json` fica e é marcado `concluido` (a recuperação não toca mais nesta gravação)."""
        try:
            guardar = os.environ.get("AVEIA_CONTROLE_GUARDAR_AUDIO")   # "1" guarda sempre; "0" nunca; sem definir, só sem fala
            if g.get("sem_fala") and guardar != "0":
                self._podar_sem_fala()
            elif guardar != "1":
                arq = Path(g["sessao"].arquivo)
                for p in (arq, arq.with_suffix(".json")):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
        finally:
            self._marcar_concluido(g)   # a saída já saiu: o meta ao lado do WAV passa a `concluido`
