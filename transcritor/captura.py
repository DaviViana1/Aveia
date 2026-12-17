"""Captura do áudio no servidor, sem nenhum clique: microfone padrão (canal E) e áudio que sai do computador (canal D,
loopback WASAPI da saída padrão), em 16 kHz, intercalados em estéreo (E, D, E, D...).

Por que no servidor: o navegador só captura o áudio do computador (`getDisplayMedia`) depois de um clique. Aqui o
Windows entrega o loopback direto, e uma reunião agendada grava sozinha.

Pontos de projeto:
- O loopback não entrega pacote enquanto nada toca. O relógio de parede decide quanto áudio cada canal precisa ter; o que
  faltar é preenchido com silêncio (`Intercalador`), e o que sobrar além da folga é descartado, para os canais nunca
  se desalinharem nem derivarem do relógio.
- Cada dispositivo tem sua taxa (44,1 ou 48 kHz) e seu número de canais: o `Reamostrador` leva tudo a 16 kHz mono.
- Pausa: `pausar` fecha os dispositivos e para de entregar blocos; `retomar` reabre e recomeça o relógio do intercalador
  (o tempo parado não vira silêncio). O Windows em espera (suspensão) é detectado no laço por um salto do relógio e vira
  uma pausa automática: o dono da captura (`ao_espera`) decide se continua sozinho ou encerra.
- Se o dispositivo padrão mudar (fone Bluetooth ligado ou desligado), a captura reabre os dispositivos. A lista de
  dispositivos do PortAudio só se renova ao reiniciá-lo, então a mudança é detectada por uma sonda em outro processo.

- Microfone obrigatório: sem microfone a gravação não vale (a transcrição sairia vazia). A cada início a captura abre o
  microfone padrão do Windows (WASAPI) e lê ~1 s para provar que há sinal; zero digital exato conta como falha e tenta o
  mesmo microfone por outro modo de acesso (MME, DirectSound). Se nenhum modo entregar sinal, `iniciar` levanta
  `MicrofoneIndisponivel` e o dono recusa a gravação. O áudio do computador pode faltar: grava com aviso.
- Microfone escolhido na tela: a página manda ao servidor o nome do último microfone escolhido (`transcritor/preferencias.py`).
  No início de cada gravação automática a captura procura esse aparelho pelo nome (WASAPI, MME, DirectSound; comparação
  sem maiúsculas, acentos, prefixos e ids do navegador) e usa a mesma prova de sinal. Sem achar, ou mudo em todos os modos,
  cai no microfone padrão do Windows e avisa ("microfone escolhido indisponível: usando o padrão"). As reaberturas
  repetem a mesma escolha (preferência primeiro, padrão depois).
- Vigia de silêncio: 30 s de zero digital exato em todos os canais abertos (ou só no microfone) reabre os dispositivos
  (reinicia o PortAudio e escolhe de novo os padrões do momento).

Diagnóstico: `python -m transcritor.captura --testar` abre os dois dispositivos por 2 s e imprime só taxas, canais e
se chegou amostra (nada é gravado).
"""
from __future__ import annotations

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Protocol

import numpy as np

from . import preferencias

TAXA = 16000                 # Hz: o mesmo do Whisper e do `Sessao`
BLOCO_S = 1.0                # entrega blocos de 1 s (no máximo ~2 s se a entrega atrasar)
ATRASO_S = 0.5               # folga do relógio: dado atrasado até isto não vira silêncio
EXCESSO_S = 1.0              # acima disto de áudio adiantado num canal, descarta até MANTER_S (limita a deriva)
MANTER_S = 0.3
PASSO_S = 0.25               # intervalo do laço de captura
SONDA_S = 8.0                # intervalo da sonda de mudança do dispositivo padrão
REABRIR_S = 5.0              # intervalo das tentativas de abrir um dispositivo que falhou
LIMIAR_RMS_SILENCIO = 5e-4   # RMS abaixo disto no canal do computador conta como silêncio
TESTE_SINAL_S = 1.0          # leitura de prova do microfone no início: zero digital exato nesse tempo = não serve
PASSO_TESTE_S = 0.1
SILENCIO_REABRIR_S = 30.0    # zero digital exato por tanto tempo reabre os dispositivos
MUDO_AVISO_S = 10.0          # microfone em zero exato por tanto tempo aparece como "mudo" na tela
MODOS_MIC = ("wasapi", "mme", "directsound")   # ordem de tentativa do microfone padrão
SALTO_ESPERA_S = 20.0        # uma volta do laço que demora mais que isto, ou o relógio de parede que salta mais que isto
                             # além do monotônico, significa que o Windows entrou em espera (tampa fechada, suspensão)


# ----------------------------------------------------------------------------------------------- reamostragem
class Reamostrador:
    """Reamostra mono, em pedaços, para `TAXA`, sem emendas audíveis: guarda o contexto do pedaço anterior e segura
    ~10 ms de áudio para que a borda final de cada pedaço só seja emitida com o seguinte já conhecido. Só processa
    múltiplos inteiros do divisor, então a razão de saída é exata (sem deriva por arredondamento)."""

    def __init__(self, taxa_origem: int, taxa_destino: int = TAXA) -> None:
        self.origem, self.destino = int(taxa_origem), int(taxa_destino)
        g = math.gcd(self.origem, self.destino)
        self.up, self.down = self.destino // g, self.origem // g
        self._ov = self.down * max(1, math.ceil(64 / self.down))   # contexto: ~64+ amostras de entrada
        self._resto = np.zeros(0, dtype=np.float32)
        self._hist = np.zeros(0, dtype=np.float32)
        self._ja = 0   # amostras do início de `_hist` que já foram emitidas (contexto)

    def processar(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if self.up == 1 and self.down == 1:
            return x
        buf = np.concatenate([self._resto, x])
        n = (len(buf) // self.down) * self.down
        self._resto = buf[n:]
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        ent = np.concatenate([self._hist, buf[:n]])
        ini, fim = self._ja, len(ent) - self._ov
        if fim <= ini:
            self._hist = ent
            return np.zeros(0, dtype=np.float32)
        from scipy.signal import resample_poly
        y = resample_poly(ent, self.up, self.down).astype(np.float32)
        saida = y[ini * self.up // self.down: fim * self.up // self.down]
        ctx = min(self._ov, fim)
        self._hist = ent[fim - ctx:]
        self._ja = ctx
        return saida


# ------------------------------------------------------------------------------------------------ intercalação
class Intercalador:
    """Junta dois canais mono (0 = microfone, 1 = computador), já em 16 kHz, num fluxo estéreo alinhado pelo relógio."""

    def __init__(self, relogio: Callable[[], float] = time.monotonic, taxa: int = TAXA, bloco_s: float = BLOCO_S,
                 atraso_s: float = ATRASO_S) -> None:
        self._relogio = relogio
        self.taxa = taxa
        self._bloco = int(bloco_s * taxa)
        self._atraso = atraso_s
        self._t0 = relogio()
        self._emitido = 0
        self._buf = [np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)]
        self.preenchido = [0, 0]   # amostras de silêncio inseridas por canal (diagnóstico)
        self.descartado = [0, 0]
        self._trava = threading.Lock()

    def anexar(self, canal: int, mono: np.ndarray) -> None:
        if len(mono):
            with self._trava:
                self._buf[canal] = np.concatenate([self._buf[canal], np.asarray(mono, dtype=np.float32).reshape(-1)])

    def _emitir(self, alvo: int) -> np.ndarray:
        saida = np.zeros((alvo, 2), dtype=np.float32)
        for c in (0, 1):
            b = self._buf[c]
            if len(b) < alvo:
                self.preenchido[c] += alvo - len(b)
                saida[:len(b), c] = b
                b = np.zeros(0, dtype=np.float32)
            else:
                saida[:, c] = b[:alvo]
                b = b[alvo:]
            exc = int(EXCESSO_S * self.taxa)
            if len(b) > exc:   # adiantado demais (o silêncio preenchido antes já cobria este trecho): descarta o excesso
                manter = int(MANTER_S * self.taxa)
                self.descartado[c] += len(b) - manter
                b = b[-manter:]
            self._buf[c] = b
        self._emitido += alvo
        return saida.reshape(-1)

    def coletar(self, agora: float | None = None) -> np.ndarray | None:
        """Bloco estéreo intercalado (float32, E D E D...) se já passou tempo para pelo menos `bloco_s`; senão None."""
        with self._trava:
            agora = self._relogio() if agora is None else agora
            alvo = int((agora - self._t0 - self._atraso) * self.taxa) - self._emitido
            if alvo < self._bloco:
                return None
            return self._emitir(alvo)

    def descarregar(self, agora: float | None = None) -> np.ndarray | None:
        """No fim: entrega o que o relógio já cobre, sem a folga."""
        with self._trava:
            agora = self._relogio() if agora is None else agora
            alvo = int((agora - self._t0) * self.taxa) - self._emitido
            return self._emitir(alvo) if alvo > 0 else None


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0


# ------------------------------------------------------------------------------------------------ dispositivos
class Dispositivo(Protocol):
    nome: str
    taxa: int

    def ler(self) -> np.ndarray: ...      # mono float32 na taxa do dispositivo (o que chegou desde a última leitura)
    def vivo(self) -> bool: ...
    def fechar(self) -> None: ...


class MicrofoneIndisponivel(RuntimeError):
    """Nenhum modo de acesso entregou sinal do microfone padrão: a gravação não vale."""


class Fabrica(Protocol):
    def abrir(self, tipo: str, modo: str = "wasapi") -> Dispositivo | None: ...   # tipo: "mic" ou "sistema"; modo: MODOS_MIC
    def padroes(self) -> dict: ...                           # {"mic": nome|None, "saida": nome|None}
    def renovar(self) -> None: ...                           # reinicia o PortAudio (renova a lista de dispositivos)
    def encerrar(self) -> None: ...


_SONDA = (
    "import json, pyaudiowpatch as p\n"
    "pa = p.PyAudio()\n"
    "try:\n"
    "    w = pa.get_host_api_info_by_type(p.paWASAPI)\n"
    "    def nome(i):\n"
    "        return pa.get_device_info_by_index(i)['name'] if i is not None and i >= 0 else None\n"
    "    print(json.dumps({'mic': nome(w['defaultInputDevice']), 'saida': nome(w['defaultOutputDevice'])}))\n"
    "finally:\n"
    "    pa.terminate()\n"
)


_SONDA_LISTA = (
    "import json, pyaudiowpatch as p\n"
    "pa = p.PyAudio()\n"
    "try:\n"
    "    w = pa.get_host_api_info_by_type(p.paWASAPI)\n"
    "    nomes = []\n"
    "    for k in range(pa.get_device_count()):\n"
    "        d = pa.get_device_info_by_index(k)\n"
    "        if d['hostApi'] == w['index'] and d['maxInputChannels'] > 0 and not d.get('isLoopbackDevice'):\n"
    "            nomes.append(str(d['name']))\n"
    "    print(json.dumps(nomes))\n"
    "finally:\n"
    "    pa.terminate()\n"
)


def listar_microfones(executar=None) -> list[str]:
    """Nomes dos microfones (entradas WASAPI, sem loopback) que a captura do Python enxerga. Roda num processo à parte, que
    não mexe nos fluxos de uma gravação em curso. Lista vazia se a captura não existir nesta máquina."""
    ok, _ = disponivel()
    if executar is None and not ok:
        return []
    try:
        if executar is None:
            sem_janela = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            r = subprocess.run([sys.executable, "-c", _SONDA_LISTA], capture_output=True, text=True, timeout=10,
                               creationflags=sem_janela)
            saida = r.stdout
        else:
            saida = executar()
        nomes = json.loads(saida.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return []
    vistos: list[str] = []
    for n in nomes:
        if isinstance(n, str) and n.strip() and n not in vistos:
            vistos.append(n)
    return vistos


def testar_microfone(nome: str, fabrica=None, duracao_s: float = 2.0, dormir=time.sleep) -> dict:
    """Abre o microfone escolhido (`nome`; vazio = padrão do Windows) por `duracao_s` e devolve o pico em dBFS. Só mede:
    não grava arquivo nem reproduz som."""
    proprio = fabrica is None
    if proprio:
        ok, motivo = disponivel()
        if not ok:
            return {"ok": False, "motivo": "captura-indisponivel", "detalhe": motivo}
    try:
        fab = fabrica if fabrica is not None else FabricaWasapi()
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "motivo": "captura-falhou", "detalhe": type(e).__name__}
    d = None
    try:
        d = fab.abrir_mic_nomeado(nome) if nome else None
        usou_padrao = d is None
        if d is None:
            d = fab.abrir("mic")
        if d is None:
            return {"ok": False, "motivo": "microfone"}
        pico = 0.0
        restante = duracao_s
        while restante > 0:
            dormir(0.1)
            restante -= 0.1
            x = d.ler()
            if len(x):
                pico = max(pico, float(np.max(np.abs(x))))
        db = round(20 * float(np.log10(max(pico, 1e-6))), 1)
        return {"ok": True, "pico_db": db, "padrao": usou_padrao}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "motivo": "captura-falhou", "detalhe": type(e).__name__}
    finally:
        if d is not None:
            d.fechar()
        if proprio:
            fab.encerrar()


class _DispositivoWasapi:
    """Fluxo de entrada do PortAudio (WASAPI, MME ou DirectSound), mono por média dos canais."""

    def __init__(self, pa, info: dict, tipo: str, modo: str = "wasapi") -> None:
        import pyaudiowpatch as pyaudio
        self.nome = str(info["name"])
        self.taxa = int(info["defaultSampleRate"])
        self.canais = max(1, int(info["maxInputChannels"]))
        self.tipo = tipo
        self.modo = modo
        self._fila: queue.SimpleQueue[bytes] = queue.SimpleQueue()

        def retorno(dados, quadros, tempo, estado):
            self._fila.put(dados)
            return (None, pyaudio.paContinue)

        self._fluxo = pa.open(format=pyaudio.paFloat32, channels=self.canais, rate=self.taxa, input=True,
                              input_device_index=int(info["index"]), frames_per_buffer=max(256, self.taxa // 50),
                              stream_callback=retorno)

    def ler(self) -> np.ndarray:
        partes = []
        while True:
            try:
                partes.append(self._fila.get_nowait())
            except queue.Empty:
                break
        if not partes:
            return np.zeros(0, dtype=np.float32)
        x = np.frombuffer(b"".join(partes), dtype=np.float32)
        x = x[: (len(x) // self.canais) * self.canais].reshape(-1, self.canais)
        return x.mean(axis=1).astype(np.float32)

    def vivo(self) -> bool:
        try:
            return bool(self._fluxo.is_active())
        except Exception:  # noqa: BLE001
            return False

    def fechar(self) -> None:
        try:
            self._fluxo.stop_stream()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._fluxo.close()
        except Exception:  # noqa: BLE001
            pass


class FabricaWasapi:
    """Dispositivos reais do Windows (PyAudioWPatch)."""

    def __init__(self) -> None:
        import pyaudiowpatch as pyaudio   # ImportError = sem captura nesta máquina (quem chama trata)
        self._m = pyaudio
        self._pa = pyaudio.PyAudio()
        self._sonda: dict = {}   # padrões vistos por um processo novo (lista de dispositivos sempre fresca)
        self._conferida = False  # a lista foi comparada com a da sonda desde o último reinício (só então, com tudo fechado)

    def _nome(self, i) -> str | None:
        return str(self._pa.get_device_info_by_index(i)["name"]) if i is not None and i >= 0 else None

    def _lista_velha(self, tipo: str) -> bool:
        """A lista deste processo (PortAudio) discorda do que um processo novo vê como padrão? Então é preciso reiniciá-la."""
        esperado = self._sonda.get("mic" if tipo == "mic" else "saida")
        if not esperado or self._conferida:   # reiniciar com um fluxo aberto fecharia o outro
            return False
        try:
            wasapi = self._pa.get_host_api_info_by_type(self._m.paWASAPI)
            atual = self._nome(wasapi["defaultInputDevice" if tipo == "mic" else "defaultOutputDevice"])
        except Exception:  # noqa: BLE001
            return True
        return atual != esperado

    def _info_mic(self, modo: str) -> dict | None:
        wasapi = self._pa.get_host_api_info_by_type(self._m.paWASAPI)
        i = wasapi["defaultInputDevice"]
        if i < 0:
            return None
        info_w = self._pa.get_device_info_by_index(i)
        if modo == "wasapi":
            return info_w
        tipo_api = self._m.paMME if modo == "mme" else self._m.paDirectSound
        api = self._pa.get_host_api_info_by_type(tipo_api)
        # o MME corta o nome em 31 letras: casa pelo começo; sem casar, vale o padrão da própria API (segue o Windows)
        base = str(info_w["name"])
        for k in range(self._pa.get_device_count()):
            d = self._pa.get_device_info_by_index(k)
            if d["hostApi"] == api["index"] and d["maxInputChannels"] > 0 and (base.startswith(str(d["name"])) or str(d["name"]).startswith(base)):
                return d
        j = api["defaultInputDevice"]
        return self._pa.get_device_info_by_index(j) if j >= 0 else None

    def _info_mic_nomeado(self, nome: str, modo: str) -> dict | None:
        """Aparelho de entrada cujo nome casa com `nome` (preferencias.nomes_casam) na API do `modo`; None se não houver."""
        tipo_api = {"wasapi": self._m.paWASAPI, "mme": self._m.paMME, "directsound": self._m.paDirectSound}[modo]
        api = self._pa.get_host_api_info_by_type(tipo_api)
        todos = [self._pa.get_device_info_by_index(k) for k in range(self._pa.get_device_count())]
        entradas = [d for d in todos if d["hostApi"] == api["index"] and d["maxInputChannels"] > 0]
        i = preferencias.escolher(nome, [str(d["name"]) for d in entradas])
        return None if i is None else entradas[i]

    def abrir_mic_nomeado(self, nome: str, modo: str = "wasapi") -> Dispositivo | None:
        """Abre o microfone escolhido pelo nome (não o padrão do Windows). None se não existir nesse modo ou não abrir."""
        try:
            if self._lista_velha("mic"):
                self.renovar()
            self._conferida = True
            info = self._info_mic_nomeado(nome, modo)
            return None if info is None else _DispositivoWasapi(self._pa, info, "mic", modo)
        except Exception as e:  # noqa: BLE001
            print(f"[captura] não abriu o microfone escolhido ({modo}): {type(e).__name__}: {e}", flush=True)
            return None

    def abrir(self, tipo: str, modo: str = "wasapi") -> Dispositivo | None:
        try:
            if self._lista_velha(tipo):
                print(f"[captura] a lista de dispositivos estava velha: reiniciando o PortAudio ({tipo}).", flush=True)
                self.renovar()
            self._conferida = True
            if tipo == "mic":
                info = self._info_mic(modo)
                if info is None:
                    return None
            else:
                info = self._pa.get_default_wasapi_loopback()
            return _DispositivoWasapi(self._pa, info, tipo, modo if tipo == "mic" else "wasapi")
        except Exception as e:  # noqa: BLE001
            print(f"[captura] não abriu o dispositivo '{tipo}' ({modo}): {type(e).__name__}: {e}", flush=True)
            return None

    def padroes(self) -> dict:
        try:
            # sem janela: rodando por pythonw, cada sonda abriria um console piscando a cada 8 s
            sem_janela = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            r = subprocess.run([sys.executable, "-c", _SONDA], capture_output=True, text=True, timeout=10,
                               creationflags=sem_janela)
            self._sonda = json.loads(r.stdout.strip().splitlines()[-1])
            return self._sonda
        except Exception:  # noqa: BLE001
            return {}

    def renovar(self) -> None:
        try:
            self._pa.terminate()
        except Exception:  # noqa: BLE001
            pass
        self._pa = self._m.PyAudio()
        self._conferida = False

    def encerrar(self) -> None:
        try:
            self._pa.terminate()
        except Exception:  # noqa: BLE001
            pass


def disponivel() -> tuple[bool, str]:
    """A captura funciona nesta máquina? (Windows com PyAudioWPatch instalado)."""
    if sys.platform != "win32":
        return False, "A captura automática só existe no Windows."
    try:
        import pyaudiowpatch  # noqa: F401
    except ImportError:
        return False, "Falta instalar o PyAudioWPatch (pip install PyAudioWPatch)."
    return True, ""


# ---------------------------------------------------------------------------------------------------- captura
class Captura:
    """Abre microfone e loopback, e entrega blocos estéreo a `ao_bloco(pcm_intercalado, rms_computador, rms_microfone)`."""

    def __init__(self, ao_bloco: Callable[[np.ndarray, float, float], None], relogio: Callable[[], float] = time.monotonic,
                 fabrica: Fabrica | None = None, sonda_s: float = SONDA_S, passo_s: float = PASSO_S,
                 parede: Callable[[], float] = time.time, teste_sinal_s: float = TESTE_SINAL_S,
                 dormir: Callable[[float], None] = time.sleep, silencio_reabrir_s: float = SILENCIO_REABRIR_S,
                 preferencia_mic: Callable[[], str] | None = None) -> None:
        self._ao_bloco = ao_bloco
        # nome do microfone escolhido na tela, lido no início de cada gravação (padrão: arquivo em dados/)
        self._ler_preferencia = preferencia_mic or (lambda: preferencias.ler_microfone()["nome"])
        self._mic_pref = ""                  # escolha desta gravação (vazia = padrão do Windows)
        self._mic_nome = ""                  # nome do aparelho aberto agora
        self._mic_caiu = False               # a escolha não valeu e o padrão do Windows foi usado
        self._relogio = relogio
        self._parede = parede
        # ao_espera(salto_s) -> bool: o PC dormiu; True = continuar sozinho, False = o dono vai parar a gravação
        self.ao_espera: Callable[[float], bool] | None = None
        # ao_erro(motivo, exceção): falha que a captura não resolve sozinha (o dono para a gravação)
        self.ao_erro: Callable[[str, BaseException], None] | None = None
        self._pausada = False
        self._trava_laco = threading.RLock()
        self._m_ant = self._p_ant = 0.0
        self._fabrica = fabrica
        self._sonda_s = sonda_s
        self._passo = passo_s
        self._teste_sinal_s = teste_sinal_s
        self._dormir = dormir
        self._silencio_reabrir_s = silencio_reabrir_s
        self.avisos: list[str] = []          # situação atual (o que está errado agora)
        self.eventos: list[str] = []         # histórico da gravação (reaberturas, canais que caíram), vai para o meta da saída
        self._modo_mic = ""                  # modo de acesso que entregou sinal (tentado primeiro nas reaberturas)
        self._motivo_mic = ""
        self._pre: list[np.ndarray | None] = [None, None]   # o que a leitura de prova já colheu (entra no fluxo)
        self._ultimo_sinal = [0.0, 0.0]      # último instante com amostra diferente de zero, por canal
        self._disp: list[Dispositivo | None] = [None, None]
        self._amost: list[Reamostrador | None] = [None, None]
        self._tentou = [0.0, 0.0]
        self._padroes: dict = {}
        self._ultima_sonda = 0.0
        self.inter = Intercalador(relogio)
        self._parar = threading.Event()
        self._fio: threading.Thread | None = None
        self.reaberturas = 0

    # -- ciclo de vida
    def iniciar(self) -> None:
        if self._fabrica is None:
            self._fabrica = FabricaWasapi()
        try:
            self._mic_pref = str(self._ler_preferencia() or "").strip()
        except Exception:  # noqa: BLE001
            self._mic_pref = ""
        self._padroes = self._fabrica.padroes()
        self._ultima_sonda = self._relogio()
        self._abrir_todos()
        if self._disp[0] is None:   # sem microfone não há gravação válida (a transcrição sairia vazia)
            self._fechar(1)
            self._fabrica.encerrar()
            raise MicrofoneIndisponivel(self._motivo_mic or "o microfone padrão não abriu nem entregou sinal")
        self._m_ant, self._p_ant = self._relogio(), self._parede()
        self.inter = Intercalador(self._relogio)   # depois da abertura: a leitura de prova (~1 s) entra no fluxo
        self._parar.clear()
        self._fio = threading.Thread(target=self._laco, name="aveia-captura", daemon=True)
        self._fio.start()

    def parar(self) -> None:
        self._parar.set()
        if self._fio is not None:
            self._fio.join(timeout=5)
        if not self._pausada:   # parada em pausa: não há o que ler, e o relógio do intercalador cobriria o tempo parado
            self._passo_leitura()
            resto = self.inter.descarregar()
            if resto is not None:
                self._entregar(resto)
        for i in (0, 1):
            self._fechar(i)
        if self._fabrica is not None:
            self._fabrica.encerrar()

    # -- pausa
    @property
    def pausada(self) -> bool:
        return self._pausada

    def pausar(self, entregar_resto: bool = True) -> None:
        """Fecha os dispositivos e para de entregar blocos (a sessão do dono segue aberta). Idempotente."""
        with self._trava_laco:
            if self._pausada:
                return
            if entregar_resto:
                self._passo_leitura()
                resto = self.inter.descarregar()
                if resto is not None:
                    self._entregar(resto)
            for i in (0, 1):
                self._fechar(i)
            self._pausada = True

    def retomar(self, renovar: bool = False) -> None:
        """Reabre os dispositivos e recomeça o relógio (o tempo parado não é preenchido). `renovar`: reinicia o PortAudio
        antes (depois da espera do Windows a lista de dispositivos muda). Falhas sobem para quem chamou."""
        with self._trava_laco:
            if not self._pausada:
                return
            if renovar:
                self._fabrica.renovar()
            self._abrir_todos()
            self.inter = Intercalador(self._relogio)
            self._ultima_sonda = self._relogio()
            novos = self._fabrica.padroes()
            if novos:
                self._padroes = novos
            self._m_ant, self._p_ant = self._relogio(), self._parede()
            self._pausada = False

    # -- internos
    def _registrar(self, texto: str) -> None:
        """Diz no log e guarda no histórico da gravação (vai para o meta da saída)."""
        print(f"[captura] {texto}", flush=True)
        if texto not in self.eventos:
            self.eventos.append(texto)

    def _provar_sinal(self, d: Dispositivo) -> np.ndarray | None:
        """Lê ~`teste_sinal_s` do dispositivo: devolve o que chegou se houve amostra diferente de zero; None se só veio zero
        digital exato (ou nada). Sem teste (`teste_sinal_s` <= 0) aceita."""
        if self._teste_sinal_s <= 0:
            return np.zeros(0, dtype=np.float32)
        partes: list[np.ndarray] = []
        for _ in range(max(1, round(self._teste_sinal_s / PASSO_TESTE_S))):
            self._dormir(PASSO_TESTE_S)
            x = d.ler()
            if len(x):
                partes.append(x)
                if x.any():
                    break
        todo = np.concatenate(partes) if partes else np.zeros(0, dtype=np.float32)
        return todo if todo.any() else None

    def _abrir_mic_escolhido(self) -> tuple[Dispositivo | None, np.ndarray | None, list[str]]:
        """Microfone escolhido na tela: procura pelo nome em WASAPI, MME e DirectSound, com a mesma prova de sinal."""
        falhas: list[str] = []
        abrir = getattr(self._fabrica, "abrir_mic_nomeado", None)
        if abrir is None:
            return None, None, ["fábrica sem busca por nome"]
        for modo in MODOS_MIC:
            d = abrir(self._mic_pref, modo)
            if d is None:
                falhas.append(f"{modo}: não achou")
                continue
            x = self._provar_sinal(d)
            if x is None:
                d.fechar()
                falhas.append(f"{modo}: só silêncio digital")
                continue
            self._modo_mic = modo
            return d, x, falhas
        return None, None, falhas

    def _abrir_mic(self) -> tuple[Dispositivo | None, np.ndarray | None]:
        """Microfone escolhido na tela, se houver; sem achar ou mudo, o padrão do Windows: WASAPI primeiro (ou o modo que já
        funcionou), depois os outros modos de acesso ao mesmo microfone. Só vale o que entrega sinal."""
        self._mic_caiu = False
        if self._mic_pref:
            d, x, falhas = self._abrir_mic_escolhido()
            if d is not None:
                self._motivo_mic = ""
                self._mic_nome = str(getattr(d, "nome", "") or "")
                return d, x
            self._mic_caiu = True
            self._registrar("microfone escolhido indisponível: usando o padrão (" + "; ".join(falhas) + ").")
        ordem = ([self._modo_mic] if self._modo_mic else []) + [m for m in MODOS_MIC if m != self._modo_mic]
        falhas = []
        for modo in ordem:
            d = self._fabrica.abrir("mic", modo)
            if d is None:
                falhas.append(f"{modo}: não abriu")
                continue
            x = self._provar_sinal(d)
            if x is None:
                d.fechar()
                falhas.append(f"{modo}: só silêncio digital")
                continue
            if modo != MODOS_MIC[0] and modo != self._modo_mic:
                self._registrar(f"o microfone padrão só entregou sinal pelo modo {modo} ({'; '.join(falhas) or 'modo anterior falhou'}).")
            self._modo_mic, self._motivo_mic = modo, ""
            self._mic_nome = str(getattr(d, "nome", "") or "")
            return d, x
        self._motivo_mic = "microfone padrão sem sinal: " + "; ".join(falhas)
        self._mic_nome = ""
        self._registrar(self._motivo_mic)
        return None, None

    def _abrir(self, i: int) -> None:
        if i == 0:
            d, pre = self._abrir_mic()
            self._pre[0] = pre if (pre is not None and len(pre)) else None
        else:
            d = self._fabrica.abrir("sistema")
            self._pre[1] = None
        self._tentou[i] = self._ultimo_sinal[i] = self._relogio()
        self._disp[i] = d
        self._amost[i] = Reamostrador(d.taxa) if d is not None else None

    def _atualizar_avisos(self) -> None:
        rotulos = ("microfone", "áudio do computador")
        novos = []
        for i in (0, 1):
            if self._disp[i] is None and not self._pausada:
                novos.append(f"Sem {rotulos[i]}: canal em silêncio.")
        if self._mic_caiu and self._disp[0] is not None and not self._pausada:
            novos.append("Microfone escolhido indisponível: usando o padrão.")
        if self._disp[0] is not None and not self._pausada and self._relogio() - self._ultimo_sinal[0] >= MUDO_AVISO_S:
            novos.append("Microfone sem sinal (zero digital).")
        self.avisos = novos

    def _abrir_todos(self) -> None:
        for i in (0, 1):
            self._abrir(i)
        self._atualizar_avisos()
        if self._disp[1] is None:
            self._registrar("o áudio do computador não abriu: o canal fica em silêncio.")

    def estado_canais(self) -> dict:
        """{"canais": {"mic": "ok"|"mudo"|"falhou"|"pausa", "sistema": ...}, "avisos": [...]}: o que a tela mostra."""
        agora = self._relogio()
        r = {}
        for i, nome in ((0, "mic"), (1, "sistema")):
            if self._pausada:
                r[nome] = "pausa"
            elif self._disp[i] is None:
                r[nome] = "falhou"
            elif i == 0 and agora - self._ultimo_sinal[0] >= MUDO_AVISO_S:
                r[nome] = "mudo"   # no computador o silêncio é normal (nada tocando): só o microfone pode estar mudo
            else:
                r[nome] = "ok"
        self._atualizar_avisos()
        return {"canais": r, "avisos": list(self.avisos), "modo_mic": self._modo_mic,
                "mic_nome": self._mic_nome if self._disp[0] is not None else "",
                "mic_escolhido": self._mic_pref, "mic_caiu_no_padrao": bool(self._mic_caiu and self._disp[0] is not None)}

    def _fechar(self, i: int) -> None:
        if self._disp[i] is not None:
            self._disp[i].fechar()
        self._disp[i] = self._amost[i] = None

    def _passo_leitura(self) -> None:
        for i in (0, 1):
            d = self._disp[i]
            if d is None:
                continue
            x = d.ler()
            if self._pre[i] is not None:   # o que a leitura de prova colheu vem antes
                x = np.concatenate([self._pre[i], x])
                self._pre[i] = None
            if len(x):
                if x.any():
                    self._ultimo_sinal[i] = self._relogio()
                self.inter.anexar(i, self._amost[i].processar(x))
            if not d.vivo():   # fone desligado, dispositivo removido...
                self._fechar(i)
                self._tentou[i] = self._relogio()

    def _entregar(self, bloco: np.ndarray) -> None:
        try:
            self._ao_bloco(bloco, rms(bloco[1::2]), rms(bloco[0::2]))
        except Exception as e:  # noqa: BLE001
            print(f"[captura] o consumidor do bloco falhou: {type(e).__name__}: {e}", flush=True)

    def _reabrir_dispositivos(self, motivo: str) -> None:
        """Fecha tudo, reinicia o PortAudio (renova a lista) e abre de novo os padrões do momento. Chamado com `_trava_laco`."""
        self._registrar(f"{motivo}: reabrindo os dispositivos.")
        for i in (0, 1):
            self._fechar(i)
        self._fabrica.renovar()
        self._abrir_todos()
        self.reaberturas += 1
        novos = self._fabrica.padroes()
        if novos:
            self._padroes = novos
        self._ultima_sonda = self._relogio()

    def _vigiar_silencio(self) -> None:
        """30 s de zero digital exato em todos os canais abertos (ou só no microfone) reabrem os dispositivos."""
        agora = self._relogio()
        zero = {i: agora - self._ultimo_sinal[i] for i in (0, 1) if self._disp[i] is not None}
        if not zero:
            return
        lim = self._silencio_reabrir_s
        if 0 in zero and zero[0] >= lim:
            self._reabrir_dispositivos("microfone em silêncio digital")
        elif len(zero) == 2 and all(z >= lim for z in zero.values()):
            self._reabrir_dispositivos("todos os canais em silêncio digital")

    def _verificar_mudanca(self) -> None:
        agora = self._relogio()
        if agora - self._ultima_sonda >= self._sonda_s:
            self._ultima_sonda = agora
            novos = self._fabrica.padroes()
            if novos and self._padroes and novos != self._padroes:
                print("[captura] o dispositivo padrão mudou: reabrindo os dispositivos.", flush=True)
                for i in (0, 1):
                    self._fechar(i)
                self._fabrica.renovar()
                self._abrir_todos()
                self.reaberturas += 1
            if novos:
                self._padroes = novos
        for i in (0, 1):   # um dispositivo que caiu: tenta de novo de tempos em tempos
            if self._disp[i] is None and agora - self._tentou[i] >= REABRIR_S:
                self._abrir(i)
                self._atualizar_avisos()

    def _salto_espera(self) -> float:
        """Segundos de salto se o PC dormiu desde a volta anterior (0 se não). Em pausa só atualiza as marcas: quem pausou
        manda, uma espera durante a pausa não retoma nada."""
        m, p = self._relogio(), self._parede()
        dm, dp = m - self._m_ant, p - self._p_ant
        self._m_ant, self._p_ant = m, p
        if self._pausada:
            return 0.0
        salto = max(dm, dp - dm)
        return salto if (dm > SALTO_ESPERA_S or dp - dm > SALTO_ESPERA_S) else 0.0

    def _falhou(self, motivo: str, e: BaseException) -> None:
        if self.ao_erro is not None:
            try:
                self.ao_erro(motivo, e)
            except Exception as e2:  # noqa: BLE001
                print(f"[captura] o dono não tratou a falha: {type(e2).__name__}: {e2}", flush=True)

    def _tratar_espera(self, salto: float) -> None:
        print(f"[captura] o computador ficou em espera por ~{int(salto)} s: captura em pausa.", flush=True)
        for i in (0, 1):
            self._fechar(i)
        self._pausada = True
        continuar = True
        if self.ao_espera is not None:
            try:
                continuar = bool(self.ao_espera(salto))
            except Exception as e:  # noqa: BLE001
                print(f"[captura] falha ao tratar a espera: {type(e).__name__}: {e}", flush=True)
                self._falhou("erro", e)
                return
        if not continuar:
            return   # o dono vai parar a gravação; a captura fica parada até o `parar`
        try:
            self.retomar(renovar=True)
        except Exception as e:  # noqa: BLE001
            print(f"[captura] não reabriu os dispositivos depois da espera: {type(e).__name__}: {e}", flush=True)
            self._falhou("erro-retomada", e)

    def _passo_laco(self) -> None:
        with self._trava_laco:
            salto = self._salto_espera()
            if salto:
                self._tratar_espera(salto)
                return
            if self._pausada:
                return
            self._passo_leitura()
            bloco = self.inter.coletar()
            if bloco is not None:
                self._entregar(bloco)
            self._vigiar_silencio()
            self._verificar_mudanca()
            self._atualizar_avisos()

    def _laco(self) -> None:
        try:
            while not self._parar.wait(self._passo):
                try:
                    self._passo_laco()
                except Exception as e:  # noqa: BLE001
                    print(f"[captura] erro no laço (segue): {type(e).__name__}: {e}", flush=True)
        except BaseException as e:  # noqa: BLE001  (nada mata a thread calado)
            print(f"[captura] o laço da captura caiu: {type(e).__name__}: {e}", flush=True)
            self._falhou("erro", e)


# ------------------------------------------------------------------------------------------------ diagnóstico
def _testar() -> int:
    ok, motivo = disponivel()
    if not ok:
        print(motivo)
        return 1
    fab = FabricaWasapi()
    try:
        for tipo, rotulo in (("mic", "microfone"), ("sistema", "loopback")):
            d = fab.abrir(tipo)
            if d is None:
                print(f"{rotulo}: não abriu")
                continue
            time.sleep(2.0)
            x = d.ler()
            print(f"{rotulo}: taxa={d.taxa} Hz, canais={d.canais}, amostras_recebidas={'sim' if len(x) else 'nao'} ({len(x)})")
            d.fechar()
    finally:
        fab.encerrar()
    return 0


if __name__ == "__main__":
    sys.exit(_testar() if "--testar" in sys.argv else 2)
