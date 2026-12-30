"""Data e hora no começo de cada linha que o servidor escreve em stdout e stderr (o `aveia.log` do disparo automático).

Sem isto o log diz o que aconteceu mas não quando, e uma gravação muda de 46 min não se liga a nenhuma hora. Só `instalar()`
mexe nos fluxos (o `app.principal` o chama; importar o módulo nos testes não muda nada).
"""
from __future__ import annotations

import os
import sys
import threading
from datetime import datetime
from pathlib import Path


class SaidaComHora:
    """Embrulha um fluxo de texto: cada linha nova ganha `AAAA-MM-DD HH:MM:SS ` na frente."""

    def __init__(self, destino, agora=datetime.now) -> None:
        self._d = destino
        self._agora = agora
        self._inicio = True
        self._trava = threading.Lock()

    def write(self, s):
        if not s:
            return 0
        with self._trava:
            partes = []
            for trecho in s.splitlines(keepends=True):
                if self._inicio:
                    partes.append(self._agora().strftime("%Y-%m-%d %H:%M:%S "))
                partes.append(trecho)
                self._inicio = trecho.endswith(("\n", "\r"))
            self._d.write("".join(partes))
        return len(s)

    def flush(self) -> None:
        try:
            self._d.flush()
        except Exception:  # noqa: BLE001
            pass

    def __getattr__(self, nome):
        return getattr(self._d, nome)


class Copia:
    """Fluxo que escreve também no arquivo de log (com hora): dentro de outro programa, o `print` do Aveia iria para onde
    ninguém lê. Falha no fluxo original ou no arquivo não derruba quem escreveu."""

    def __init__(self, original, arquivo) -> None:
        self._o = original
        self._arq = arquivo

    def write(self, s):
        for d in (self._o, self._arq):
            if d is None:
                continue
            try:
                d.write(s)
                if d is self._arq:
                    d.flush()
            except Exception:  # noqa: BLE001
                pass
        return len(s)

    def flush(self) -> None:
        for d in (self._o, self._arq):
            try:
                d.flush()
            except Exception:  # noqa: BLE001
                pass

    def __getattr__(self, nome):
        if self._o is None:
            raise AttributeError(nome)
        return getattr(self._o, nome)


def registrar_em_arquivo(caminho: Path) -> None:
    """Copia stdout e stderr para `caminho` (o aveia.log). Fluxo que já é esse arquivo fica como está. Uma vez só."""
    alvo = os.path.normcase(os.path.abspath(caminho))
    arquivo = None
    for nome in ("stdout", "stderr"):
        f = getattr(sys, nome, None)
        if isinstance(f, Copia):
            continue
        base = f._d if isinstance(f, SaidaComHora) else f
        escreve_em = getattr(base, "name", None)
        if isinstance(escreve_em, str) and os.path.normcase(os.path.abspath(escreve_em)) == alvo:
            continue
        if arquivo is None:
            try:
                Path(caminho).parent.mkdir(parents=True, exist_ok=True)
                arquivo = SaidaComHora(open(caminho, "a", encoding="utf-8", errors="replace"))
            except OSError:
                return
        setattr(sys, nome, Copia(f, arquivo))


def instalar() -> None:
    """Põe a hora nas linhas de stdout e stderr (uma vez só; fluxo ausente, como no pythonw sem redirecionamento, fica)."""
    for nome in ("stdout", "stderr"):
        f = getattr(sys, nome, None)
        if f is not None and not isinstance(f, SaidaComHora):
            setattr(sys, nome, SaidaComHora(f))
