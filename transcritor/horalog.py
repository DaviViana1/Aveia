"""Data e hora no começo de cada linha que o servidor escreve em stdout e stderr (o `aveia.log` do disparo automático).

Sem isto o log diz o que aconteceu mas não quando, e uma gravação muda de 46 min não se liga a nenhuma hora. Só `instalar()`
mexe nos fluxos (o `app.principal` o chama; importar o módulo nos testes não muda nada).
"""
from __future__ import annotations

import sys
import threading
from datetime import datetime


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


def instalar() -> None:
    """Põe a hora nas linhas de stdout e stderr (uma vez só; fluxo ausente, como no pythonw sem redirecionamento, fica)."""
    for nome in ("stdout", "stderr"):
        f = getattr(sys, nome, None)
        if f is not None and not isinstance(f, SaidaComHora):
            setattr(sys, nome, SaidaComHora(f))
