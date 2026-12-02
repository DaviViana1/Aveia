"""Preferências locais da gravação automática, guardadas em `dados/` (fora do Git; `AVEIA_DADOS` troca a pasta).

Hoje só o microfone: a tela manda o nome do aparelho que o usuário escolheu (ou que a gravação manual abriu) e a gravação
automática, que roda em Python, procura esse aparelho pelo nome. O identificador do navegador não serve no Python; o nome
serve, com cuidado (o MME corta o nome em 31 caracteres e o navegador acrescenta prefixos e ids de hardware).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ARQUIVO = "preferencia_microfone.json"
MAX_NOME = 200
ESPERA_MAX_S = 1.0     # tempo total de novas tentativas quando o Windows trava o arquivo (leitor e escritor ao mesmo tempo)
ESPERA_PASSO_S = 0.01
MME_CORTE = 31         # o MME corta o nome do aparelho em 31 caracteres
_trava = threading.Lock()
_PREFIXOS = ("padrao - ", "default - ", "comunicacoes - ", "communications - ")


def pasta() -> Path:
    return Path(os.environ.get("AVEIA_DADOS") or Path(__file__).resolve().parent.parent / "dados")


def nome_valido(nome: object) -> bool:
    """Texto sem caracteres de controle e de até `MAX_NOME` caracteres (vazio vale: padrão do sistema)."""
    return isinstance(nome, str) and len(nome) <= MAX_NOME and not any(unicodedata.category(c) == "Cc" for c in nome)


def gravar_microfone(nome: str) -> dict:
    """Guarda só `nome` e `atualizado`. Escrita atômica (arquivo temporário e troca). A troca tenta de novo por até
    `ESPERA_MAX_S` se o Windows a recusar (um leitor está com o arquivo aberto)."""
    if not nome_valido(nome):
        raise ValueError("nome inválido")
    dado = {"nome": nome.strip(), "atualizado": datetime.now().isoformat(timespec="seconds")}
    with _trava:
        p = pasta()
        p.mkdir(parents=True, exist_ok=True)
        tmp = p / f"{ARQUIVO}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(dado, ensure_ascii=False), encoding="utf-8")
        limite = time.monotonic() + ESPERA_MAX_S
        try:
            while True:
                try:
                    os.replace(tmp, p / ARQUIVO)
                    break
                except PermissionError:
                    if time.monotonic() >= limite:
                        raise
                    time.sleep(ESPERA_PASSO_S)
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
    return dado


def ler_microfone() -> dict:
    """{"nome": str, "atualizado": str}. Arquivo travado por uma troca em andamento (PermissionError) ou lido pela metade
    (JSON parcial) tenta de novo por até `ESPERA_MAX_S`; só depois disso, ou sem arquivo, devolve nome vazio (microfone
    padrão do Windows)."""
    vazio = {"nome": "", "atualizado": ""}
    limite = time.monotonic() + ESPERA_MAX_S
    while True:
        try:
            d = json.loads((pasta() / ARQUIVO).read_text(encoding="utf-8"))
            nome = d.get("nome", "") if isinstance(d, dict) else ""
            if nome_valido(nome):
                return {"nome": nome.strip(), "atualizado": str(d.get("atualizado") or "")}
            return vazio
        except FileNotFoundError:
            return vazio
        except (PermissionError, ValueError, OSError):   # ValueError inclui JSON parcial
            if time.monotonic() >= limite:
                return vazio
            time.sleep(ESPERA_PASSO_S)


# ---------------------------------------------------------------------------------------------- comparação de nomes
def _sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalizar(nome: str) -> str:
    """Minúsculas, sem acentos, espaços únicos, sem prefixo do navegador ("Padrão - ", "Default - ", "Comunicações - ",
    "Communications - ") e sem o id de hardware entre parênteses no fim (ex.: "(0c45:6366)")."""
    s = re.sub(r"\s+", " ", _sem_acento(str(nome or "")).lower()).strip()
    for p in _PREFIXOS:
        if s.startswith(p):
            s = s[len(p):].strip()
            break
    s = re.sub(r"\s*\([0-9a-f]{4}:[0-9a-f]{4}\)\s*$", "", s).strip()
    return s


def _casa(escolhido: str, dispositivo: str) -> str:
    """"exato" (iguais depois de normalizar), "inicio" (o aparelho tem exatamente 31 caracteres, o corte do MME, e é o
    começo do nome escolhido) ou "" (não casa). Início de outro tamanho não vale: "Headset Mic" não é "Headset Mic 2"."""
    a, b = normalizar(escolhido), normalizar(dispositivo)
    if not a or not b:
        return ""
    if a == b:
        return "exato"
    if len(str(dispositivo).strip()) == MME_CORTE and a.startswith(b):
        return "inicio"
    return ""


def nomes_casam(escolhido: str, dispositivo: str) -> bool:
    return bool(_casa(escolhido, dispositivo))


def escolher(escolhido: str, nomes: list[str]) -> int | None:
    """Índice do aparelho da lista que é o escolhido. Nome idêntico (normalizado) tem prioridade. Sem idêntico, vale o
    casamento pelo início (nome cortado do MME) só se for um aparelho só; com mais de um, não escolhe nenhum (None)."""
    r = [_casa(escolhido, n) for n in nomes]
    if "exato" in r:
        return r.index("exato")
    inicio = [i for i, x in enumerate(r) if x == "inicio"]
    return inicio[0] if len(inicio) == 1 else None
