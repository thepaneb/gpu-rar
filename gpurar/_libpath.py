"""Resolve o caminho das bibliotecas nativas conforme a plataforma.

Windows -> ``.dll``; macOS -> ``.dylib``; Linux/outros Unix -> ``.so``.
Procura em ordem: ``$GPURAR_NATIVE_DIR``, ``native/`` na raiz do projeto
(caso de uso no checkout/editable) e ``gpurar/native/`` (pacote instalado).
Se nenhum existir, retorna o primeiro candidato (para a mensagem de erro).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = ["caminho_nativo"]


def caminho_nativo(nome: str) -> Path:
    if sys.platform == "win32":
        sufixo = ".dll"
    elif sys.platform == "darwin":
        sufixo = ".dylib"
    else:
        sufixo = ".so"
    arquivo = nome + sufixo
    pacote = Path(__file__).resolve().parent
    candidatos: list[Path] = []
    env = os.environ.get("GPURAR_NATIVE_DIR")
    if env:
        candidatos.append(Path(env) / arquivo)
    candidatos.append(pacote.parent / "native" / arquivo)
    candidatos.append(pacote / "native" / arquivo)
    for c in candidatos:
        if c.exists():
            return c
    return candidatos[0]
