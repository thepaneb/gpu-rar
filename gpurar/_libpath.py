"""Resolve o caminho das bibliotecas nativas conforme a plataforma.

Windows -> ``.dll``; macOS -> ``.dylib``; Linux/outros Unix -> ``.so``.
As bibliotecas ficam em ``native/`` ao lado dos fontes (e são ignoradas pelo
git). Os builds estão em ``tools/build_*.ps1`` (Windows) e
``tools/build_native_unix.sh`` (Linux/macOS).
"""

from __future__ import annotations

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
    return Path(__file__).resolve().parent.parent / "native" / (nome + sufixo)
