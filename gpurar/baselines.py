"""Baselines nativos de CPU: bibliotecas consagradas de compressão.

Servem de referência para responder "como o protótipo GPU se compara ao que
já existe na CPU?".  Só entram os codecs instalados no ambiente.
"""

from __future__ import annotations

import zlib
from typing import Callable

__all__ = ["codecs_cpu"]

try:
    import brotli
except ImportError:  # pragma: no cover
    brotli = None

try:
    import zstandard  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    zstandard = None


def codecs_cpu() -> dict[str, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]]:
    """Mapeia nome -> (compress, decompress) para os codecs disponíveis."""
    codecs: dict[str, tuple[Callable[[bytes], bytes], Callable[[bytes], bytes]]] = {
        "zlib": (lambda b: zlib.compress(b, 6), zlib.decompress),
    }
    if brotli is not None:
        codecs["brotli"] = (
            lambda b: brotli.compress(b, quality=5),
            brotli.decompress,
        )
    if zstandard is not None:
        _c = zstandard.ZstdCompressor(level=3)
        _d = zstandard.ZstdDecompressor()
        codecs["zstd"] = (_c.compress, _d.decompress)
    try:
        import lz4.frame as _lz4

        codecs["lz4"] = (_lz4.compress, _lz4.decompress)
    except ImportError:  # pragma: no cover
        pass
    return codecs
