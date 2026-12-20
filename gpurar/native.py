"""rANS nativo em CUDA (kernel dedicado) via ctypes.

Carrega ``native/rans_native.dll``, compilada por
``tools/build_rans_native.ps1`` (nvcc do CUDA redist, sem instalador/admin).
O blob gerado é autocontido (modelo de ordem 0, M=4096, estados e offsets por
lane no cabeçalho). Se a DLL não existir, ``disponivel()`` retorna False.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

__all__ = ["disponivel", "motivo_indisponivel", "rans_compress", "rans_decompress", "TAMANHO_MIN"]

_DLL = Path(__file__).resolve().parent.parent / "native" / "rans_native.dll"
_lib = None
_erro: str | None = None
_carregado = False
_buf = None            # buffer de saída reaproveitado (não thread-safe)
_buf_cap = 0


def _buffer(tamanho: int):
    global _buf, _buf_cap
    if tamanho > _buf_cap:
        _buf = ctypes.create_string_buffer(tamanho)
        _buf_cap = tamanho
    return _buf


def _carregar():
    global _lib, _erro, _carregado
    if _carregado:
        return _lib
    _carregado = True
    if not _DLL.exists():
        _erro = f"biblioteca nativa ausente: {_DLL} (rode tools/build_rans_native.ps1)"
        return None
    try:
        lib = ctypes.CDLL(str(_DLL))
    except OSError as e:
        _erro = f"falha ao carregar {_DLL}: {e}"
        return None
    lib.gpurar_rans_uncompressed_size.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.gpurar_rans_uncompressed_size.restype = ctypes.c_ulonglong
    lib.gpurar_rans_compress.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.gpurar_rans_compress.restype = ctypes.c_int
    lib.gpurar_rans_decompress.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.c_char_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.gpurar_rans_decompress.restype = ctypes.c_int
    _lib = lib
    return _lib


TAMANHO_MIN = 20  # cabeçalho mínimo do blob nativo (n, B, T, K)


def disponivel() -> bool:
    return _carregar() is not None


def motivo_indisponivel() -> str | None:
    _carregar()
    return _erro


def rans_compress(data: bytes, block_bytes: int = 0, ilp: int = 0) -> bytes:
    """Comprime ``data`` (bytes) com o rANS CUDA.

    ``block_bytes`` (B) = 0 usa B automático; ``ilp`` (K) = estados
    intercalados por lane: 0 usa o padrão (4).
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(data)
    cap = 2 * n + (n // 8) + (1 << 16) + 4096
    out = _buffer(cap)
    out_len = ctypes.c_size_t(0)
    rc = lib.gpurar_rans_compress(data, n, out, cap, ctypes.byref(out_len), block_bytes, ilp)
    if rc != 0:
        raise RuntimeError(f"gpurar_rans_compress falhou (código {rc})")
    return ctypes.string_at(out, out_len.value)


def rans_decompress(blob: bytes) -> bytes:
    """Descomprime um blob do ``rans_compress`` nativo."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = int(lib.gpurar_rans_uncompressed_size(blob, len(blob)))
    out = _buffer(max(n, 1))
    n_out = ctypes.c_size_t(0)
    rc = lib.gpurar_rans_decompress(blob, len(blob), out, n, ctypes.byref(n_out))
    if rc != 0:
        raise RuntimeError(f"gpurar_rans_decompress falhou (código {rc})")
    return ctypes.string_at(out, n_out.value)
