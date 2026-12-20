"""LZ77 guloso nativo em CPU (C++) via ctypes.

Carrega ``native/lz77_cpu.dll`` (compilada por ``tools/build_lz77_cpu.ps1``).
Mesmo algoritmo e mesma API do kernel CUDA (``gpurar/lz77.py``): retorna
(starts, lens, dists) em ordem, como arrays ``numpy.int64``.
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

__all__ = [
    "disponivel",
    "motivo_indisponivel",
    "lz77_greedy_cpu",
    "lz77_opt_cpu",
    "dp_pareto_cpu",
]

_DLL = Path(__file__).resolve().parent.parent / "native" / "lz77_cpu.dll"
_lib = None
_erro: str | None = None
_carregado = False
_tls = threading.local()


def _carregar():
    global _lib, _erro, _carregado
    if _carregado:
        return _lib
    _carregado = True
    if not _DLL.exists():
        _erro = f"biblioteca nativa ausente: {_DLL} (rode tools/build_lz77_cpu.ps1)"
        return None
    try:
        lib = ctypes.CDLL(str(_DLL))
    except OSError as e:
        _erro = f"falha ao carregar {_DLL}: {e}"
        return None
    lib.gpurar_lz77_greedy_cpu.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.gpurar_lz77_greedy_cpu.restype = ctypes.c_int
    lib.gpurar_lz77_opt_cpu.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.gpurar_lz77_opt_cpu.restype = ctypes.c_int
    lib.gpurar_dp_pareto_cpu.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.gpurar_dp_pareto_cpu.restype = ctypes.c_int
    _lib = lib
    return lib


def disponivel() -> bool:
    return _carregar() is not None


def motivo_indisponivel() -> str | None:
    _carregar()
    return _erro


def _buffers(n: int):
    bufs = getattr(_tls, "bufs", None)
    if bufs is None or n > getattr(_tls, "n", 0):
        bufs = ((ctypes.c_int32 * n)(), (ctypes.c_int32 * n)(), (ctypes.c_int32 * n)())
        _tls.bufs = bufs
        _tls.n = n
    return bufs


def lz77_greedy_cpu(
    dados: bytes,
    min_len: int = 3,
    max_len: int = 258,
    janela: int = 32768,
    cadeia: int = 4,
    lazy: bool = True,
    max_lazy: int = 0,
    too_far: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LZ77 guloso nativo em CPU: retorna (starts, lens, dists) int64."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    if n == 0:
        v = np.zeros(0, dtype=np.int64)
        return v, v.copy(), v.copy()
    bs, bl, bd = _buffers(n)
    count = ctypes.c_int64(0)
    rc = lib.gpurar_lz77_greedy_cpu(
        dados, n, int(min_len), int(max_len), int(janela), int(cadeia),
        1 if lazy else 0, int(max_lazy), int(too_far), bs, bl, bd, ctypes.byref(count),
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_lz77_greedy_cpu falhou (código {rc})")
    k = int(count.value)
    s = np.ctypeslib.as_array(bs)[:k].astype(np.int64)
    l = np.ctypeslib.as_array(bl)[:k].astype(np.int64)
    d = np.ctypeslib.as_array(bd)[:k].astype(np.int64)
    return s.copy(), l.copy(), d.copy()


def lz77_opt_cpu(
    dados: bytes,
    min_len: int = 3,
    max_len: int = 258,
    janela: int = 32768,
    cadeia: int = 128,
    too_far: int = 0,
    iteracoes: int = 3,
    podar: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Parsing ótimo (DP com custos de Huffman) em CPU nativa.

    ``podar``: 0 considera todos os comprimentos de 3..Lmax (exato); k > 0
    considera apenas os k maiores comprimentos de cada segmento da fronteira.
    Retorna (starts, lens, dists) int64 em ordem e o total estimado de bits
    dos tokens (literais + matches + EOB) do melhor parse encontrado.
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    if n == 0:
        v = np.zeros(0, dtype=np.int64)
        return v, v.copy(), v.copy(), 0
    bs, bl, bd = _buffers(n)
    count = ctypes.c_int64(0)
    bits = ctypes.c_int64(0)
    rc = lib.gpurar_lz77_opt_cpu(
        dados, n, int(min_len), int(max_len), int(janela), int(cadeia),
        int(too_far), int(iteracoes), int(podar), bs, bl, bd,
        ctypes.byref(count), ctypes.byref(bits),
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_lz77_opt_cpu falhou (código {rc})")
    k = int(count.value)
    s = np.ctypeslib.as_array(bs)[:k].astype(np.int64)
    l = np.ctypeslib.as_array(bl)[:k].astype(np.int64)
    d = np.ctypeslib.as_array(bd)[:k].astype(np.int64)
    return s.copy(), l.copy(), d.copy(), int(bits.value)


def dp_pareto_cpu(
    dados: bytes,
    off: np.ndarray,
    pairs: np.ndarray,
    min_len: int = 3,
    max_len: int = 258,
    iteracoes: int = 3,
    podar: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Parsing ótimo (DP em CPU nativa) a partir da fronteira de Pareto
    produzida na GPU (``lz77.pareto_cuda``). Retorna (starts, lens, dists, bits)."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    m = n - int(min_len) + 1
    if n == 0 or m < 2:
        v = np.zeros(0, dtype=np.int64)
        return v, v.copy(), v.copy(), 0
    if off.size < m + 1:
        raise ValueError(f"off precisa de {m + 1} entradas, tem {off.size}")
    off_a = np.ascontiguousarray(off[: m + 1], dtype=np.int32)
    if pairs.size == 0:
        pairs_a = np.zeros(1, dtype=np.uint32)
    else:
        pairs_a = np.ascontiguousarray(pairs, dtype=np.uint32)
    bs, bl, bd = _buffers(n)
    count = ctypes.c_int64(0)
    bits = ctypes.c_int64(0)
    rc = lib.gpurar_dp_pareto_cpu(
        dados, n,
        off_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), int(m),
        pairs_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        int(min_len), int(max_len), int(iteracoes), int(podar),
        bs, bl, bd, ctypes.byref(count), ctypes.byref(bits),
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_dp_pareto_cpu falhou (código {rc})")
    k = int(count.value)
    s = np.ctypeslib.as_array(bs)[:k].astype(np.int64)
    l = np.ctypeslib.as_array(bl)[:k].astype(np.int64)
    d = np.ctypeslib.as_array(bd)[:k].astype(np.int64)
    return s.copy(), l.copy(), d.copy(), int(bits.value)
