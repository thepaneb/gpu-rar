"""LZ77 guloso nativo em CUDA (matching + seleção) via ctypes.

Carrega ``native/lz77_native.dll`` (compilada por
``tools/build_lz77_native.ps1``). Retorna o mesmo formato de
``kernels.lz77_greedy``: (starts, lens, dists) em ordem, como arrays
``numpy.int64``.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

__all__ = ["disponivel", "motivo_indisponivel", "lz77_greedy_cuda", "pareto_cuda"]

_DLL = Path(__file__).resolve().parent.parent / "native" / "lz77_native.dll"
_lib = None
_erro: str | None = None
_carregado = False
_bufs: tuple | None = None
_bufs_n = 0


def _carregar():
    global _lib, _erro, _carregado
    if _carregado:
        return _lib
    _carregado = True
    if not _DLL.exists():
        _erro = f"biblioteca nativa ausente: {_DLL} (rode tools/build_lz77_native.ps1)"
        return None
    try:
        lib = ctypes.CDLL(str(_DLL))
    except OSError as e:
        _erro = f"falha ao carregar {_DLL}: {e}"
        return None
    lib.gpurar_lz77_greedy.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.gpurar_lz77_greedy.restype = ctypes.c_int
    lib.gpurar_lz77_pareto.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.gpurar_lz77_pareto.restype = ctypes.c_int
    _lib = lib
    return lib


def disponivel() -> bool:
    return _carregar() is not None


def motivo_indisponivel() -> str | None:
    _carregar()
    return _erro


def _buffers(n: int):
    global _bufs, _bufs_n
    if n > _bufs_n:
        _bufs = ((ctypes.c_int32 * n)(), (ctypes.c_int32 * n)(), (ctypes.c_int32 * n)())
        _bufs_n = n
    return _bufs


def lz77_greedy_cuda(
    dados: bytes,
    min_len: int = 3,
    max_len: int = 258,
    janela: int = 32768,
    cadeia: int = 4,
    lazy: bool = True,
    max_lazy: int = 0,
    too_far: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LZ77 guloso nativo: retorna (starts, lens, dists) int64 em ordem.

    ``max_lazy`` > 0 desliga o lazy para matches com comprimento >= max_lazy
    (como o zlib); ``too_far`` > 0 descarta matches de comprimento mínimo a
    distância > too_far.
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    if n == 0:
        v = np.zeros(0, dtype=np.int64)
        return v, v.copy(), v.copy()
    bs, bl, bd = _buffers(n)
    count = ctypes.c_int64(0)
    rc = lib.gpurar_lz77_greedy(
        dados, n, int(min_len), int(max_len), int(janela), int(cadeia),
        1 if lazy else 0, int(max_lazy), int(too_far), bs, bl, bd, ctypes.byref(count),
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_lz77_greedy falhou (código {rc})")
    k = int(count.value)
    s = np.ctypeslib.as_array(bs)[:k].astype(np.int64)
    l = np.ctypeslib.as_array(bl)[:k].astype(np.int64)
    d = np.ctypeslib.as_array(bd)[:k].astype(np.int64)
    return s.copy(), l.copy(), d.copy()


def pareto_cuda(
    dados: bytes,
    min_len: int = 3,
    max_len: int = 258,
    janela: int = 32768,
    cadeia: int = 128,
    too_far: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fronteira de Pareto dos matches na GPU (para o parsing ótimo).

    Retorna ``(off, pairs, m)``: ``off`` int32 (m+1) com os deslocamentos por
    posição e ``pairs`` uint32 ``(dist<<16)|len`` (distância crescente,
    comprimento estritamente crescente).
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    m = max(0, n - int(min_len) + 1)
    if n == 0 or m < 2:
        return np.zeros(m + 1 if m > 0 else 0, dtype=np.int32), np.zeros(0, dtype=np.uint32), m
    off = np.empty(m + 1, dtype=np.int32)
    total = ctypes.c_int64(0)
    m_out = ctypes.c_int32(0)
    cap = max(1024, n * 4)
    for _tentativa in range(4):
        pairs = np.empty(cap, dtype=np.uint32)
        rc = lib.gpurar_lz77_pareto(
            dados, n, int(min_len), int(max_len), int(janela), int(cadeia),
            int(too_far), off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pairs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            cap, ctypes.byref(total), ctypes.byref(m_out),
        )
        if rc == 0:
            k = int(total.value)
            return off[: int(m_out.value) + 1].copy(), pairs[:k].copy(), int(m_out.value)
        if rc == 2:
            novo = int(total.value)
            if novo <= cap:
                break
            cap = novo
            continue
        raise RuntimeError(f"gpurar_lz77_pareto falhou (código {rc})")
    raise RuntimeError("gpurar_lz77_pareto: buffer de pares pequeno")
