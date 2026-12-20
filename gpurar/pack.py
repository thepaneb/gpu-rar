"""Montagem de tokens e bit-packing do Deflate em CUDA (via ctypes).

Carrega ``native/deflate_pack.dll`` (compilada por
``tools/build_deflate_pack.ps1``). Duas etapas por bloco:

- :func:`tokens_begin`: recebe a entrada (bytes) e os matches do LZ77
  (arrays int32) e devolve histogramas de símbolos litlen/distância, bits
  extras de comprimento/distância e o nº de tokens. Guarda os arrays de
  tokens no device para a etapa seguinte.
- :func:`pack_block`: recebe o cabeçalho (valores/bits) e as tabelas Huffman
  (comprimentos e códigos invertidos, 288/32 entradas) e devolve os bits
  empacotados em palavras de 32 bits (``numpy.uint32``) e o total de bits.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

__all__ = [
    "disponivel",
    "motivo_indisponivel",
    "tokens_begin",
    "pack_block",
]

_DLL = Path(__file__).resolve().parent.parent / "native" / "deflate_pack.dll"
_lib = None
_erro: str | None = None
_carregado = False


def _carregar():
    global _lib, _erro, _carregado
    if _carregado:
        return _lib
    _carregado = True
    if not _DLL.exists():
        _erro = f"biblioteca nativa ausente: {_DLL} (rode tools/build_deflate_pack.ps1)"
        return None
    try:
        lib = ctypes.CDLL(str(_DLL))
    except OSError as e:
        _erro = f"falha ao carregar {_DLL}: {e}"
        return None
    lib.gpurar_tokens_begin.argtypes = [
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.gpurar_tokens_begin.restype = ctypes.c_int
    lib.gpurar_pack_block.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.gpurar_pack_block.restype = ctypes.c_int
    _lib = lib
    return lib


def disponivel() -> bool:
    return _carregar() is not None


def motivo_indisponivel() -> str | None:
    _carregar()
    return _erro


def _p_i32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _p_u16(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _p_u32(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def tokens_begin(
    dados: bytes,
    starts: np.ndarray,
    lens: np.ndarray,
    dists: np.ndarray,
) -> tuple[list[int], list[int], int, int, int]:
    """Gera tokens no device a partir dos matches; retorna
    (counts_ll[286], counts_d[30], extra_len, extra_dist, n_tokens)."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(dados)
    counts_ll = np.zeros(286, dtype=np.int32)
    counts_d = np.zeros(30, dtype=np.int32)
    extra_len = ctypes.c_int64(0)
    extra_dist = ctypes.c_int64(0)
    ntok = ctypes.c_int32(0)
    s = np.ascontiguousarray(starts, dtype=np.int32)
    l = np.ascontiguousarray(lens, dtype=np.int32)
    d = np.ascontiguousarray(dists, dtype=np.int32)
    rc = lib.gpurar_tokens_begin(
        dados, n,
        _p_i32(s), _p_i32(l), _p_i32(d), int(s.size),
        _p_i32(counts_ll), _p_i32(counts_d),
        ctypes.byref(extra_len), ctypes.byref(extra_dist), ctypes.byref(ntok),
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_tokens_begin falhou (código {rc})")
    return (counts_ll.tolist(), counts_d.tolist(),
            int(extra_len.value), int(extra_dist.value), int(ntok.value))


def _tabela(a, tamanho: int, dtype) -> np.ndarray:
    arr = np.zeros(tamanho, dtype=dtype)
    v = np.asarray(a, dtype=dtype).ravel()
    arr[: min(v.size, tamanho)] = v[:tamanho]
    return np.ascontiguousarray(arr)


def pack_block(
    hdr_vals: np.ndarray,
    hdr_bits: np.ndarray,
    ll_len: np.ndarray,
    ll_rev: np.ndarray,
    d_len: np.ndarray,
    d_rev: np.ndarray,
    cap_words: int,
) -> tuple[int, np.ndarray]:
    """Empacota cabeçalho + tokens + EOB; retorna (total_bits, words uint32)."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    hv = np.ascontiguousarray(hdr_vals, dtype=np.int32)
    hb = np.ascontiguousarray(hdr_bits, dtype=np.int32)
    ll_len_a = _tabela(ll_len, 288, np.uint16)
    ll_rev_a = _tabela(ll_rev, 288, np.uint16)
    d_len_a = _tabela(d_len, 32, np.uint16)
    d_rev_a = _tabela(d_rev, 32, np.uint16)
    total = ctypes.c_int64(0)
    nw = ctypes.c_int32(0)
    cap = max(1, int(cap_words))
    words = np.zeros(cap, dtype=np.uint32)
    p_hv = _p_i32(hv) if hv.size else ctypes.POINTER(ctypes.c_int32)()
    p_hb = _p_i32(hb) if hb.size else ctypes.POINTER(ctypes.c_int32)()
    for _tentativa in range(2):
        rc = lib.gpurar_pack_block(
            p_hv, p_hb, int(hv.size),
            _p_u16(ll_len_a), _p_u16(ll_rev_a), _p_u16(d_len_a), _p_u16(d_rev_a),
            _p_u32(words), cap,
            ctypes.byref(total), ctypes.byref(nw),
        )
        if rc == 0:
            k = int(nw.value)
            return int(total.value), words[:k].copy()
        if rc == 2:
            novo = max(int(nw.value), cap + 1)
            if novo <= cap:
                break
            cap = novo
            words = np.zeros(cap, dtype=np.uint32)
            continue
        raise RuntimeError(f"gpurar_pack_block falhou (código {rc})")
    raise RuntimeError("gpurar_pack_block: buffer de saída pequeno")
