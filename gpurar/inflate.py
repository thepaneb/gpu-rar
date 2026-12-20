"""Inflate nativo em CUDA (uma thread por stream Deflate) via ctypes.

Carrega ``native/inflate_native.dll`` (compilada por
``tools/build_inflate_native.ps1``). ``inflate_batch(comps, caps)``
descomprime várias streams Deflate (RFC 1951) de uma vez, em paralelo.
"""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np

__all__ = ["disponivel", "motivo_indisponivel", "inflate_batch", "inflate_batch_blob"]

_DLL = Path(__file__).resolve().parent.parent / "native" / "inflate_native.dll"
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
        _erro = f"biblioteca nativa ausente: {_DLL} (rode tools/build_inflate_native.ps1)"
        return None
    try:
        lib = ctypes.CDLL(str(_DLL))
    except OSError as e:
        _erro = f"falha ao carregar {_DLL}: {e}"
        return None
    lib.gpurar_inflate_batch.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
    ]
    lib.gpurar_inflate_batch.restype = ctypes.c_int
    _lib = lib
    return lib


def disponivel() -> bool:
    return _carregar() is not None


def motivo_indisponivel() -> str | None:
    _carregar()
    return _erro


def _buffer(ao: int):
    """Buffer de saída reutilizável por thread (cresce sob demanda)."""
    cap = getattr(_tls, "cap", 0)
    if ao > cap:
        tamanho = max(ao, cap * 2 if cap else 0, 1)
        buf = ctypes.create_string_buffer(tamanho)
        _tls.buf = buf
        _tls.mv = memoryview(buf)
        _tls.cap = tamanho
    return _tls.buf, _tls.mv


def _inflate_arrays(comp_all, coff, clen, cap) -> list[bytes]:
    """Chama o DLL com arrays numpy já prontos (o buffer de saída é reutilizado)."""
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = int(clen.size)
    ooff = np.empty(n + 1, dtype=np.uint32)
    ooff[0] = 0
    np.cumsum(cap, dtype=np.uint32, out=ooff[1:])
    ao = int(ooff[-1])
    written = np.empty(n, dtype=np.int32)
    out_buf, mv = _buffer(ao)
    rc = lib.gpurar_inflate_batch(
        comp_all,
        coff.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        clen.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_buf,
        ooff.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        cap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        written.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        n,
    )
    if rc != 0:
        raise RuntimeError(f"gpurar_inflate_batch falhou (código {rc})")
    wr = written.tolist()
    mn = min(wr)
    if mn < 0:
        i = wr.index(mn)
        raise ValueError(f"inflate falhou na entrada {i} (código {wr[i]})")
    offs = ooff[:-1].tolist()
    return [bytes(mv[o : o + w]) for o, w in zip(offs, wr)]


def inflate_batch(comps: list[bytes], caps: list[int]) -> list[bytes]:
    """Inflate de várias streams Deflate em paralelo (1 thread CUDA por stream).

    ``caps[i]`` é a capacidade de saída (ex.: tamanho descomprimido esperado).
    Retorna a lista de bytes decodificados (até ``caps[i]``).
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(comps)
    if n == 0:
        return []
    if len(caps) != n:
        raise ValueError("comps e caps devem ter o mesmo tamanho")
    # arrays numpy (offsets exclusivos por cumsum) em vez de laço Python
    clen = np.fromiter((len(c) for c in comps), dtype=np.uint32, count=n)
    cap = np.asarray(caps, dtype=np.uint32)
    coff = np.empty(n + 1, dtype=np.uint32)
    coff[0] = 0
    np.cumsum(clen, dtype=np.uint32, out=coff[1:])
    comp_all = b"".join(comps)
    return _inflate_arrays(comp_all, coff, clen, cap)


def inflate_batch_blob(blob: bytes, offsets, lengths, caps) -> list[bytes]:
    """Inflate de streams Deflate que vivem em ``blob`` nas posições dadas.

    ``offsets[i]``/``lengths[i]`` são o offset absoluto e o tamanho comprimido
    da stream i dentro de ``blob`` (ex.: entradas de um ZIP); evita fatiar e
    concatenar os dados comprimidos (o prefixo ``blob[:max(off+len)]`` vai
    direto para a GPU).
    """
    lib = _carregar()
    if lib is None:
        raise RuntimeError(_erro)
    n = len(caps)
    if len(offsets) != n or len(lengths) != n:
        raise ValueError("offsets, lengths e caps devem ter o mesmo tamanho")
    if n == 0:
        return []
    coff = np.ascontiguousarray(offsets, dtype=np.uint32)
    clen = np.ascontiguousarray(lengths, dtype=np.uint32)
    cap = np.ascontiguousarray(caps, dtype=np.uint32)
    return _inflate_arrays(bytes(blob), coff, clen, cap)
