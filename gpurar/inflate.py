"""Inflate nativo em CUDA (uma thread por stream Deflate) via ctypes.

Carrega ``native/inflate_native.dll`` (compilada por
``tools/build_inflate_native.ps1``). ``inflate_batch(comps, caps)``
descomprime várias streams Deflate (RFC 1951) de uma vez, em paralelo.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

__all__ = ["disponivel", "motivo_indisponivel", "inflate_batch"]

_DLL = Path(__file__).resolve().parent.parent / "native" / "inflate_native.dll"
_lib = None
_erro: str | None = None
_carregado = False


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
    comp_off = (ctypes.c_uint32 * n)()
    comp_len = (ctypes.c_uint32 * n)()
    out_off = (ctypes.c_uint32 * n)()
    out_cap = (ctypes.c_uint32 * n)()
    written = (ctypes.c_int32 * n)()
    ac = ao = 0
    for i in range(n):
        comp_off[i] = ac
        comp_len[i] = len(comps[i])
        ac += len(comps[i])
        out_off[i] = ao
        out_cap[i] = int(caps[i])
        ao += int(caps[i])
    comp_all = b"".join(comps)
    out_all = ctypes.create_string_buffer(max(ao, 1))
    rc = lib.gpurar_inflate_batch(comp_all, comp_off, comp_len, out_all,
                                  out_off, out_cap, written, n)
    if rc != 0:
        raise RuntimeError(f"gpurar_inflate_batch falhou (código {rc})")
    bruto = ctypes.string_at(out_all, ao)
    saida: list[bytes] = []
    for i in range(n):
        w = int(written[i])
        if w < 0:
            raise ValueError(f"inflate falhou na entrada {i} (código {w})")
        saida.append(bruto[out_off[i] : out_off[i] + w])
    return saida
