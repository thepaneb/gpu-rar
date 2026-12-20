"""ZIP real: escrita com o Deflate vetorizado (GPU/CPU) e leitura.

- ``escrever_zip(entradas, ...)`` gera um ZIP padrão (método 8 = Deflate, do
  nosso ``gpurar.deflate``; método 0 = STORED quando comprimir não compensa).
- ``ler_zip(blob)`` usa o ``zipfile`` (referência CPU/zlib).
- ``ler_zip_gpu(blob)`` decodifica as entradas Deflate com o inflate CUDA
  nativo (``gpurar.inflate``, uma thread por entrada -> entradas em paralelo).
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib

from . import deflate, inflate

__all__ = ["escrever_zip", "ler_zip", "ler_zip_gpu"]

_SIG_LOCAL = 0x04034B50
_SIG_CENTRAL = 0x02014B50
_SIG_EOCD = 0x06054B50
_DOS_TIME = 0
_DOS_DATE = ((2026 - 1980) << 9) | (12 << 5) | 20


def escrever_zip(
    entradas: dict[str, bytes] | list[tuple[str, bytes]],
    caminho=None,
    device: str = "cpu",
    chunk_size: int = 1 << 18,
    metodo: str = "auto",
) -> bytes:
    """Escreve um ZIP padrão com as entradas dadas (dict nome->bytes ou lista).

    ``metodo``: "auto" (Deflate, ou STORED se não compensar), "deflate" (força
    o método 8) ou "stored" (força o método 0).
    Retorna o bytes do ZIP; grava em ``caminho`` se fornecido.
    """
    itens = list(entradas.items()) if isinstance(entradas, dict) else list(entradas)
    local = bytearray()
    central = bytearray()
    for nome, dados in itens:
        nb = nome.encode("utf-8")
        crc = zlib.crc32(dados) & 0xFFFFFFFF
        if metodo == "stored":
            meth, payload = 0, dados
        else:
            comp = deflate.comprimir_deflate(dados, device=device, chunk_size=chunk_size)
            if metodo == "auto" and len(comp) >= len(dados):
                meth, payload = 0, dados
            else:
                meth, payload = 8, comp
        flags = 0x0800  # nomes em UTF-8
        off = len(local)
        local += struct.pack(
            "<IHHHHHIIIHH", _SIG_LOCAL, 20, flags, meth, _DOS_TIME, _DOS_DATE,
            crc, len(payload), len(dados), len(nb), 0,
        )
        local += nb + payload
        central += struct.pack(
            "<IHHHHHHIIIHHHHHII", _SIG_CENTRAL, 20, 20, flags, meth, _DOS_TIME, _DOS_DATE,
            crc, len(payload), len(dados), len(nb), 0, 0, 0, 0, 0,
            off,
        )
        central += nb
    cd_off = len(local)
    cd_size = len(central)
    eocd = struct.pack(
        "<IHHHHIIH", _SIG_EOCD, 0, 0, len(itens), len(itens), cd_size, cd_off, 0
    )
    blob = bytes(local) + bytes(central) + eocd
    if caminho is not None:
        with open(caminho, "wb") as f:
            f.write(blob)
    return blob


def ler_zip(fonte) -> dict[str, bytes]:
    """Lê todas as entradas com o ``zipfile``/zlib da CPU (referência)."""
    bio = io.BytesIO(fonte) if isinstance(fonte, (bytes, bytearray)) else fonte
    out: dict[str, bytes] = {}
    with zipfile.ZipFile(bio) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            out[info.filename] = zf.read(info.filename)
    return out


def _entradas_zip(blob: bytes):
    """Lista (nome, metodo, offset_dados, comp_size, file_size) via zipfile."""
    entradas = []
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            ho = info.header_offset
            if blob[ho : ho + 4] != b"PK\x03\x04":
                raise ValueError(f"cabeçalho local inválido em {info.filename!r}")
            nlen, elen = struct.unpack_from("<HH", blob, ho + 26)
            data_off = ho + 30 + nlen + elen
            entradas.append((info.filename, info.compress_type, data_off,
                             info.compress_size, info.file_size))
    return entradas


def ler_zip_gpu(blob: bytes) -> dict[str, bytes]:
    """Decodifica o ZIP com o inflate CUDA (todas as entradas Deflate em paralelo)."""
    entradas = _entradas_zip(blob)
    comps: list[bytes] = []
    caps: list[int] = []
    idx_def: list[int] = []
    saida: dict[str, bytes] = {}
    for i, (nome, meth, off, csize, usize) in enumerate(entradas):
        if meth == 8:
            idx_def.append(i)
            comps.append(blob[off : off + csize])
            caps.append(usize)
        elif meth == 0:
            saida[nome] = blob[off : off + csize]
        else:
            raise ValueError(f"método ZIP não suportado ({meth}) em {nome!r}")
    if comps:
        decod = inflate.inflate_batch(comps, caps)
        for i, dados in zip(idx_def, decod):
            nome, _meth, _off, _cs, usize = entradas[i]
            if len(dados) != usize:
                raise ValueError(f"entrada {nome!r} decodificou {len(dados)} != {usize}")
            saida[nome] = dados
    return saida
