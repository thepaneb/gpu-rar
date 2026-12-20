"""ZIP real: escrita com o Deflate vetorizado (GPU/CPU) e leitura.

- ``escrever_zip(entradas, ...)`` gera um ZIP padrão (método 8 = Deflate, do
  nosso ``gpurar.deflate``; método 0 = STORED quando comprimir não compensa).
- ``ler_zip(blob)`` usa o ``zipfile`` (referência CPU/zlib).
- ``ler_zip_gpu(blob)`` decodifica as entradas Deflate com o inflate CUDA
  nativo (``gpurar.inflate``, uma thread por entrada -> entradas em paralelo);
  o diretório central ZIP é lido direto em Python (sem ``zipfile``), com
  fallback para ``zipfile`` em ZIP64/multi-disco/formatos incomuns.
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
    **opcoes_deflate,
) -> bytes:
    """Escreve um ZIP padrão com as entradas dadas (dict nome->bytes ou lista).

    ``metodo``: "auto" (Deflate, ou STORED se não compensar), "deflate" (força
    o método 8) ou "stored" (força o método 0). ``opcoes_deflate`` extras
    (ex.: parsing="otimo", podar, iteracoes, workers) são repassadas a
    ``deflate.comprimir_deflate``.
    Retorna o bytes do ZIP; grava em ``caminho`` se fornecido.
    """
    if metodo not in ("auto", "deflate", "stored"):
        raise ValueError('metodo deve ser "auto", "deflate" ou "stored"')
    itens = list(entradas.items()) if isinstance(entradas, dict) else list(entradas)
    local = bytearray()
    central = bytearray()
    for nome, dados in itens:
        nb = nome.encode("utf-8")
        crc = zlib.crc32(dados) & 0xFFFFFFFF
        if metodo == "stored":
            meth, payload = 0, dados
        else:
            comp = deflate.comprimir_deflate(dados, device=device, chunk_size=chunk_size,
                                             **opcoes_deflate)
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


def _entradas_zip_zipfile(blob: bytes):
    """Implementação de referência via ``zipfile`` (fallback e testes)."""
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


_STRUCT_CENTRAL = struct.Struct("<IHHHHHHIIIHHHHHII")
_UNPACK_HH = struct.Struct("<HH")
_EOCD_MIN = 22


def _entradas_zip_rapido(blob: bytes):
    """Lê o diretório central direto (sem ``zipfile``); fallback em ZIP exótico."""
    nbytes = len(blob)
    if nbytes < _EOCD_MIN:
        raise ValueError("ZIP curto")
    ini = max(0, nbytes - _EOCD_MIN - 0xFFFF)
    fim_busca = nbytes
    pos = -1
    clen = 0
    while True:
        pos = blob.rfind(b"PK\x05\x06", ini, fim_busca)
        if pos < 0:
            raise ValueError("EOCD não encontrado")
        if pos + _EOCD_MIN <= nbytes:
            clen = struct.unpack_from("<H", blob, pos + 20)[0]
            if pos + _EOCD_MIN + clen == nbytes:
                break
        fim_busca = pos
    (_sig, disk, cd_disk, n_disk, n_total, cd_size, cd_off,
     _clen) = struct.unpack_from("<IHHHHIIH", blob, pos)
    if disk != 0 or cd_disk != 0 or n_disk != n_total:
        raise ValueError("ZIP multi-disco")
    if n_total == 0xFFFF or cd_size == 0xFFFFFFFF or cd_off == 0xFFFFFFFF:
        raise ValueError("ZIP64")
    if cd_off + cd_size != pos:
        raise ValueError("diretório central com deslocamento inesperado")
    entradas = []
    p = cd_off
    unpack_c = _STRUCT_CENTRAL.unpack_from
    unpack_h = _UNPACK_HH.unpack_from
    startswith = blob.startswith
    sig_local = b"PK\x03\x04"
    for _ in range(n_total):
        if p + 46 > pos:
            raise ValueError("entrada central truncada")
        (sig, _vm, _vn, flags, meth, _t, _d, _crc, csize, usize,
         nlen, elen, clen, _disk, _iattr, _eattr,
         ho) = unpack_c(blob, p)
        if sig != _SIG_CENTRAL:
            raise ValueError("assinatura central inválida")
        if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or ho == 0xFFFFFFFF:
            raise ValueError("ZIP64")
        p += 46
        nome_b = blob[p : p + nlen]
        p += nlen + elen + clen
        if p > pos:
            raise ValueError("entrada central truncada")
        if flags & 0x0800:
            nome = nome_b.decode("utf-8")
        else:
            nome = nome_b.decode("cp437")
        if nome.endswith("/"):
            continue
        if ho + 30 > nbytes or not startswith(sig_local, ho):
            raise ValueError("cabeçalho local inválido")
        lnlen, lelen = unpack_h(blob, ho + 26)
        data_off = ho + 30 + lnlen + lelen
        if data_off + csize > nbytes:
            raise ValueError("dados fora do arquivo")
        entradas.append((nome, meth, data_off, csize, usize))
    if p != pos:
        raise ValueError("sobra no diretório central")
    return entradas


def _entradas_zip(blob: bytes):
    """Lista (nome, metodo, offset_dados, comp_size, file_size)."""
    try:
        return _entradas_zip_rapido(blob)
    except (ValueError, struct.error, IndexError):
        return _entradas_zip_zipfile(blob)


def ler_zip_gpu(blob: bytes) -> dict[str, bytes]:
    """Decodifica o ZIP com o inflate CUDA (todas as entradas Deflate em paralelo).

    As streams Deflate são passadas ao DLL com offsets dentro do próprio ZIP
    (sem fatiar/concatenar os dados comprimidos em Python).
    """
    entradas = _entradas_zip(blob)
    saida: dict[str, bytes] = {}
    idx_def: list[int] = []
    offs: list[int] = []
    lens: list[int] = []
    caps: list[int] = []
    for i, (nome, meth, off, csize, usize) in enumerate(entradas):
        if meth == 8:
            idx_def.append(i)
            offs.append(off)
            lens.append(csize)
            caps.append(usize)
        elif meth == 0:
            saida[nome] = blob[off : off + csize]
        else:
            raise ValueError(f"método ZIP não suportado ({meth}) em {nome!r}")
    if offs:
        decod = inflate.inflate_batch_blob(blob, offs, lens, caps)
        for i, dados in zip(idx_def, decod):
            nome, _meth, _off, _cs, usize = entradas[i]
            if len(dados) != usize:
                raise ValueError(f"entrada {nome!r} decodificou {len(dados)} != {usize}")
            saida[nome] = dados
    return saida
