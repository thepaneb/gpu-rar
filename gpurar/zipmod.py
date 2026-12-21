"""ZIP real: escrita com o Deflate vetorizado (GPU/CPU) e leitura.

- ``escrever_zip(entradas, ...)`` gera um ZIP padrão (método 8 = Deflate, do
  nosso ``gpurar.deflate``; método 0 = STORED quando comprimir não compensa).
- ``ler_zip(blob)`` lê o diretório central direto (com fallback ``zipfile``) e
  aceita os métodos 0 (STORED), 8 (Deflate), 12 (bzip2), 14 (LZMA) e 93
  (Zstandard, via stdlib ``compression.zstd``, pacote ``zstandard`` ou o codec
  nativo 17 do núcleo), validando tamanho e CRC32 de cada entrada.
- ``ler_zip_gpu(blob)`` decodifica as entradas Deflate com o inflate CUDA
  nativo (``gpurar.inflate``, uma thread por entrada -> entradas em paralelo);
  o diretório central ZIP é lido direto em Python (sem ``zipfile``), com
  fallback para ``zipfile`` em ZIP64/multi-disco/formatos incomuns.
"""

from __future__ import annotations

import bz2
import ctypes
import io
import lzma
import os
import struct
import zipfile
import zlib

from . import deflate, inflate
from ._libpath import caminho_nativo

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
    progresso=None,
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
    total_bytes = sum(len(v) for _, v in itens)
    feito = 0
    if progresso is not None:
        progresso(0, total_bytes)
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
        feito += len(dados)
        if progresso is not None:
            progresso(feito, total_bytes)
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


# ---------------------------------------------------------------------------
# Núcleo nativo (fallback para Zstandard em Python sem compression.zstd)
# ---------------------------------------------------------------------------
_CORE_ZSTD = None
_CORE_ZSTD_ERRO: str | None = None


def _carregar_core_zstd():
    global _CORE_ZSTD, _CORE_ZSTD_ERRO
    if _CORE_ZSTD is not None:
        return _CORE_ZSTD
    if _CORE_ZSTD_ERRO is not None:
        return None
    try:
        lib = ctypes.CDLL(str(caminho_nativo("gpurar_core")))
    except Exception as e:  # noqa: BLE001
        _CORE_ZSTD_ERRO = f"núcleo nativo indisponível para Zstd no ZIP: {e}"
        return None
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    lib.gpurar_core_codec_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_descomprimir.restype = ctypes.c_int
    _CORE_ZSTD = lib
    return lib


def _zstd_nativo(comp: bytes, usize: int) -> bytes:
    lib = _carregar_core_zstd()
    if lib is None:
        raise ValueError(_CORE_ZSTD_ERRO or "Zstd indisponível")
    # mini-header (16 B): versao=1, codec=17 (zstd), nivel=0, filtro=0, orig
    payload = bytes([1, 17, 0, 0, 0, 0, 0, 0]) + struct.pack("<Q", usize) + comp
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    rc = lib.gpurar_core_codec_descomprimir(
        17, payload, len(payload), usize, None, None, ctypes.byref(p), ctypes.byref(n)
    )
    if rc != 0:
        ep = lib.gpurar_core_ultimo_erro()
        raise ValueError(ep.decode("utf-8", "replace") if ep else "Zstd falhou")
    dados = ctypes.string_at(p, n.value)
    lib.gpurar_core_free(p)
    return dados


def _zstd_descomprimir(comp: bytes, usize: int) -> bytes:
    try:
        import compression.zstd as _cz  # type: ignore
        return _cz.decompress(comp)
    except ImportError:
        pass
    try:
        import zstandard as _zs  # type: ignore
    except ImportError:
        _zs = None
    if _zs is not None:
        d = _zs.ZstdDecompressor()
        return d.decompress(comp, max_output_size=max(usize, 1))
    return _zstd_nativo(comp, usize)


def _decodificar_metodo(meth: int, comp: bytes, usize: int) -> bytes:
    if meth == 0:
        return comp
    if meth == 8:
        return zlib.decompress(comp, -15)
    if meth == 12:
        return bz2.decompress(comp)
    if meth == 14:
        if len(comp) < 9:
            raise ValueError("entrada ZIP LZMA truncada")
        props_size = struct.unpack_from("<H", comp, 2)[0]
        if props_size < 5 or 4 + props_size > len(comp):
            raise ValueError("propriedades LZMA do ZIP inválidas")
        props = comp[4 : 4 + props_size]
        raw = comp[4 + props_size :]
        # O stream LZMA do ZIP não tem header LZMA-alone; montamos um header
        # com tamanho desconhecido para o decodificador stdlib.
        alone = props + b"\xff" * 8 + raw
        return lzma.decompress(alone, format=lzma.FORMAT_ALONE)
    if meth == 93:
        return _zstd_descomprimir(comp, usize)
    raise ValueError(f"método ZIP não suportado ({meth})")


def _ler_zip_direto(blob: bytes, limite_bytes: int | None = None,
                    progresso=None) -> dict[str, bytes]:
    infos = _entradas_zip_info(blob)
    total = sum(int(e[4]) for e in infos)
    if limite_bytes is not None and total > int(limite_bytes):
        raise ValueError(
            f"limite de extração excedido (zip bomb?): {total} bytes > {int(limite_bytes)}")
    if progresso is not None:
        progresso(0, total)
    saida: dict[str, bytes] = {}
    feito = 0
    for nome, meth, off, csize, usize, flags, crc in infos:
        if flags & 0x0001:
            raise ValueError(f"entrada ZIP criptografada não suportada: {nome!r}")
        comp = blob[off : off + csize]
        if len(comp) != csize:
            raise ValueError(f"entrada {nome!r} truncada")
        dados = _decodificar_metodo(meth, comp, usize)
        if len(dados) != usize:
            raise ValueError(f"entrada {nome!r} decodificou {len(dados)} != {usize}")
        if (zlib.crc32(dados) & 0xFFFFFFFF) != crc:
            raise ValueError(f"CRC32 não confere em {nome!r}")
        saida[nome] = dados
        feito += len(dados)
        if progresso is not None:
            progresso(feito, total)
    return saida


def ler_zip(fonte, limite_bytes: int | None = None, progresso=None) -> dict[str, bytes]:
    """Lê todas as entradas ZIP (métodos 0/8/12/14/93) validando CRC/tamanho."""
    if isinstance(fonte, (bytes, bytearray, memoryview)):
        blob = bytes(fonte)
    elif isinstance(fonte, (str, os.PathLike)):
        blob = open(fonte, "rb").read()
    elif hasattr(fonte, "read"):
        blob = fonte.read()
    else:
        raise TypeError("fonte ZIP inválida")
    return _ler_zip_direto(blob, limite_bytes=limite_bytes, progresso=progresso)


# ---------------------------------------------------------------------------
# Diretório central (parser direto + fallback zipfile)
# ---------------------------------------------------------------------------
_STRUCT_CENTRAL = struct.Struct("<IHHHHHHIIIHHHHHII")
_UNPACK_HH = struct.Struct("<HH")
_EOCD_MIN = 22


def _entradas_zip_info_zipfile(blob: bytes):
    """Implementação de referência via ``zipfile`` (fallback)."""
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
                             info.compress_size, info.file_size,
                             info.flag_bits, info.CRC))
    return entradas


def _entradas_zip_info_rapido(blob: bytes):
    """Lê o diretório central direto (sem ``zipfile``)."""
    nbytes = len(blob)
    if nbytes < _EOCD_MIN:
        raise ValueError("ZIP curto")
    ini = max(0, nbytes - _EOCD_MIN - 0xFFFF)
    fim_busca = nbytes
    pos = -1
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
     _clen) = struct.unpack_from("<IHHHHHIIH", blob, pos)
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
        (sig, _vm, _vn, flags, meth, _t, _d, crc, csize, usize,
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
        entradas.append((nome, meth, data_off, csize, usize, flags, crc))
    if p != pos:
        raise ValueError("sobra no diretório central")
    return entradas


def _entradas_zip_info(blob: bytes):
    try:
        return _entradas_zip_info_rapido(blob)
    except (ValueError, struct.error, IndexError):
        return _entradas_zip_info_zipfile(blob)


def _entradas_zip_rapido(blob: bytes):
    return [e[:5] for e in _entradas_zip_info_rapido(blob)]


def _entradas_zip_zipfile(blob: bytes):
    return [e[:5] for e in _entradas_zip_info_zipfile(blob)]


def _entradas_zip(blob: bytes):
    """Lista (nome, metodo, offset_dados, comp_size, file_size)."""
    try:
        return _entradas_zip_rapido(blob)
    except (ValueError, struct.error, IndexError):
        return _entradas_zip_zipfile(blob)


def ler_zip_gpu(blob: bytes, limite_bytes: int | None = None,
                progresso=None) -> dict[str, bytes]:
    """Decodifica o ZIP com o inflate CUDA (Deflate em paralelo) + extras.

    Métodos 12/14/93 são decodificados pelos codecs Python/nativos e também
    validam tamanho e CRC32.
    """
    infos = _entradas_zip_info(blob)
    total = sum(int(e[4]) for e in infos)
    if limite_bytes is not None and total > int(limite_bytes):
        raise ValueError(
            f"limite de extração excedido (zip bomb?): {total} bytes > {int(limite_bytes)}")
    if progresso is not None:
        progresso(0, total)
    done = 0
    saida: dict[str, bytes] = {}
    idx_def: list[int] = []
    offs: list[int] = []
    lens: list[int] = []
    caps: list[int] = []
    for i, (nome, meth, off, csize, usize, flags, crc) in enumerate(infos):
        if flags & 0x0001:
            raise ValueError(f"entrada ZIP criptografada não suportada: {nome!r}")
        if meth == 8:
            idx_def.append(i)
            offs.append(off)
            lens.append(csize)
            caps.append(usize)
        elif meth in (0, 12, 14, 93):
            comp = blob[off : off + csize]
            dados = _decodificar_metodo(meth, comp, usize)
            if len(dados) != usize:
                raise ValueError(f"entrada {nome!r} decodificou {len(dados)} != {usize}")
            if (zlib.crc32(dados) & 0xFFFFFFFF) != crc:
                raise ValueError(f"CRC32 não confere em {nome!r}")
            saida[nome] = dados
            done += len(dados)
            if progresso is not None:
                progresso(done, total)
        else:
            raise ValueError(f"método ZIP não suportado ({meth}) em {nome!r}")
    if offs:
        decod = inflate.inflate_batch_blob(blob, offs, lens, caps)
        for i, dados in zip(idx_def, decod):
            nome, _meth, _off, _cs, usize, _flags, crc = infos[i]
            if len(dados) != usize:
                raise ValueError(f"entrada {nome!r} decodificou {len(dados)} != {usize}")
            if (zlib.crc32(dados) & 0xFFFFFFFF) != crc:
                raise ValueError(f"CRC32 não confere em {nome!r}")
            saida[nome] = dados
            done += len(dados)
            if progresso is not None:
                progresso(done, total)
    return saida
