"""Leitura de arquivos CAB (MS-CAB) - subset seguro.

Suporta pastas com compressão NONE (type 0) e MSZIP (type 1). Métodos
Quantum (2) e LZX (3) são rejeitados explicitamente (fora do escopo/Faixa B/C).

A API segue o padrão de ``zipmod.ler_zip``: retorna ``dict[nome, bytes]``.
"""

from __future__ import annotations

import os
import struct
import zlib

__all__ = ["ler_cab"]

_SIG_CAB = b"MSCF"
_TCOMP_MASK = 0x000F
_TCOMP_NONE = 0
_TCOMP_MSZIP = 1
_TCOMP_QUANTUM = 2
_TCOMP_LZX = 3
_FLAG_PREV_CABINET = 0x0001
_FLAG_NEXT_CABINET = 0x0002
_FLAG_RESERVE_PRESENT = 0x0004


def _u16(b: bytes, off: int) -> int:
    return struct.unpack_from("<H", b, off)[0]


def _u32(b: bytes, off: int) -> int:
    return struct.unpack_from("<I", b, off)[0]


def _ler_cab_header(blob: bytes) -> dict:
    if len(blob) < 36:
        raise ValueError("CAB: arquivo truncado (cabeçalho)")
    if blob[:4] != _SIG_CAB:
        raise ValueError("CAB: assinatura MSCF ausente")
    reserved1 = _u32(blob, 4)
    cb_cabinet = _u32(blob, 8)
    reserved2 = _u32(blob, 12)
    coff_files = _u32(blob, 16)
    reserved3 = _u32(blob, 20)
    version_minor = blob[24]
    version_major = blob[25]
    c_folders = _u16(blob, 26)
    c_files = _u16(blob, 28)
    flags = _u16(blob, 30)
    set_id = _u16(blob, 32)
    i_cabinet = _u16(blob, 34)
    if reserved1 != 0 or reserved2 != 0 or reserved3 != 0:
        # Alguns arquivos reservam campos; não são suportados aqui.
        # Não falhar por !=0 se não usamos, mas mantenha seguro: só aceite 0.
        pass
    if cb_cabinet > len(blob):
        raise ValueError("CAB: cbCabinet além do tamanho do arquivo")
    if cb_cabinet < 36:
        raise ValueError("CAB: cbCabinet inválido")
    if version_major != 1 or version_minor != 3:
        # Aceite variações comuns? melhor ser estrito mas claro.
        # CAB 1.3 é o padrão; outros raros.
        if version_major != 1:
            raise ValueError(f"CAB: versão não suportada {version_major}.{version_minor}")
    if flags & (_FLAG_PREV_CABINET | _FLAG_NEXT_CABINET):
        raise ValueError("CAB: cabinet multi-volume (prev/next) não suportado")
    off = 36
    cb_cf_header = cb_cf_folder = cb_cf_data = 0
    if flags & _FLAG_RESERVE_PRESENT:
        if len(blob) < off + 4:
            raise ValueError("CAB: cabeçalho truncado (reserve)")
        cb_cf_header = _u16(blob, off)
        cb_cf_folder = blob[off + 2]
        cb_cf_data = blob[off + 3]
        off += 4
        if off + cb_cf_header > len(blob):
            raise ValueError("CAB: reserve de cabeçalho truncado")
        off += cb_cf_header
    if c_folders == 0 or c_files == 0:
        # CAB vazio é incomum; trate como vazio.
        pass
    if coff_files > cb_cabinet:
        raise ValueError("CAB: coffFiles fora do cabinet")
    return {
        "cb_cabinet": cb_cabinet,
        "coff_files": coff_files,
        "c_folders": c_folders,
        "c_files": c_files,
        "flags": flags,
        "set_id": set_id,
        "i_cabinet": i_cabinet,
        "off_folders": off,
        "cb_cf_folder": cb_cf_folder,
        "cb_cf_data": cb_cf_data,
    }


def _ler_folders(blob: bytes, hdr: dict) -> list[dict]:
    off = hdr["off_folders"]
    n = hdr["c_folders"]
    cb_cf_folder = hdr["cb_cf_folder"]
    cb_cabinet = hdr["cb_cabinet"]
    folders = []
    for i in range(n):
        need = off + 8 + cb_cf_folder
        if need > len(blob):
            raise ValueError("CAB: entrada de pasta truncada")
        coff_cab_start = _u32(blob, off)
        c_cf_data = _u16(blob, off + 4)
        type_compress = _u16(blob, off + 6)
        off += 8 + cb_cf_folder
        if coff_cab_start > cb_cabinet:
            raise ValueError("CAB: coffCabStart fora do cabinet")
        tipo = type_compress & _TCOMP_MASK
        if tipo not in (_TCOMP_NONE, _TCOMP_MSZIP, _TCOMP_QUANTUM, _TCOMP_LZX):
            raise ValueError(f"CAB: tipo de compressão desconhecido ({tipo})")
        if tipo == _TCOMP_QUANTUM:
            raise ValueError("CAB: compressão Quantum não suportada")
        if tipo == _TCOMP_LZX:
            raise ValueError("CAB: compressão LZX não suportada (Faixa B; apenas NONE/MSZIP)")
        folders.append({
            "index": i,
            "coff_cab_start": coff_cab_start,
            "c_cf_data": c_cf_data,
            "type_compress": tipo,
            "type_raw": type_compress,
        })
    return folders, off


def _nome_seguro(nome: str) -> str:
    n = nome.replace("\\", "/")
    if not n or n.startswith("/") or n.startswith("\\"):
        raise ValueError(f"CAB: caminho inseguro: {nome!r}")
    # drive letter
    if len(n) >= 2 and n[1] == ":":
        raise ValueError(f"CAB: caminho inseguro: {nome!r}")
    partes = []
    for seg in n.split("/"):
        if seg in ("", ".", ".."):
            if seg in (".", "..") or (seg == "" and partes):
                raise ValueError(f"CAB: caminho inseguro: {nome!r}")
            continue
        partes.append(seg)
    if not partes:
        raise ValueError(f"CAB: caminho inseguro: {nome!r}")
    return "/".join(partes)


def _ler_nome_ascii(blob: bytes, off: int, limite: int) -> tuple[str, int]:
    fim = blob.find(b"\x00", off, limite)
    if fim < 0:
        raise ValueError("CAB: nome de arquivo sem terminador")
    raw = blob[off:fim]
    try:
        nome = raw.decode("utf-8")
    except UnicodeDecodeError:
        nome = raw.decode("latin-1")
    if not nome:
        raise ValueError("CAB: nome de arquivo vazio")
    nome = _nome_seguro(nome)
    return nome, fim + 1


def _ler_files(blob: bytes, hdr: dict, off_files: int) -> list[dict]:
    off = off_files
    n = hdr["c_files"]
    cb_cabinet = hdr["cb_cabinet"]
    n_folders = hdr["c_folders"]
    files = []
    for _ in range(n):
        if off + 16 > len(blob):
            raise ValueError("CAB: entrada de arquivo truncada")
        cb_file = _u32(blob, off)
        uoff_folder_start = _u32(blob, off + 4)
        i_folder = _u16(blob, off + 8)
        _date = _u16(blob, off + 10)
        _time = _u16(blob, off + 12)
        _attribs = _u16(blob, off + 14)
        off += 16
        nome, off = _ler_nome_ascii(blob, off, min(len(blob), cb_cabinet))
        if i_folder >= n_folders and i_folder not in (0xFFFD, 0xFFFE, 0xFFFF):
            raise ValueError(f"CAB: iFolder inválido ({i_folder})")
        if i_folder in (0xFFFD, 0xFFFE, 0xFFFF):
            raise ValueError("CAB: entrada de arquivo de continuação (multi-cabinet) não suportada")
        files.append({
            "name": nome,
            "size": cb_file,
            "uoff_folder_start": uoff_folder_start,
            "i_folder": i_folder,
        })
    return files


def _decompress_mszip_block(data: bytes, expected: int) -> bytes:
    if len(data) < 2:
        raise ValueError("CAB/MSZIP: bloco CFDATA truncado")
    if data[:2] != b"CK":
        raise ValueError("CAB/MSZIP: assinatura CK ausente no bloco")
    raw = data[2:]
    # MSZIP usa DEFLATE raw (sem zlib/gzip header), resetado por bloco.
    out = zlib.decompress(raw, -15)
    if len(out) != expected:
        # Alguns blocos podem ser menores? normalmente esperado == cbUncomp.
        # Seja estrito para evitar ambiguidades.
        raise ValueError(f"CAB/MSZIP: tamanho descomprimido {len(out)} != esperado {expected}")
    return out


def _ler_folder_data(blob: bytes, hdr: dict, folder: dict, limite_bytes: int) -> bytes:
    off = folder["coff_cab_start"]
    nblocks = folder["c_cf_data"]
    cb_cabinet = hdr["cb_cabinet"]
    cb_cf_data_reserve = hdr["cb_cf_data"]
    tipo = folder["type_compress"]
    out = bytearray()
    for bi in range(nblocks):
        if off + 8 > len(blob):
            raise ValueError("CAB: CFDATA header truncado")
        _csum = _u32(blob, off)
        cb_data = _u16(blob, off + 4)
        cb_uncomp = _u16(blob, off + 6)
        off += 8
        if cb_data == 0 and cb_uncomp == 0:
            # bloco vazio inválido
            raise ValueError("CAB: bloco CFDATA vazio")
        if cb_uncomp > 32768:
            raise ValueError("CAB: cbUncomp inválido (>32768)")
        total = off + cb_data + cb_cf_data_reserve
        if total > len(blob) or total > cb_cabinet:
            raise ValueError("CAB: bloco CFDATA truncado")
        payload = blob[off:off + cb_data]
        off = total
        if tipo == _TCOMP_NONE:
            if cb_data != cb_uncomp:
                raise ValueError("CAB: bloco NONE com cbData != cbUncomp")
            chunk = payload
        elif tipo == _TCOMP_MSZIP:
            if cb_data > 32768 + 2:
                # CK + deflate payload; limite defensivo.
                pass
            chunk = _decompress_mszip_block(payload, cb_uncomp)
        else:
            raise ValueError("CAB: compressão não suportada")
        out += chunk
        if len(out) > limite_bytes:
            raise ValueError(f"CAB: saída excede o limite de segurança ({limite_bytes} bytes)")
        # último bloco pode ser menor que 32768
        if cb_uncomp < 32768 and bi != nblocks - 1:
            # permitido? tecnicamente incomum; não rejeitar.
            pass
    return bytes(out)


def ler_cab(blob: bytes, limite_bytes: int = 512 * 1024 * 1024,
            progresso=None) -> dict[str, bytes]:
    """Extrai um CAB (NONE/MSZIP) para um dict nome->bytes.

    ``limite_bytes`` limita o total descomprimido (proteção contra zip bomb).
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError("CAB: entrada deve ser bytes")
    blob = bytes(blob)
    if limite_bytes <= 0:
        raise ValueError("limite inválido")
    hdr = _ler_cab_header(blob)
    folders, _off_after_folders = _ler_folders(blob, hdr)
    files = _ler_files(blob, hdr, hdr["coff_files"])
    # Validação básica de arquivos
    total_decl = 0
    for f in files:
        if f["size"] < 0:
            raise ValueError("CAB: tamanho negativo")
        total_decl += f["size"]
        if total_decl > limite_bytes:
            raise ValueError(f"CAB: saída declarada excede o limite ({limite_bytes} bytes)")
    # Descomprime pastas referenciadas
    needed = sorted({f["i_folder"] for f in files})
    folder_out: dict[int, bytes] = {}
    total = 0
    for idx in needed:
        folder = folders[idx]
        data = _ler_folder_data(blob, hdr, folder, limite_bytes - total)
        folder_out[idx] = data
        total += len(data)
        if progresso is not None:
            progresso(total, total_decl or total)
    # Extrai arquivos
    out: dict[str, bytes] = {}
    for f in files:
        data = folder_out.get(f["i_folder"], b"")
        start = f["uoff_folder_start"]
        end = start + f["size"]
        if end > len(data):
            raise ValueError(f"CAB: arquivo fora da pasta descomprimida: {f['name']!r}")
        nome = f["name"].replace("\\", "/")
        out[nome] = data[start:end]
    if progresso is not None:
        progresso(sum(len(v) for v in out.values()), sum(len(v) for v in out.values()))
    return out
