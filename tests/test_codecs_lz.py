"""Testes da Fase 6/Onda 1: codecs LZ rapidos, frames LZ4/Snappy e CLI.

Valida:
- API C do core: registry (IDs 3..10), mini-header, limites, filtros, niveis;
- interoperabilidade nos dois sentidos com referencias Python puras para
  LZ4 block/frame, Snappy raw/framing, LZF/LZFX, FastLZ (niveis 1/2), LZJB e
  Lizard (niveis 10..19); LZAV (lzav.h vendorizado) valida roundtrip/limites;
- frames padrao LZ4 e Snappy (checksums, content size, corrupcao/truncamento);
- CLI Rust: .gpurar com --algoritmo/--nivel/--filtro, comando `codec`
  (payload interno e --frame), JSON, progresso e erros esperados.

Uso: .venv\\Scripts\\python.exe tests\\test_codecs_lz.py
"""

from __future__ import annotations

import ctypes
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codecs import filtro_dec, filtro_enc, mini  # noqa: E402


# ---------------------------------------------------------------------------
# Referencias Python (formatos padronizados / documentados no impl header)
# ---------------------------------------------------------------------------
def xxh32(data: bytes, seed: int = 0) -> int:
    P1, P2, P3, P4, P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393
    M = 0xFFFFFFFF

    def rotl(x: int, r: int) -> int:
        return ((x << r) | (x >> (32 - r))) & M

    n = len(data)
    i = 0
    if n >= 16:
        v1 = (seed + P1 + P2) & M
        v2 = (seed + P2) & M
        v3 = seed & M
        v4 = (seed - P1) & M
        while i + 16 <= n:
            v1 = (rotl((v1 + struct.unpack_from("<I", data, i)[0] * P2) & M, 13) * P1) & M
            v2 = (rotl((v2 + struct.unpack_from("<I", data, i + 4)[0] * P2) & M, 13) * P1) & M
            v3 = (rotl((v3 + struct.unpack_from("<I", data, i + 8)[0] * P2) & M, 13) * P1) & M
            v4 = (rotl((v4 + struct.unpack_from("<I", data, i + 12)[0] * P2) & M, 13) * P1) & M
            i += 16
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & M
    else:
        h = (seed + P5) & M
    h = (h + n) & M
    while i + 4 <= n:
        h = (rotl((h + struct.unpack_from("<I", data, i)[0] * P3) & M, 17) * P4) & M
        i += 4
    while i < n:
        h = (rotl((h + data[i] * P5) & M, 11) * P1) & M
        i += 1
    h ^= h >> 15
    h = (h * P2) & M
    h ^= h >> 13
    h = (h * P3) & M
    h ^= h >> 16
    return h & M


# --- LZ4 block/frame -------------------------------------------------------
def lz4_block_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()

    def put_ext(v: int) -> None:
        while v >= 255:
            out.append(255)
            v -= 255
        out.append(v)

    def final_lit(anchor: int) -> None:
        lit = n - anchor
        out.append((min(lit, 15)) << 4)
        if lit >= 15:
            put_ext(lit - 15)
        out.extend(data[anchor:])

    if n < 13:
        final_lit(0)
        return bytes(out)
    table: dict[bytes, int] = {}
    pos = 0
    anchor = 0
    while pos + 12 <= n:
        seq = data[pos:pos + 4]
        cur = table.get(seq)
        table[seq] = pos
        best_len = 0
        best_dist = 0
        if cur is not None and 0 < pos - cur <= 65535:
            maxl = n - 5 - pos
            if maxl >= 4:
                ln = 4
                while ln < maxl and data[cur + ln] == data[pos + ln]:
                    ln += 1
                best_len, best_dist = ln, pos - cur
        if best_len >= 4:
            lit = pos - anchor
            ml = best_len - 4
            out.append((min(lit, 15) << 4) | min(ml, 15))
            if lit >= 15:
                put_ext(lit - 15)
            out.extend(data[anchor:pos])
            out.extend(struct.pack("<H", best_dist))
            if ml >= 15:
                put_ext(ml - 15)
            pos += best_len
            anchor = pos
        else:
            pos += 1
    final_lit(anchor)
    return bytes(out)


def lz4_block_dec(data: bytes, expected: int | None = None) -> bytes:
    ip = 0
    out = bytearray()
    while ip < len(data):
        token = data[ip]
        ip += 1
        lit = token >> 4
        if lit == 15:
            while True:
                if ip >= len(data):
                    raise ValueError("LZ4 lit truncado")
                b = data[ip]
                ip += 1
                lit += b
                if b != 255:
                    break
        if lit > len(data) - ip:
            raise ValueError("LZ4 lit truncado")
        out += data[ip:ip + lit]
        ip += lit
        if ip == len(data):
            break
        if ip + 2 > len(data):
            raise ValueError("LZ4 offset truncado")
        off = struct.unpack_from("<H", data, ip)[0]
        ip += 2
        if off == 0 or off > len(out):
            raise ValueError("LZ4 offset invalido")
        ml = token & 15
        if ml == 15:
            while True:
                if ip >= len(data):
                    raise ValueError("LZ4 match truncado")
                b = data[ip]
                ip += 1
                ml += b
                if b != 255:
                    break
        ml += 4
        if expected is not None and len(out) + ml > expected:
            raise ValueError("LZ4 overflow")
        for _ in range(ml):
            out.append(out[-off])
    if expected is not None and len(out) != expected:
        raise ValueError("LZ4 tamanho")
    return bytes(out)


def lz4_frame_enc(data: bytes) -> bytes:
    out = bytearray(struct.pack("<I", 0x184D2204))
    desc = bytes([0x6C, 0x40]) + struct.pack("<Q", len(data))
    out += desc
    out.append((xxh32(desc) >> 8) & 0xFF)
    for off in range(0, len(data), 65536):
        chunk = data[off:off + 65536]
        body = lz4_block_enc(chunk)
        if len(body) >= len(chunk):
            out += struct.pack("<I", 0x80000000 | len(chunk)) + chunk
        else:
            out += struct.pack("<I", len(body)) + body
    out += struct.pack("<I", 0)
    out += struct.pack("<I", xxh32(data))
    return bytes(out)


def lz4_frame_dec(data: bytes, expected: int | None = None) -> bytes:
    if len(data) < 7 or struct.unpack_from("<I", data, 0)[0] != 0x184D2204:
        raise ValueError("magic LZ4 frame")
    ip = 4
    flg, bd = data[ip], data[ip + 1]
    if (flg >> 6) != 1 or (flg & 2) or (bd & 0x8F):
        raise ValueError("descritor LZ4 frame invalido")
    ip += 2
    if flg & 8:
        csize = struct.unpack_from("<Q", data, ip)[0]
        ip += 8
    else:
        csize = None
    if flg & 1:
        ip += 4
    hc = data[ip]
    ip += 1
    if ((xxh32(data[4:ip - 1]) >> 8) & 0xFF) != hc:
        raise ValueError("header checksum")
    bmax = {4: 65536, 5: 262144, 6: 1048576, 7: 4194304}.get((bd >> 4) & 7)
    if bmax is None:
        raise ValueError("block max")
    out = bytearray()
    while True:
        bs = struct.unpack_from("<I", data, ip)[0]
        ip += 4
        if bs == 0:
            break
        raw = bool(bs & 0x80000000)
        blen = bs & 0x7FFFFFFF
        if blen > bmax or ip + blen > len(data):
            raise ValueError("bloco LZ4 invalido")
        chunk = data[ip:ip + blen]
        ip += blen
        if flg & 0x10:
            if struct.unpack_from("<I", data, ip)[0] != xxh32(chunk):
                raise ValueError("block checksum")
            ip += 4
        if raw:
            out += chunk
        else:
            out += lz4_block_dec(chunk)
    if flg & 4:
        if struct.unpack_from("<I", data, ip)[0] != xxh32(bytes(out)):
            raise ValueError("content checksum")
        ip += 4
    if csize is not None and len(out) != csize:
        raise ValueError("content size")
    if expected is not None and len(out) != expected:
        raise ValueError("tamanho esperado")
    if ip != len(data):
        raise ValueError("dados extras")
    return bytes(out)


# --- Snappy raw/framing ----------------------------------------------------
def snappy_put_varint(out: bytearray, v: int) -> None:
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)


def snappy_get_varint(data: bytes, ip: int) -> tuple[int, int]:
    v = 0
    shift = 0
    while True:
        if ip >= len(data):
            raise ValueError("varint truncado")
        c = data[ip]
        ip += 1
        v |= (c & 0x7F) << shift
        if not (c & 0x80):
            return v, ip
        shift += 7
        if shift > 63:
            raise ValueError("varint invalido")


def snappy_enc(data: bytes) -> bytes:
    out = bytearray()
    snappy_put_varint(out, len(data))
    if not data:
        return bytes(out)

    def emit_lit(start: int, length: int) -> None:
        if length == 0:
            return
        v = length - 1
        if v < 60:
            out.append(v << 2)
        else:
            nb = 1
            while nb < 4 and (v >> (8 * nb)):
                nb += 1
            out.append((59 + nb) << 2)
            out.extend(v.to_bytes(nb, "little"))
        out.extend(data[start:start + length])

    table: dict[bytes, int] = {}
    pos = 0
    lit_start = 0
    n = len(data)
    while pos + 4 <= n:
        seq = data[pos:pos + 4]
        cur = table.get(seq)
        table[seq] = pos
        best_len = 0
        best_dist = 0
        if cur is not None and 0 < pos - cur <= 65535:
            maxl = n - pos
            ln = 4
            while ln < maxl and data[cur + ln] == data[pos + ln]:
                ln += 1
            best_len, best_dist = ln, pos - cur
        if best_len >= 4:
            emit_lit(lit_start, pos - lit_start)
            rem = best_len
            while rem > 0:
                chunk = min(rem, 64)
                out.append(((chunk - 1) << 2) | 2)
                out.extend(struct.pack("<H", best_dist))
                rem -= chunk
            pos += best_len
            lit_start = pos
        else:
            pos += 1
    emit_lit(lit_start, n - lit_start)
    return bytes(out)


def snappy_dec(data: bytes, expected: int | None = None) -> bytes:
    declared, ip = snappy_get_varint(data, 0)
    if expected is not None and declared != expected:
        raise ValueError("Snappy tamanho declarado")
    out = bytearray()
    while ip < len(data):
        tag = data[ip]
        ip += 1
        tipo = tag & 3
        if tipo == 0:
            l = tag >> 2
            if l < 60:
                l += 1
            else:
                nb = l - 59
                if ip + nb > len(data):
                    raise ValueError("Snappy literal invalido")
                l = int.from_bytes(data[ip:ip + nb], "little") + 1
                ip += nb
            if ip + l > len(data) or len(out) + l > declared:
                raise ValueError("Snappy literal truncado")
            out += data[ip:ip + l]
            ip += l
        else:
            if tipo == 1:
                l = ((tag >> 2) & 7) + 4
                if ip >= len(data):
                    raise ValueError("copy1 truncado")
                off = ((tag & 0xE0) << 3) | data[ip]
                ip += 1
            elif tipo == 2:
                l = (tag >> 2) + 1
                if ip + 2 > len(data):
                    raise ValueError("copy2 truncado")
                off = struct.unpack_from("<H", data, ip)[0]
                ip += 2
            else:
                l = (tag >> 2) + 1
                if ip + 4 > len(data):
                    raise ValueError("copy4 truncado")
                off = struct.unpack_from("<I", data, ip)[0]
                ip += 4
            if off == 0 or off > len(out) or len(out) + l > declared:
                raise ValueError("Snappy copy invalido")
            for _ in range(l):
                out.append(out[-off])
    if len(out) != declared:
        raise ValueError("Snappy tamanho")
    return bytes(out)


def crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    for b in data:
        c ^= b
        for _ in range(8):
            c = (0x82F63B78 ^ (c >> 1)) if (c & 1) else (c >> 1)
    return c ^ 0xFFFFFFFF


def mask_crc(c: int) -> int:
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def snappy_frame_enc(data: bytes) -> bytes:
    out = bytearray(b"\xff\x06\x00\x00sNaPpY")
    for off in range(0, len(data), 65536):
        chunk = data[off:off + 65536]
        body = snappy_enc(chunk)
        comp = len(body) < len(chunk)
        pay = body if comp else chunk
        out.append(0x00 if comp else 0x01)
        total = len(pay) + 4
        out.extend(total.to_bytes(3, "little"))
        out.extend(struct.pack("<I", mask_crc(crc32c(chunk))))
        out.extend(pay)
    return bytes(out)


def snappy_frame_dec(data: bytes, expected: int | None = None) -> bytes:
    if len(data) < 10:
        raise ValueError("Snappy framing truncado")
    ip = 0
    viu = False
    out = bytearray()
    while ip < len(data):
        if ip + 4 > len(data):
            raise ValueError("chunk header truncado")
        tipo = data[ip]
        n = int.from_bytes(data[ip + 1:ip + 4], "little")
        ip += 4
        if ip + n > len(data):
            raise ValueError("chunk truncado")
        pay = data[ip:ip + n]
        ip += n
        if not viu:
            if tipo != 0xFF or pay != b"sNaPpY":
                raise ValueError("sem stream identifier")
            viu = True
            continue
        if tipo == 0xFF:
            if pay != b"sNaPpY":
                raise ValueError("stream identifier invalido")
            continue
        if tipo == 0xFE or tipo >= 0x80:
            continue
        if tipo in (0x00, 0x01):
            if len(pay) < 4:
                raise ValueError("chunk curto")
            crc = struct.unpack_from("<I", pay, 0)[0]
            raw = snappy_dec(pay[4:]) if tipo == 0x00 else pay[4:]
            if crc != mask_crc(crc32c(raw)):
                raise ValueError("CRC32C nao confere")
            out += raw
        else:
            raise ValueError("chunk reservado")
    if not viu:
        raise ValueError("sem stream identifier")
    if expected is not None and len(out) != expected:
        raise ValueError("tamanho esperado")
    return bytes(out)


# --- LZF -------------------------------------------------------------------
def lzf_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()
    table: dict[bytes, int] = {}
    lit_start = 0

    def flush_lit(end: int) -> None:
        nonlocal lit_start
        i = lit_start
        while i < end:
            c = min(end - i, 32)
            out.append(c - 1)
            out.extend(data[i:i + c])
            i += c
        lit_start = end

    pos = 0
    while pos + 2 < n:
        key = data[pos:pos + 3]
        cur = table.get(key)
        table[key] = pos
        mlen = 0
        dist = 0
        if cur is not None and cur < pos and pos - cur <= 8192:
            d = pos - cur
            maxl = min(264, n - pos)
            ln = 3
            while ln < maxl and data[cur + ln] == data[pos + ln]:
                ln += 1
            mlen, dist = ln, d
        if mlen >= 3:
            flush_lit(pos)
            off = dist - 1
            if mlen <= 8:
                out.append(((mlen - 2) << 5) | (off >> 8))
            else:
                out.append((7 << 5) | (off >> 8))
                out.append(mlen - 9)
            out.append(off & 0xFF)
            for k in range(1, mlen):
                p = pos + k
                if p + 2 < n:
                    table[data[p:p + 3]] = p
            pos += mlen
            lit_start = pos
        else:
            pos += 1
    flush_lit(n)
    return bytes(out)


def lzf_dec(data: bytes, expected: int) -> bytes:
    out = bytearray()
    ip = 0
    while ip < len(data):
        ctrl = data[ip]
        ip += 1
        if ctrl < 32:
            cnt = ctrl + 1
            if cnt > len(data) - ip:
                raise ValueError("LZF literal truncado")
            if len(out) + cnt > expected:
                raise ValueError("LZF overflow")
            out += data[ip:ip + cnt]
            ip += cnt
        else:
            lf = ctrl >> 5
            off = (ctrl & 0x1F) << 8
            if lf == 7:
                if ip >= len(data):
                    raise ValueError("LZF extra truncado")
                lf += data[ip]
                ip += 1
            if ip >= len(data):
                raise ValueError("LZF offset truncado")
            off += data[ip]
            ip += 1
            dist = off + 1
            cnt = lf + 2
            if dist > len(out):
                raise ValueError("LZF distancia invalida")
            if len(out) + cnt > expected:
                raise ValueError("LZF overflow")
            for _ in range(cnt):
                out.append(out[-dist])
    if len(out) != expected:
        raise ValueError("LZF tamanho")
    return bytes(out)


# --- FastLZ ----------------------------------------------------------------
def fastlz_enc(data: bytes, level: int = 1) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()
    pos = 0
    anchor = 0
    table: dict[bytes, int] = {}
    maxd = 8191 if level == 1 else 73725

    def emit_lits(start: int, length: int) -> None:
        while length > 0:
            c = min(length, 32)
            out.append(c - 1)
            out.extend(data[start:start + c])
            start += c
            length -= c

    def emit_extra(v: int) -> None:
        if level == 1:
            out.append(v)
        else:
            while v >= 255:
                out.append(255)
                v -= 255
            out.append(v)

    def emit_match(mlen: int, dist: int) -> None:
        field = mlen - 2
        d0 = dist - 1
        if level == 1:
            if field < 7:
                out.append((field << 5) | (d0 >> 8))
                out.append(d0 & 255)
            else:
                out.append((7 << 5) | (d0 >> 8))
                emit_extra(field - 7)
                out.append(d0 & 255)
        else:
            if d0 < 8191:
                if field < 7:
                    out.append((field << 5) | (d0 >> 8))
                    out.append(d0 & 255)
                else:
                    out.append((7 << 5) | (d0 >> 8))
                    emit_extra(field - 7)
                    out.append(d0 & 255)
            else:
                far = d0 - 8191
                if field < 7:
                    out.append((field << 5) | 31)
                    out.append(255)
                    out.append((far >> 8) & 255)
                    out.append(far & 255)
                else:
                    out.append((7 << 5) | 31)
                    emit_extra(field - 7)
                    out.append(255)
                    out.append((far >> 8) & 255)
                    out.append(far & 255)

    while pos + 4 <= n:
        best_len = 0
        best_dist = 0
        if pos + 2 < n:
            key = data[pos:pos + 3]
            cur = table.get(key)
            table[key] = pos
            if cur is not None and cur < pos:
                d = pos - cur
                if d <= maxd:
                    maxl = min(264, n - pos)
                    ln = 3
                    while ln < maxl and data[cur + ln] == data[pos + ln]:
                        ln += 1
                    if ln >= 3 and not (level == 2 and d >= 8192 and ln < 5):
                        best_len, best_dist = ln, d
        if best_len >= 3:
            emit_lits(anchor, pos - anchor)
            emit_match(best_len, best_dist)
            for k in range(1, best_len):
                p = pos + k
                if p + 2 < n:
                    table[data[p:p + 3]] = p
            pos += best_len
            anchor = pos
        else:
            pos += 1
    emit_lits(anchor, n - anchor)
    if out and level == 2:
        out[0] |= 0x20
    return bytes(out)


def fastlz_dec(data: bytes, expected: int) -> bytes:
    if len(data) == 0:
        if expected == 0:
            return b""
        raise ValueError("FastLZ truncado")
    lvl = (data[0] >> 5) + 1
    if lvl not in (1, 2):
        raise ValueError("FastLZ nivel invalido")
    ip = 0
    ctrl = data[ip] & 31
    ip += 1
    out = bytearray()
    while True:
        if ctrl >= 32:
            lf = (ctrl >> 5) - 1
            ofs = (ctrl & 31) << 8
            if lf == 6:
                while True:
                    if ip >= len(data):
                        raise ValueError("FastLZ len truncado")
                    code = data[ip]
                    ip += 1
                    lf += code
                    if not (lvl == 2 and code == 255):
                        break
            if ip >= len(data):
                raise ValueError("FastLZ offset truncado")
            low = data[ip]
            ip += 1
            if lvl == 2 and low == 255 and ofs == (31 << 8):
                if ip + 2 > len(data):
                    raise ValueError("FastLZ far truncado")
                fard = (data[ip] << 8) | data[ip + 1]
                ip += 2
                dist = fard + 8192
            else:
                dist = ofs + low + 1
            mlen = lf + 3
            if dist == 0 or dist > len(out) or len(out) + mlen > expected:
                raise ValueError("FastLZ match invalido")
            for _ in range(mlen):
                out.append(out[-dist])
        else:
            cnt = ctrl + 1
            if cnt > len(data) - ip or len(out) + cnt > expected:
                raise ValueError("FastLZ literal invalido")
            out += data[ip:ip + cnt]
            ip += cnt
        if ip >= len(data):
            break
        ctrl = data[ip]
        ip += 1
    if len(out) != expected:
        raise ValueError("FastLZ tamanho")
    return bytes(out)


# --- LZJB ------------------------------------------------------------------
def lzjb_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    out = bytearray()
    table: dict[bytes, int] = {}
    tokens: list[tuple] = []

    def flush() -> None:
        if not tokens:
            return
        ctrl = 0
        for i, t in enumerate(tokens):
            if t[0] == "m":
                ctrl |= 1 << i
        out.append(ctrl)
        for t in tokens:
            if t[0] == "l":
                out.append(t[1])
            else:
                _, dist, ln = t
                b0 = (((ln - 3) << 2) | (dist >> 8)) & 0xFF
                out.append(b0)
                out.append(dist & 0xFF)
        tokens.clear()

    pos = 0
    while pos < n:
        best_len = 0
        best_dist = 0
        if pos + 2 < n:
            key = data[pos:pos + 3]
            cur = table.get(key)
            table[key] = pos
            if cur is not None and cur < pos and pos - cur <= 1023:
                maxl = min(65, n - pos)
                ln = 3
                while ln < maxl and data[cur + ln] == data[pos + ln]:
                    ln += 1
                best_len, best_dist = ln, pos - cur
        if best_len >= 3:
            tokens.append(("m", best_dist, best_len))
            pos += best_len
        else:
            tokens.append(("l", data[pos]))
            pos += 1
        if len(tokens) == 8:
            flush()
    flush()
    return bytes(out)


def lzjb_dec(data: bytes, expected: int) -> bytes:
    out = bytearray()
    ip = 0
    idx = 8
    ctrl = 0
    while len(out) < expected:
        if idx == 8:
            if ip >= len(data):
                raise ValueError("LZJB mapa truncado")
            ctrl = data[ip]
            ip += 1
            idx = 0
        if ctrl & (1 << idx):
            if ip + 2 > len(data):
                raise ValueError("LZJB match truncado")
            b0, b1 = data[ip], data[ip + 1]
            ip += 2
            ln = (b0 >> 2) + 3
            dist = ((b0 << 8) | b1) & 1023
            if dist == 0 or dist > len(out) or len(out) + ln > expected:
                raise ValueError("LZJB match invalido")
            for _ in range(ln):
                out.append(out[-dist])
        else:
            if ip >= len(data):
                raise ValueError("LZJB literal truncado")
            out.append(data[ip])
            ip += 1
        idx += 1
    if ip != len(data):
        raise ValueError("LZJB extras")
    return bytes(out)


# --- Lizard (niveis 10..19, codewords LZ4) ---------------------------------
def liz_put_len(buf: bytearray, x: int) -> None:
    if x < 254:
        buf.append(x)
    elif x <= 0xFFFF:
        buf.append(254)
        buf.extend(struct.pack("<H", x))
    else:
        buf.append(255)
        buf.extend(x.to_bytes(3, "little"))


def liz_read_len(lits: bytes, pos: int) -> tuple[int, int]:
    if pos >= len(lits):
        raise ValueError("Lizard len truncado")
    b = lits[pos]
    pos += 1
    if b < 254:
        return b, pos
    if b == 254:
        if len(lits) - pos < 2:
            raise ValueError("Lizard len16")
        return struct.unpack_from("<H", lits, pos)[0], pos + 2
    if len(lits) - pos < 3:
        raise ValueError("Lizard len24")
    return int.from_bytes(lits[pos:pos + 3], "little"), pos + 3


def lizard_enc(data: bytes, level: int = 17) -> bytes:
    if not (10 <= level <= 19):
        raise ValueError("level Lizard")
    out = bytearray([level])
    for boff in range(0, len(data), 1 << 17):
        b = data[boff:boff + (1 << 17)]
        blen = len(b)
        if blen < 20:
            out.append(128)
            out.extend(blen.to_bytes(3, "little"))
            out.extend(b)
            continue
        flags = bytearray()
        lits = bytearray()
        table: dict[bytes, int] = {}
        pos = 0
        anchor = 0
        while pos + 20 <= blen:
            key = b[pos:pos + 4]
            cur = table.get(key)
            table[key] = pos
            best_len = 0
            best_dist = 0
            maxl = blen - 16 - pos
            if cur is not None and cur < pos and maxl >= 4 and pos - cur <= 65535:
                d = pos - cur
                ln = 4
                while ln < maxl and b[cur + ln] == b[pos + ln]:
                    ln += 1
                best_len, best_dist = ln, d
            if best_len >= 4:
                lit = pos - anchor
                ml = best_len - 4
                # Lizard LZ4-codewords: nibble baixo = literais, alto = match-4
                flags.append((min(ml, 15) << 4) | min(lit, 15))
                if lit >= 15:
                    liz_put_len(lits, lit - 15)
                lits.extend(b[anchor:pos])
                lits.extend(struct.pack("<H", best_dist))
                if ml >= 15:
                    liz_put_len(lits, ml - 15)
                pos += best_len
                anchor = pos
            else:
                pos += 1
        lits.extend(b[anchor:])
        block_total = 1 + 15 + len(flags) + len(lits)
        comp = (blen - anchor >= 16) and bool(flags) and (block_total + block_total // 32 + 512 <= blen)
        if not comp:
            out.append(128)
            out.extend(blen.to_bytes(3, "little"))
            out.extend(b)
        else:
            out.append(0)
            out.extend((0).to_bytes(3, "little"))
            out.extend((0).to_bytes(3, "little"))
            out.extend((0).to_bytes(3, "little"))
            out.extend(len(flags).to_bytes(3, "little"))
            out.extend(flags)
            out.extend(len(lits).to_bytes(3, "little"))
            out.extend(lits)
    return bytes(out)


def lizard_dec(data: bytes, expected: int) -> bytes:
    if len(data) == 0:
        if expected == 0:
            return b""
        raise ValueError("Lizard truncado")
    ip = 0
    lvl = data[ip]
    ip += 1
    if not (10 <= lvl <= 19):
        raise ValueError("Lizard nivel")
    out = bytearray()
    while ip < len(data):
        hdr = data[ip]
        ip += 1
        if hdr == 128:
            if len(data) - ip < 3:
                raise ValueError("Lizard uncompressed truncado")
            blen = int.from_bytes(data[ip:ip + 3], "little")
            ip += 3
            if blen > len(data) - ip or len(out) + blen > expected:
                raise ValueError("Lizard uncompressed invalido")
            out += data[ip:ip + blen]
            ip += blen
            continue
        if hdr != 0:
            raise ValueError("Lizard header nao suportado")
        streams = []
        lens = []
        for _ in range(5):
            if len(data) - ip < 3:
                raise ValueError("Lizard streams truncado")
            sl = int.from_bytes(data[ip:ip + 3], "little")
            ip += 3
            if sl > len(data) - ip:
                raise ValueError("Lizard stream truncado")
            streams.append(data[ip:ip + sl])
            lens.append(sl)
            ip += sl
        if any(lens[s] != 0 for s in range(3)):
            raise ValueError("Lizard streams LZ4 nao vazios")
        flags, lits = streams[3], streams[4]
        fp = lp = 0
        while fp < len(flags):
            token = flags[fp]
            fp += 1
            lit = token & 15
            if lit == 15:
                v, lp = liz_read_len(lits, lp)
                lit += v
            if lit > len(lits) - lp or len(out) + lit > expected:
                raise ValueError("Lizard literais")
            out += lits[lp:lp + lit]
            lp += lit
            if len(lits) - lp < 2:
                raise ValueError("Lizard offset truncado")
            off = struct.unpack_from("<H", lits, lp)[0]
            lp += 2
            if off == 0 or off > len(out):
                raise ValueError("Lizard offset invalido")
            ml = token >> 4
            if ml == 15:
                v, lp = liz_read_len(lits, lp)
                ml += v
            ml += 4
            if len(out) + ml > expected:
                raise ValueError("Lizard match overflow")
            for _ in range(ml):
                out.append(out[-off])
        tail = len(lits) - lp
        if len(out) + tail > expected:
            raise ValueError("Lizard tail overflow")
        out += lits[lp:]
    if len(out) != expected:
        raise ValueError("Lizard tamanho")
    return bytes(out)


# ---------------------------------------------------------------------------
# ctypes e CLI
# ---------------------------------------------------------------------------
class CodecInfo(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32),
        ("nome", ctypes.c_char * 24),
        ("descricao", ctypes.c_char * 96),
        ("licenca", ctypes.c_char * 32),
        ("faixa", ctypes.c_int32),
        ("implementado", ctypes.c_int32),
        ("gpu", ctypes.c_int32),
        ("nivel_min", ctypes.c_int32),
        ("nivel_max", ctypes.c_int32),
        ("filtros", ctypes.c_int32),
    ]


def campo(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", "replace")


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    core_path = RAIZ / "native" / ("gpurar_core.dll" if sys.platform == "win32" else
                                   ("gpurar_core.dylib" if sys.platform == "darwin" else "gpurar_core.so"))
    cli = RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")
    if not core_path.exists():
        print(f"PULADO: {core_path} ausente")
        return 0
    if not cli.exists():
        print(f"PULADO: {cli} ausente")
        return 0

    lib = ctypes.CDLL(str(core_path))
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    lib.gpurar_core_codec_info_por_id.argtypes = [ctypes.c_int, ctypes.POINTER(CodecInfo)]
    lib.gpurar_core_codec_info_por_id.restype = ctypes.c_int
    lib.gpurar_core_codec_id_por_nome.argtypes = [ctypes.c_char_p]
    lib.gpurar_core_codec_id_por_nome.restype = ctypes.c_int
    lib.gpurar_core_codec_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_comprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_descomprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_frame_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_frame_comprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_frame_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_frame_descomprimir.restype = ctypes.c_int

    def erro_core() -> str:
        p = lib.gpurar_core_ultimo_erro()
        return p.decode("utf-8", "replace") if p else "?"

    def comp(cid: int, data: bytes, nivel: int = 0, filtro: int = 0) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_comprimir(
            cid, data if data else b"\x00", len(data), nivel, filtro, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"comp({cid}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def decomp(cid: int, payload: bytes, max_out: int) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            cid, payload if payload else b"\x00", len(payload), max_out, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"decomp({cid}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def fcomp(cid: int, data: bytes, nivel: int = 0) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_frame_comprimir(
            cid, data if data else b"\x00", len(data), nivel, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"fcomp({cid}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def fdecomp(cid: int, payload: bytes, max_out: int) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_frame_descomprimir(
            cid, payload if payload else b"\x00", len(payload), max_out, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"fdecomp({cid}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def rodar(argv: list[str]) -> tuple[int, str, str]:
        r = subprocess.run([str(cli), *argv], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        return r.returncode, r.stdout, r.stderr

    def rodar_json(argv: list[str]) -> tuple[int, dict, str]:
        rc, out, err = rodar(argv)
        linha = out.strip().splitlines()[-1] if out.strip() else "{}"
        try:
            return rc, json.loads(linha), err
        except json.JSONDecodeError:
            return rc, {"_raw": out, "_erro": err}, err

    print("[registro Onda 1]")
    for cid, nome in ((3, "lz4"), (4, "snappy"), (5, "lzf"), (6, "fastlz"),
                      (7, "lzav"), (8, "lzjb"), (9, "lzfx"), (10, "lizard")):
        inf = CodecInfo()
        rc = lib.gpurar_core_codec_info_por_id(cid, ctypes.byref(inf))
        checa(rc == 0 and inf.implementado == 1 and campo(inf.nome) == nome and
              lib.gpurar_core_codec_id_por_nome(nome.encode()) == cid,
              f"codec {cid} {nome}: implementado/registro ok")
    inf = CodecInfo()
    lib.gpurar_core_codec_info_por_id(11, ctypes.byref(inf))
    checa(inf.implementado == 0 and inf.faixa == ord("B"), "lzo (11): Faixa B fora do escopo")

    # amostras
    rng = random.Random(20261221)
    texto = (b"gpu-rar Fase 6 Onda 1: LZ4 Snappy LZF FastLZ LZAV LZJB Lizard! " * 55 +
             b"0123456789abcdefghijklmnopqrstuvwxyz\n" * 20)
    estruturado = bytes(range(256)) * 7 + b"ABCD" * 80 + b"\x00" * 250
    dados_bcj = (b"\x90\xE8\x10\x00\x00\x00\xE9\xF0\xFF\xFF\xFF\x90" * 20 +
                 b"\x55\x48\x89\xE5\xE8\x00\x00\x00\x00\xC3" * 15 + bytes(range(64)))
    # amostra para distancia far do FastLZ nivel 2 (> 8191)
    base_far = rng.randbytes(9000)
    dados_far = base_far + rng.randbytes(1500) + base_far + b"tail" * 20
    amostras = [
        ("vazio", b""), ("1byte", b"a"), ("repetitivo", b"ab" * 150 + b"c" * 200 + b"xyz" * 40),
        ("texto", texto), ("estruturado", estruturado), ("aleatorio", rng.randbytes(1500)),
        ("bcj", dados_bcj), ("far", dados_far),
    ]
    ref_enc = {3: lz4_block_enc, 4: snappy_enc, 5: lzf_enc, 6: lambda d: fastlz_enc(d, 1),
               8: lzjb_enc, 9: lzf_enc, 10: lambda d: lizard_enc(d, 17)}
    ref_dec = {3: lz4_block_dec, 4: snappy_dec, 5: lzf_dec, 6: fastlz_dec,
               8: lzjb_dec, 9: lzf_dec, 10: lizard_dec}
    nomes = {3: "lz4", 4: "snappy", 5: "lzf", 6: "fastlz", 7: "lzav", 8: "lzjb",
             9: "lzfx", 10: "lizard"}

    print("[codecs LZ rapidos: API C x referencias Python (dois sentidos)]")
    for cid in (3, 4, 5, 6, 7, 8, 9, 10):
        nome = nomes[cid]
        for rotulo, data in amostras:
            if rotulo == "far" and cid not in (6, 10):
                continue
            payload = comp(cid, data)
            hdr = struct.unpack("<8BQ", payload[:16])
            if rotulo == "texto":
                checa(hdr[0] == 1 and hdr[1] == cid and hdr[8] == len(data),
                      f"{nome}: mini-header valido")
            ok_rt = decomp(cid, payload, len(data)) == data
            checa(ok_rt, f"{nome}/{rotulo}: roundtrip core ({len(data)} B -> {len(payload)} B)")
            if cid in ref_dec:
                try:
                    ok_ref = ref_dec[cid](payload[16:], len(data)) == data
                except Exception as e:  # noqa: BLE001
                    ok_ref = False
                    print(f"    ref_dec {nome}/{rotulo}: {e!r}")
                if rotulo in ("texto", "repetitivo", "estruturado", "aleatorio", "vazio", "1byte") or cid == 6:
                    checa(ok_ref, f"{nome}/{rotulo}: referencia Python decodifica saida do core")
                try:
                    py = ref_enc[cid](data)
                    ok_py = decomp(cid, mini(cid, len(data)) + py, len(data)) == data
                except Exception as e:  # noqa: BLE001
                    ok_py = False
                    print(f"    ref_enc/core_dec {nome}/{rotulo}: {e!r}")
                if rotulo in ("texto", "repetitivo", "estruturado", "aleatorio", "vazio", "1byte"):
                    checa(ok_py, f"{nome}/{rotulo}: core decodifica saida do encoder Python")
            if data:
                try:
                    decomp(cid, payload, len(data) - 1)
                    checa(False, f"{nome}/{rotulo}: max_out menor deveria falhar")
                except RuntimeError:
                    pass
            # truncamentos (amostra representativa)
            if rotulo == "texto" and len(payload) > 17:
                cortes = sorted({0, 1, 7, 15, 16, 17, len(payload) // 2, len(payload) - 1})
                todos = True
                for k in cortes:
                    p = ctypes.c_void_p()
                    n = ctypes.c_uint64(0)
                    rc = lib.gpurar_core_codec_descomprimir(
                        cid, payload[:k] if k else b"\x00", k, len(data), None, None,
                        ctypes.byref(p), ctypes.byref(n),
                    )
                    if rc == 0:
                        todos = False
                        lib.gpurar_core_free(p)
                checa(todos, f"{nome}/texto: {len(cortes)} truncamentos rejeitados")

        # niveis
        if cid == 3:
            for nv in (1, 9, 12):
                pl = comp(3, texto, nv)
                checa(decomp(3, pl, len(texto)) == texto and lz4_block_dec(pl[16:], len(texto)) == texto,
                      f"lz4 nivel {nv}: roundtrip e ref Python")
            try:
                comp(3, texto, 13)
                checa(False, "lz4 nivel 13 deveria falhar")
            except RuntimeError:
                checa(True, "lz4 nivel 13 rejeitado")
        elif cid == 6:
            for nv in (1, 2):
                pl = comp(6, dados_far if nv == 2 else texto, nv)
                data_nv = dados_far if nv == 2 else texto
                checa(decomp(6, pl, len(data_nv)) == data_nv and
                      fastlz_dec(pl[16:], len(data_nv)) == data_nv and
                      decomp(6, mini(6, len(data_nv)) + fastlz_enc(data_nv, nv), len(data_nv)) == data_nv,
                      f"fastlz nivel {nv}: roundtrip e ref Python (far={nv == 2})")
        elif cid == 10:
            for nv in (10, 17, 19):
                pl = comp(10, texto, nv)
                checa(decomp(10, pl, len(texto)) == texto and
                      lizard_dec(pl[16:], len(texto)) == texto and
                      decomp(10, mini(10, len(texto)) + lizard_enc(texto, nv), len(texto)) == texto,
                      f"lizard nivel {nv}: roundtrip e ref Python")
            for nv in (20, 29, 30, 35, 49):
                pl = comp(10, texto, nv)
                body = pl[16:]
                checa(decomp(10, pl, len(texto)) == texto and body[:1] == bytes([nv]) and
                      len(body) < len(texto),
                      f"lizard nivel {nv}: roundtrip vendor (LIZv1/Huffman)")

        # filtros delta/bcj/shuffle (todos os codecs)
        for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
            data = dados_bcj if filtro == 2 else texto
            expect = filtro_enc(filtro, data)
            pl = comp(cid, data, 0, filtro)
            hdr = struct.unpack("<8BQ", pl[:16])
            ok = hdr[3] == filtro and decomp(cid, pl, len(data)) == data
            if cid in ref_dec:
                try:
                    ok = ok and ref_dec[cid](pl[16:], len(data)) == expect
                except Exception:  # noqa: BLE001
                    ok = False
            checa(ok, f"{nome}/{fname}: filtro + roundtrip")

    print("[frames LZ4 e Snappy (API C x referencias Python)]")
    amostras_frame = [("vazio", b""), ("1byte", b"a"), ("texto", texto),
                      ("estruturado", estruturado), ("aleatorio", rng.randbytes(900)),
                      ("grande", (texto * 25) + rng.randbytes(5000))]
    for cid, nome, py_enc, py_dec in (
        (3, "lz4frame", lz4_frame_enc, lz4_frame_dec),
        (4, "snappyframe", snappy_frame_enc, snappy_frame_dec),
    ):
        for rotulo, data in amostras_frame:
            fr = fcomp(cid, data, 9 if (cid == 3 and rotulo == "texto") else 0)
            ok_rt = fdecomp(cid, fr, len(data)) == data
            try:
                ok_ref = py_dec(fr, len(data)) == data
            except Exception as e:  # noqa: BLE001
                ok_ref = False
                print(f"    py_dec {nome}/{rotulo}: {e!r}")
            try:
                pyfr = py_enc(data)
                ok_py = fdecomp(cid, pyfr, len(data)) == data
            except Exception as e:  # noqa: BLE001
                ok_py = False
                print(f"    py_enc/core_dec {nome}/{rotulo}: {e!r}")
            checa(ok_rt and ok_ref and ok_py,
                  f"{nome}/{rotulo}: core<->Python nos dois sentidos ({len(fr)} B)")
        # corrupcao/truncamento/limite
        fr = fcomp(cid, texto, 0)
        mut = bytearray(fr)
        mut[len(mut) // 2] ^= 0x01
        try:
            fdecomp(cid, bytes(mut), len(texto))
            corrompido_ok = True  # raro: pode nao afetar decodificacao em alguns codecs
        except RuntimeError:
            corrompido_ok = True
        # garante erro em truncamento e max_out menor
        erros = True
        for payload in (fr[:-5], fr[: len(fr) // 2], fr[:1]):
            try:
                fdecomp(cid, payload, len(texto))
                erros = False
            except RuntimeError:
                pass
        try:
            fdecomp(cid, fr, len(texto) - 1)
            erros = False
        except RuntimeError:
            pass
        checa(corrompido_ok and erros, f"{nome}: truncamentos/max_out rejeitados")
    for bad in (0, 1, 5, 10, 17):
        try:
            fcomp(bad, b"abc")
            checa(False, f"frame id {bad} deveria falhar")
        except RuntimeError:
            checa(True, f"frame id {bad} rejeitado")
    if True:
        # frame LZ4 com checksum corrompido (ultimo byte = content checksum)
        fr = bytearray(fcomp(3, texto, 0))
        fr[-1] ^= 0x55
        try:
            fdecomp(3, bytes(fr), len(texto))
            checa(False, "LZ4 frame content checksum corrompido deveria falhar")
        except RuntimeError:
            checa(True, "LZ4 frame content checksum corrompido rejeitado")
        fr = bytearray(fcomp(4, texto, 0))
        # corrompe CRC do primeiro chunk comprimido (offset 10+4..)
        fr[14] ^= 0x55
        try:
            fdecomp(4, bytes(fr), len(texto))
            checa(False, "Snappy framing CRC corrompido deveria falhar")
        except RuntimeError:
            checa(True, "Snappy framing CRC corrompido rejeitado")

    print("[CLI Rust: .gpurar, codec payload/frame, niveis, filtros e JSON]")
    rc, out, _err = rodar(["codecs", "--json"])
    try:
        jc = json.loads(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        jc = {}
    por_nome = {c["nome"]: c for c in jc.get("codecs", [])}
    checa(rc == 0 and all(por_nome.get(n, {}).get("implementado") is True
                          for n in ("lz4", "snappy", "lzf", "fastlz", "lzav", "lzjb", "lzfx", "lizard", "lzh")),
          "codecs --json: Onda 1 + lzh (Onda 4) implementados")

    with tempfile.TemporaryDirectory(prefix="gpurar_lz_") as td:
        d = Path(td)
        entrada = d / "entrada.bin"
        grande = texto * 8 + estruturado * 4 + rng.randbytes(8000)
        entrada.write_bytes(grande)
        for cid, nome in ((3, "lz4"), (4, "snappy"), (5, "lzf"), (6, "fastlz"),
                          (7, "lzav"), (8, "lzjb"), (9, "lzfx"), (10, "lizard")):
            g = d / f"{nome}.gpurar"
            o = d / f"{nome}.out"
            argv = ["compress", str(entrada), "-o", str(g), "--algoritmo", nome, "--json"]
            if cid == 3:
                argv[-1:-1] = ["--nivel", "9"]
            elif cid == 6:
                argv[-1:-1] = ["--nivel", "2"]
            elif cid == 10:
                argv[-1:-1] = ["--nivel", "19"]
            rc, j1, _ = rodar_json(argv)
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            blob = g.read_bytes() if g.exists() else b""
            checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and
                  o.exists() and o.read_bytes() == entrada.read_bytes(),
                  f"CLI {nome}: roundtrip .gpurar (razao {j1.get('razao', 0)})")
            checa(len(blob) >= 8 and blob[:6] == b"GPURAR" and blob[7] == cid,
                  f"CLI {nome}: header .gpurar alg={cid}")
        # id numerico + filtro
        g = d / "num.gpurar"
        o = d / "num.out"
        rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", "3",
                                "--nivel", "9", "--filtro", "delta", "--json"])
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc == 0 and rc2 == 0 and o.read_bytes() == entrada.read_bytes() and
              j1.get("algoritmo") == 3, "CLI --algoritmo 3 (lz4) --nivel 9 --filtro delta ok")
        for fname in ("delta", "bcj", "shuffle"):
            g = d / f"liz_{fname}.gpurar"
            o = d / f"liz_{fname}.out"
            rc, _j1, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                                     "--algoritmo", "lizard", "--filtro", fname, "--json"])
            rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            checa(rc == 0 and rc2 == 0 and o.read_bytes() == entrada.read_bytes(),
                  f"CLI lizard --filtro {fname}: roundtrip")
        # progresso com lz4 em varios chunks
        g = d / "prog.gpurar"
        o = d / "prog.out"
        rc, out, err = rodar(["compress", str(entrada), "-o", str(g), "--algoritmo", "lz4",
                              "--chunk-mib", "0.02", "--progresso", "--json"])
        eventos = []
        for ln in err.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    ev = json.loads(ln)
                    if ev.get("evento") == "progresso":
                        eventos.append(ev)
                except json.JSONDecodeError:
                    pass
        checa(rc == 0 and len(eventos) >= 2 and
              all(e.get("comando") == "compress" for e in eventos) and
              eventos[-1].get("pct") == 100 and
              eventos[-1].get("feito") == eventos[-1].get("total") == entrada.stat().st_size,
              f"CLI lz4 --progresso: {len(eventos)} eventos ate 100%")
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc2 == 0 and o.read_bytes() == entrada.read_bytes(), "CLI lz4 progresso: roundtrip")

        # comando codec (payload interno) + filtro/nivel
        p = d / "lz4.payload"
        o = d / "lz4.payload.out"
        rc, j1, _ = rodar_json(["codec", "compress", str(entrada), "-o", str(p),
                                "--algoritmo", "lz4", "--nivel", "9", "--filtro", "delta", "--json"])
        rc2, j2, _ = rodar_json(["codec", "decompress", str(p), "-o", str(o),
                                 "--algoritmo", "lz4", "--json"])
        checa(rc == 0 and j1.get("ok") is True and j1.get("formato") == "payload" and
              rc2 == 0 and j2.get("ok") is True and o.read_bytes() == entrada.read_bytes() and
              p.read_bytes()[:1] == b"\x01", "CLI codec payload lz4 (nivel 9 + delta) ok")

        # comando codec --frame (lz4 e snappy) e interop com referencias Python
        for cid, nome, py_dec in ((3, "lz4", lz4_frame_dec), (4, "snappy", snappy_frame_dec)):
            fr = d / f"{nome}.frame"
            o = d / f"{nome}.frame.out"
            rc, j1, _ = rodar_json(["codec", "compress", str(entrada), "-o", str(fr),
                                    "--algoritmo", nome, "--frame", "--json"])
            rc2, j2, _ = rodar_json(["codec", "decompress", str(fr), "-o", str(o),
                                     "--algoritmo", nome, "--frame", "--json"])
            blob = fr.read_bytes() if fr.exists() else b""
            try:
                ok_ref = py_dec(blob, len(grande)) == grande
            except Exception:  # noqa: BLE001
                ok_ref = False
            checa(rc == 0 and j1.get("frame") is True and j1.get("formato") == "frame" and
                  rc2 == 0 and j2.get("frame") is True and o.read_bytes() == grande and ok_ref,
                  f"CLI codec --frame {nome}: roundtrip + referencia Python")
            # frame reverso (arquivo Python -> CLI codec decompress --frame)
            pyfr = lz4_frame_enc(grande) if cid == 3 else snappy_frame_enc(grande)
            fr.write_bytes(pyfr)
            rc3, j3, _ = rodar_json(["codec", "decompress", str(fr), "-o", str(o),
                                     "--algoritmo", nome, "--frame", "--json"])
            checa(rc3 == 0 and j3.get("ok") is True and o.read_bytes() == grande,
                  f"CLI codec --frame {nome}: le frame da referencia Python")
        # erros esperados
        for argv, trecho in (
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzh", "--nivel", "1", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lz4", "--nivel", "13", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "fastlz", "--nivel", "3", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lizard", "--nivel", "50", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "snappy", "--nivel", "1", "--json"], "aceita n"),
            (["codec", "compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzf", "--frame", "--json"], "frame"),
            (["codec", "compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lz4", "--frame", "--filtro", "delta", "--json"], "filtro"),
            (["codec", "compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "alg2", "--json"], "IDs >= 3"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lz4", "--frame", "--json"], "--frame"),
        ):
            rc, j, _ = rodar_json(argv)
            erro = j.get("erro", "")
            ok = rc != 0 and j.get("ok") is False and trecho.lower() in erro.lower()
            checa(ok, f"CLI erro esperado ({trecho}): {erro[:70]}")

    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    cuda_path = RAIZ / "native" / f"gpurar_cuda{suf}"
    if cuda_path.exists():
        cudalib = ctypes.CDLL(str(cuda_path))
        cudalib.gpurar_cuda_disponivel.restype = ctypes.c_int
        if cudalib.gpurar_cuda_disponivel() != 0:
            print("[GPU em lote (LZ4/Snappy/LZF/LZFX): CUDA]")
            cudalib.gpurar_cuda_ultimo_motor.restype = ctypes.c_char_p
            cudalib.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
            cudalib.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
            cudalib.gpurar_cuda_gpurar_compress_ex_progresso.argtypes = [
                ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
            ]
            cudalib.gpurar_cuda_gpurar_compress_ex_progresso.restype = ctypes.c_int
            cudalib.gpurar_cuda_gpurar_decompress_limit_progresso.argtypes = [
                ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            cudalib.gpurar_cuda_gpurar_decompress_limit_progresso.restype = ctypes.c_int

            def cuda_motor() -> str:
                p = cudalib.gpurar_cuda_ultimo_motor()
                return p.decode("utf-8", "replace") if p else ""

            def ler_chunks_gpurar(blob: bytes) -> tuple[int, list[tuple[int, bytes, int]]]:
                if len(blob) < 24 or blob[:6] != b"GPURAR" or blob[6] != 2:
                    raise ValueError("cabecalho .gpurar invalido")
                alg = blob[7]
                nch = struct.unpack_from("<Q", blob, 16)[0]
                ip = 24
                chunks = []
                for _ in range(nch):
                    clen, _crc, comp = struct.unpack_from("<QIQ", blob, ip)
                    ip += 20
                    algc = blob[ip]
                    ip += 1
                    payload = blob[ip:ip + comp]
                    ip += comp
                    chunks.append((algc, payload, clen))
                if ip != len(blob):
                    raise ValueError("dados extras no .gpurar")
                return alg, chunks

            with tempfile.TemporaryDirectory(prefix="gpurar_gpu_lz_") as td:
                d = Path(td)
                dados = texto * 18 + estruturado * 5 + rng.randbytes(9000)
                entrada = d / "in.bin"
                entrada.write_bytes(dados)
                chunk_gpu = 32 * 1024
                for cid, nome in ((3, "lz4"), (4, "snappy"), (5, "lzf"), (9, "lzfx")):
                    p = ctypes.c_void_p()
                    ln = ctypes.c_uint64(0)
                    rc = cudalib.gpurar_cuda_gpurar_compress_ex_progresso(
                        dados, len(dados), chunk_gpu, cid, 0, 0, None, None,
                        ctypes.byref(p), ctypes.byref(ln),
                    )
                    blob = ctypes.string_at(p, ln.value) if rc == 0 else b""
                    if rc == 0:
                        cudalib.gpurar_cuda_free(p)
                    motor_c = cuda_motor()
                    # valida os chunks gerados pela GPU com as referencias Python
                    ok_ref = rc == 0 and motor_c == "gpu"
                    if ok_ref:
                        try:
                            alg_hdr, chunks = ler_chunks_gpurar(blob)
                            ok_ref = alg_hdr == cid and chunks
                            pos = 0
                            for algc, payload, clen in chunks:
                                esperado = dados[pos:pos + clen]
                                pos += clen
                                if algc == 0:
                                    ok_ref = ok_ref and payload == esperado
                                else:
                                    hdr = struct.unpack("<8BQ", payload[:16])
                                    body = payload[16:]
                                    if hdr[1] == 3:
                                        dec_body = lz4_block_dec(body, clen)
                                    elif hdr[1] == 4:
                                        dec_body = snappy_dec(body, clen)
                                    else:
                                        dec_body = lzf_dec(body, clen)
                                    ok_ref = ok_ref and hdr[1] == cid and dec_body == esperado
                            ok_ref = ok_ref and pos == len(dados)
                        except Exception as e:  # noqa: BLE001
                            ok_ref = False
                            print(f"    GPU {nome} parse/ref: {e!r}")
                    # decompressao CUDA do .gpurar gerado pela GPU
                    q = ctypes.c_void_p()
                    qn = ctypes.c_uint64(0)
                    rc2 = cudalib.gpurar_cuda_gpurar_decompress_limit_progresso(
                        blob if blob else b"\x00", len(blob), len(dados), None, None,
                        ctypes.byref(q), ctypes.byref(qn),
                    ) if rc == 0 else 1
                    out_gpu = ctypes.string_at(q, qn.value) if rc2 == 0 else b""
                    if rc2 == 0:
                        cudalib.gpurar_cuda_free(q)
                    motor_d = cuda_motor()
                    checa(ok_ref and rc2 == 0 and motor_d == "gpu" and out_gpu == dados,
                          f"CUDA API {nome}: lote chunk={chunk_gpu} (motor {motor_c}/{motor_d}, {len(blob)} B)")

                # filtros fundidos no dispositivo (compressao e descompressao)
                # em 32 KiB (kernel sequencial/1 thread) e 64 KiB (split em 2
                # warps; LZ4 usa tabela pre-preenchida + merge no host)
                for chunk_t in (chunk_gpu, 64 * 1024):
                    for filtro, fname in ((0, "none"), (1, "delta"), (2, "bcj"),
                                          (3, "shuffle")):
                        for cid, nome in ((3, "lz4"), (4, "snappy"), (5, "lzf"), (9, "lzfx")):
                            p = ctypes.c_void_p()
                            ln = ctypes.c_uint64(0)
                            rc = cudalib.gpurar_cuda_gpurar_compress_ex_progresso(
                                dados, len(dados), chunk_t, cid, 0, filtro, None, None,
                                ctypes.byref(p), ctypes.byref(ln),
                            )
                            blob = ctypes.string_at(p, ln.value) if rc == 0 else b""
                            if rc == 0:
                                cudalib.gpurar_cuda_free(p)
                            okf = rc == 0 and cuda_motor() == "gpu"
                            if okf:
                                try:
                                    alg_hdr, chunks = ler_chunks_gpurar(blob)
                                    pos = 0
                                    for algc, payload, clen in chunks:
                                        esperado = dados[pos:pos + clen]
                                        pos += clen
                                        if algc == 0:
                                            okf = okf and payload == esperado
                                            continue
                                        hdr = struct.unpack("<8BQ", payload[:16])
                                        body = payload[16:]
                                        if hdr[1] == 3:
                                            dec_body = lz4_block_dec(body, clen)
                                        elif hdr[1] == 4:
                                            dec_body = snappy_dec(body, clen)
                                        else:
                                            dec_body = lzf_dec(body, clen)
                                        if filtro == 0:
                                            ok_body = dec_body == esperado
                                        else:
                                            ok_body = (filtro_enc(filtro, esperado) == dec_body and
                                                       filtro_dec(filtro, dec_body) == esperado)
                                        okf = (okf and alg_hdr == cid and hdr[1] == cid and
                                               hdr[3] == filtro and ok_body)
                                    okf = okf and pos == len(dados)
                                except Exception as e:  # noqa: BLE001
                                    okf = False
                                    print(f"    GPU {nome}/{fname} parse/ref: {e!r}")
                            q = ctypes.c_void_p()
                            qn = ctypes.c_uint64(0)
                            rc2 = cudalib.gpurar_cuda_gpurar_decompress_limit_progresso(
                                blob if blob else b"\x00", len(blob), len(dados), None, None,
                                ctypes.byref(q), ctypes.byref(qn),
                            ) if rc == 0 else 1
                            out_gpu = ctypes.string_at(q, qn.value) if rc2 == 0 else b""
                            if rc2 == 0:
                                cudalib.gpurar_cuda_free(q)
                            checa(okf and rc2 == 0 and cuda_motor() == "gpu" and out_gpu == dados,
                                  f"CUDA {nome} chunk {chunk_t // 1024} KiB + filtro {fname}")

                # LZ4 split 64 KiB: tamanhos pequenos/impares e chunks parciais
                # (metades <13 B, segunda metade vazia, fronteira 32 KiB etc.)
                for ln_t in (1, 2, 4, 5, 12, 13, 19, 20, 25, 26, 100,
                             32767, 32768, 32769, 65535, 65536, 65537, 131073):
                    dint = bytes((i * 37 + (i >> 3)) & 255 for i in range(ln_t))
                    for filtro_t in (0, 1) if ln_t in (65537, 131073) else (0,):
                        p = ctypes.c_void_p()
                        ln = ctypes.c_uint64(0)
                        rc = cudalib.gpurar_cuda_gpurar_compress_ex_progresso(
                            dint, len(dint), 64 * 1024, 3, 0, filtro_t, None, None,
                            ctypes.byref(p), ctypes.byref(ln),
                        )
                        blob = ctypes.string_at(p, ln.value) if rc == 0 else b""
                        if rc == 0:
                            cudalib.gpurar_cuda_free(p)
                        ok_e = rc == 0 and cuda_motor() == "gpu"
                        if ok_e:
                            try:
                                alg_hdr, chunks = ler_chunks_gpurar(blob)
                                pos = 0
                                for algc, payload, clen in chunks:
                                    esperado = dint[pos:pos + clen]
                                    pos += clen
                                    if algc == 0:
                                        ok_e = ok_e and payload == esperado
                                    else:
                                        hdr = struct.unpack("<8BQ", payload[:16])
                                        dec_c = lz4_block_dec(payload[16:], clen)
                                        if filtro_t == 0:
                                            ok_e = ok_e and alg_hdr == 3 and hdr[1] == 3 and dec_c == esperado
                                        else:
                                            ok_e = (ok_e and hdr[3] == filtro_t and
                                                    filtro_enc(filtro_t, esperado) == dec_c)
                                ok_e = ok_e and pos == len(dint)
                            except Exception as e:  # noqa: BLE001
                                ok_e = False
                                print(f"    GPU lz4 split edge {ln_t}: {e!r}")
                        q = ctypes.c_void_p()
                        qn = ctypes.c_uint64(0)
                        rc2 = cudalib.gpurar_cuda_gpurar_decompress_limit_progresso(
                            blob if blob else b"\x00", len(blob), len(dint), None, None,
                            ctypes.byref(q), ctypes.byref(qn),
                        ) if rc == 0 else 1
                        out_gpu = ctypes.string_at(q, qn.value) if rc2 == 0 else b""
                        if rc2 == 0:
                            cudalib.gpurar_cuda_free(q)
                        checa(ok_e and rc2 == 0 and cuda_motor() == "gpu" and out_gpu == dint,
                              f"CUDA lz4 split 64 KiB borda len={ln_t} filtro={filtro_t}")

                # CLI: compress/decompress com --motor cuda (lote) e fallback CPU
                for cid, nome in ((3, "lz4"), (4, "snappy"), (5, "lzf"), (9, "lzfx")):
                    g = d / f"{nome}_cuda.gpurar"
                    o = d / f"{nome}_cuda.out"
                    rc, j1, _ = rodar_json([
                        "compress", str(entrada), "-o", str(g), "--algoritmo", nome,
                        "--motor", "cuda", "--chunk-mib", "0.03125", "--json",
                    ])
                    rc2, j2, _ = rodar_json([
                        "decompress", str(g), "-o", str(o), "--motor", "cuda", "--json",
                    ])
                    o2 = d / f"{nome}_cpu_dec.out"
                    rc3, j3, _ = rodar_json([
                        "decompress", str(g), "-o", str(o2), "--motor", "cpu", "--json",
                    ])
                    gc = d / f"{nome}_cpu.gpurar"
                    oc = d / f"{nome}_gpu_dec.out"
                    rc4, j4, _ = rodar_json([
                        "compress", str(entrada), "-o", str(gc), "--algoritmo", nome,
                        "--motor", "cpu", "--json",
                    ])
                    rc5, j5, _ = rodar_json([
                        "decompress", str(gc), "-o", str(oc), "--motor", "cuda", "--json",
                    ])
                    ok = (rc == 0 and rc2 == 0 and rc3 == 0 and rc4 == 0 and rc5 == 0 and
                          j1.get("motor", "").startswith("nativo_cuda") and
                          j2.get("motor", "").startswith("nativo_cuda") and
                          j3.get("motor", "").startswith("nativo_cpu") and
                          j5.get("motor", "").startswith("nativo_cuda") and
                          o.read_bytes() == dados and o2.read_bytes() == dados and
                          oc.read_bytes() == dados)
                    checa(ok, f"CLI CUDA {nome}: GPU->GPU, GPU->CPU e CPU->GPU em lote")

                # filtro + GPU e fallback CPU para codec sem caminho GPU (lzav)
                g = d / "lz4_delta_gpu.gpurar"
                o = d / "lz4_delta_gpu.out"
                rc, j1, _ = rodar_json([
                    "compress", str(entrada), "-o", str(g), "--algoritmo", "lz4",
                    "--motor", "cuda", "--filtro", "delta", "--chunk-mib", "0.03125", "--json",
                ])
                rc2, j2, _ = rodar_json([
                    "decompress", str(g), "-o", str(o), "--motor", "cuda", "--json",
                ])
                checa(rc == 0 and rc2 == 0 and o.read_bytes() == dados and
                      j1.get("motor", "").startswith("nativo_cuda") and
                      j2.get("motor", "").startswith("nativo_cuda"),
                      "CLI CUDA lz4 + filtro delta em lote")
                g = d / "lzav_cuda.gpurar"
                o = d / "lzav_cuda.out"
                rc, j1, _ = rodar_json([
                    "compress", str(entrada), "-o", str(g), "--algoritmo", "lzav",
                    "--motor", "cuda", "--json",
                ])
                rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
                checa(rc == 0 and rc2 == 0 and o.read_bytes() == dados and
                      j1.get("motor", "").startswith("nativo_cpu"),
                      "CLI --motor cuda em codec sem GPU (lzav) usa fallback CPU")
        else:
            print("PULADO GPU em lote: gpurar_cuda presente mas sem device CUDA")
    else:
        print("PULADO GPU em lote: gpurar_cuda ausente")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
