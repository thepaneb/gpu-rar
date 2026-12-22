"""Testes da Fase 6/Onda 0: registro de codecs, mini-header, filtros e codecs livres.

Valida:
- API C do core (ctypes): registry, compress/descompress e limites;
- interoperabilidade com encoders/decoders de referencia em Python puro
  (RLE PackBits, LZSS, LZW, LZRW, LZP, Huffman canonico estatico, filtros e
  Deflate via zlib) nos dois sentidos;
- CLI Rust: `codecs`, `--algoritmo nome|id`, `--filtro`, `--nivel`, JSON,
  progresso e compatibilidade com alg1/alg2;
- corrupcao/truncamento basico dos novos decoders.

Uso: .venv\\Scripts\\python.exe tests\\test_codecs.py
"""

from __future__ import annotations

import ctypes
import heapq
import json
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def caminho_core() -> Path:
    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    return RAIZ / "native" / ("gpurar_core" + suf)


def caminho_cli() -> Path:
    return RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")


# ---------------------------------------------------------------------------
# Referencias Python (formatos internos documentados em gpurar_codecs_impl.h)
# ---------------------------------------------------------------------------
class BitWriter:
    def __init__(self) -> None:
        self.out = bytearray()
        self.cur = 0
        self.n = 0

    def put(self, v: int, bits: int) -> None:
        for k in range(bits - 1, -1, -1):
            self.cur = (self.cur << 1) | ((v >> k) & 1)
            self.n += 1
            if self.n == 8:
                self.out.append(self.cur)
                self.cur = 0
                self.n = 0

    def finish(self) -> bytes:
        if self.n:
            self.out.append((self.cur << (8 - self.n)) & 0xFF)
            self.cur = 0
            self.n = 0
        return bytes(self.out)


class BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def get(self, bits: int) -> int:
        v = 0
        for _ in range(bits):
            if self.pos >= len(self.data) * 8:
                raise ValueError("stream de bits truncado")
            b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1
            v = (v << 1) | b
            self.pos += 1
        return v


def mini(codec: int, orig: int, filtro: int = 0, nivel: int = 0) -> bytes:
    return struct.pack("<8BQ", 1, codec, nivel, filtro, 0, 0, 0, 0, orig)


# --- RLE PackBits -----------------------------------------------------------
def rle_enc(data: bytes) -> bytes:
    out = bytearray()
    i, n = 0, len(data)
    while i < n:
        run = 1
        while i + run < n and run < 128 and data[i + run] == data[i]:
            run += 1
        if run >= 3:
            out.append((257 - run) & 0xFF)
            out.append(data[i])
            i += run
            continue
        start = i
        while i < n and i - start < 128:
            if i + 2 < n and data[i] == data[i + 1] == data[i + 2]:
                break
            i += 1
        lit = i - start
        out.append(lit - 1)
        out.extend(data[start:i])
    return bytes(out)


def rle_dec(data: bytes, expected: int) -> bytes:
    out = bytearray()
    i = 0
    while len(out) < expected:
        if i >= len(data):
            raise ValueError("RLE truncado")
        h = data[i]
        i += 1
        if h <= 127:
            cnt = h + 1
            if cnt > len(data) - i:
                raise ValueError("RLE literal truncado")
            if len(out) + cnt > expected:
                raise ValueError("RLE overflow")
            out.extend(data[i:i + cnt])
            i += cnt
        elif h >= 129:
            cnt = 257 - h
            if i >= len(data):
                raise ValueError("RLE run truncado")
            if len(out) + cnt > expected:
                raise ValueError("RLE overflow")
            out.extend([data[i]] * cnt)
            i += 1
        # h == 128: no-op
    if i != len(data):
        raise ValueError("RLE dados extras")
    return bytes(out)


# --- LZSS -------------------------------------------------------------------
def lzss_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    WIN, MINM, MAXM, HSIZE, MAXCHAIN = 4096, 3, 18, 1 << 16, 32
    head = [-1] * HSIZE
    prev = [-1] * WIN

    def h3(p: int) -> int:
        return ((data[p] * 257 + data[p + 1]) * 257 + data[p + 2]) & (HSIZE - 1)

    def ins(p: int) -> None:
        if p + 2 >= n:
            return
        h = h3(p)
        prev[p & (WIN - 1)] = head[h]
        head[h] = p

    out = bytearray()
    flag_pos = 0
    out.append(0)
    flag = 0
    bit = 0

    def novo() -> None:
        nonlocal flag_pos, flag, bit
        if bit == 8:
            out[flag_pos] = flag
            flag = 0
            bit = 0
            flag_pos = len(out)
            out.append(0)

    def lit(b: int) -> None:
        nonlocal bit
        novo()
        out.append(b)
        bit += 1

    def match(dist: int, ln: int) -> None:
        nonlocal flag, bit
        novo()
        flag |= 0x80 >> bit
        v = ((dist - 1) << 4) | (ln - 3)
        out.append((v >> 8) & 0xFF)
        out.append(v & 0xFF)
        bit += 1

    i = 0
    while i < n:
        best_len = 0
        best_dist = 0
        if i + 2 < n:
            cur = head[h3(i)]
            chain = 0
            maxl = min(MAXM, n - i)
            while cur >= 0 and cur < i and i - cur <= WIN and chain < MAXCHAIN:
                ln = 0
                while ln < maxl and data[cur + ln] == data[i + ln]:
                    ln += 1
                if ln >= MINM and ln > best_len:
                    best_len, best_dist = ln, i - cur
                    if ln == maxl:
                        break
                prox = prev[cur & (WIN - 1)]
                if prox >= cur:
                    break
                cur = prox
                chain += 1
        if best_len >= MINM:
            match(best_dist, best_len)
            for k in range(best_len):
                ins(i + k)
            i += best_len
        else:
            lit(data[i])
            ins(i)
            i += 1
    out[flag_pos] = flag
    return bytes(out)


def lzss_dec(data: bytes, expected: int) -> bytes:
    br = BitReader(data)
    out = bytearray()
    while len(out) < expected:
        flag = br.get(8)
        for t in range(8):
            if len(out) >= expected:
                break
            if (flag & (0x80 >> t)) == 0:
                out.append(br.get(8))
            else:
                v = (br.get(8) << 8) | br.get(8)
                dist = (v >> 4) + 1
                ln = (v & 15) + 3
                if dist > 4096 or dist > len(out):
                    raise ValueError("LZSS distancia invalida")
                if len(out) + ln > expected:
                    raise ValueError("LZSS overflow")
                for _ in range(ln):
                    out.append(out[-dist])
    if br.pos != len(data) * 8:
        rest = len(data) * 8 - br.pos
        if rest >= 8 or br.get(rest) != 0:
            raise ValueError("LZSS padding/dados extras")
    return bytes(out)


# --- LZW --------------------------------------------------------------------
def lzw_enc(data: bytes) -> bytes:
    bw = BitWriter()
    width = 9
    nxt = 258
    dic: dict[tuple[int, int], int] = {}
    if not data:
        bw.put(257, width)
        return bw.finish()
    pref = data[0]
    for c in data[1:]:
        key = (pref, c)
        if key in dic:
            pref = dic[key]
        else:
            bw.put(pref, width)
            if nxt < 65536:
                dic[key] = nxt
                nxt += 1
                if nxt == (1 << width) and width < 16:
                    width += 1
            pref = c
    bw.put(pref, width)
    bw.put(257, width)
    return bw.finish()


def lzw_dec(data: bytes, expected: int) -> bytes:
    br = BitReader(data)
    prefix = [-1] * 65536
    suffix = [0] * 65536
    for i in range(256):
        suffix[i] = i
    width = 9
    nxt = 258
    prev = -1
    out = bytearray()

    def expand(c: int) -> tuple[list[int], int]:
        arr = []
        guard = 0
        while c >= 256:
            if c >= 65536 or prefix[c] < 0:
                raise ValueError("LZW codigo invalido")
            arr.append(suffix[c])
            c = prefix[c]
            guard += 1
            if guard > 65536:
                raise ValueError("LZW cadeia invalida")
        arr.append(c)
        arr.reverse()
        return arr, c

    while True:
        if len(data) * 8 - br.pos < width:
            raise ValueError("LZW truncado")
        code = br.get(width)
        if code == 257:
            break
        if code == 256:
            width, nxt, prev = 9, 258, -1
            continue
        if prev == -1:
            if code > 255:
                raise ValueError("LZW primeiro codigo invalido")
            out.append(code)
            prev = code
            continue
        if code < 256:
            cur, first = [code], code
        elif code < nxt:
            cur, first = expand(code)
        elif code == nxt:
            base, first = expand(prev)
            cur = base + [first]
        else:
            raise ValueError("LZW codigo invalido")
        if len(out) + len(cur) > expected:
            raise ValueError("LZW overflow")
        out.extend(cur)
        if nxt < 65536:
            prefix[nxt] = prev
            suffix[nxt] = first
            nxt += 1
            if nxt == (1 << width) - 1 and width < 16:
                width += 1
        prev = code
    if len(out) != expected:
        raise ValueError("LZW tamanho nao confere")
    if len(data) * 8 - br.pos >= 8:
        raise ValueError("LZW dados extras")
    return bytes(out)


# --- LZRW1-like -------------------------------------------------------------
def lzrw_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    WIN, MINM, MAXM, HSIZE = 4096, 3, 18, 4096
    head = [-1] * HSIZE

    def h3(p: int) -> int:
        h = (data[p] * 257 + data[p + 1]) * 257 + data[p + 2]
        return (h ^ (h >> 12)) & (HSIZE - 1)

    out = bytearray()
    i = 0
    while i < n:
        tokens: list[tuple] = []
        while len(tokens) < 16 and i < n:
            best_len = 0
            best_dist = 0
            if i + 2 < n:
                cur = head[h3(i)]
                if cur >= 0 and cur < i and i - cur <= WIN:
                    maxl = min(MAXM, n - i)
                    ln = 0
                    while ln < maxl and data[cur + ln] == data[i + ln]:
                        ln += 1
                    if ln >= MINM:
                        best_len, best_dist = ln, i - cur
            if best_len >= MINM:
                tokens.append(("m", best_dist, best_len))
                for k in range(best_len):
                    p = i + k
                    if p + 2 < n:
                        head[h3(p)] = p
                i += best_len
            else:
                tokens.append(("l", data[i]))
                if i + 2 < n:
                    head[h3(i)] = i
                i += 1
        ctrl = 0
        for t_idx, t in enumerate(tokens):
            if t[0] == "m":
                ctrl |= 1 << (15 - t_idx)
        out.append((ctrl >> 8) & 0xFF)
        out.append(ctrl & 0xFF)
        for t in tokens:
            if t[0] == "l":
                out.append(t[1])
            else:
                v = ((t[1] - 1) << 4) | (t[2] - 3)
                out.append((v >> 8) & 0xFF)
                out.append(v & 0xFF)
    return bytes(out)


def lzrw_dec(data: bytes, expected: int) -> bytes:
    out = bytearray()
    i = 0
    while len(out) < expected:
        if i + 2 > len(data):
            raise ValueError("LZRW truncado")
        ctrl = (data[i] << 8) | data[i + 1]
        i += 2
        for t in range(16):
            if len(out) >= expected:
                break
            if (ctrl & (1 << (15 - t))) == 0:
                if i >= len(data):
                    raise ValueError("LZRW literal truncado")
                out.append(data[i])
                i += 1
            else:
                if i + 2 > len(data):
                    raise ValueError("LZRW match truncado")
                v = (data[i] << 8) | data[i + 1]
                i += 2
                dist = (v >> 4) + 1
                ln = (v & 15) + 3
                if dist > 4096 or dist > len(out):
                    raise ValueError("LZRW distancia invalida")
                if len(out) + ln > expected:
                    raise ValueError("LZRW overflow")
                for _ in range(ln):
                    out.append(out[-dist])
    if i != len(data):
        raise ValueError("LZRW dados extras")
    return bytes(out)


# --- LZP --------------------------------------------------------------------
def lzp_hash(q: bytes) -> int:
    h = 2166136261
    for b in q:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFF


def lzp_enc(data: bytes) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    MINM, NONE = 8, 0xFFFFFFFF
    tab = [NONE] * 65536
    out = bytearray()
    flag_pos = 0
    out.append(0)
    flag = 0
    bit = 0

    def novo() -> None:
        nonlocal flag_pos, flag, bit
        if bit == 8:
            out[flag_pos] = flag
            flag, bit = 0, 0
            flag_pos = len(out)
            out.append(0)

    def lit(b: int) -> None:
        nonlocal bit
        novo()
        out.append(b)
        bit += 1

    def match(ln: int) -> None:
        nonlocal flag, bit
        novo()
        flag |= 0x80 >> bit
        v = ln
        while True:
            byte = v & 0x7F
            v >>= 7
            if v:
                byte |= 0x80
            out.append(byte)
            if not v:
                break
        bit += 1

    pos = 0
    while pos < n:
        pred = NONE
        if pos >= 4:
            h = lzp_hash(data[pos - 4:pos])
            pred = tab[h]
            tab[h] = pos
        ln = 0
        if pred != NONE and pred < pos:
            maxl = n - pos
            while ln < maxl and data[pred + ln] == data[pos + ln]:
                ln += 1
        if ln >= MINM:
            match(ln)
            for q in range(pos + 1, pos + ln):
                if q >= 4:
                    tab[lzp_hash(data[q - 4:q])] = q
            pos += ln
        else:
            lit(data[pos])
            pos += 1
    out[flag_pos] = flag
    return bytes(out)


def lzp_dec(data: bytes, expected: int) -> bytes:
    MINM, NONE = 8, 0xFFFFFFFF
    tab = [NONE] * 65536
    out = bytearray()
    ip = 0
    flag = 0
    bits_left = 0

    def next_bit() -> int:
        nonlocal ip, flag, bits_left
        if bits_left == 0:
            if ip >= len(data):
                raise ValueError("LZP truncado")
            flag = data[ip]
            ip += 1
            bits_left = 8
        b = (flag >> 7) & 1
        flag = (flag << 1) & 0xFF
        bits_left -= 1
        return b

    while len(out) < expected:
        pos = len(out)
        pred = NONE
        if pos >= 4:
            h = lzp_hash(bytes(out[pos - 4:pos]))
            pred = tab[h]
            tab[h] = pos
        if next_bit() == 1:
            ln = 0
            shift = 0
            while True:
                if ip >= len(data):
                    raise ValueError("LZP varint truncado")
                c = data[ip]
                ip += 1
                ln |= (c & 0x7F) << shift
                if not (c & 0x80):
                    break
                shift += 7
                if shift > 28:
                    raise ValueError("LZP varint invalido")
            if ln < MINM or pred == NONE or pred >= pos:
                raise ValueError("LZP match/previsao invalida")
            if len(out) + ln > expected:
                raise ValueError("LZP overflow")
            start = len(out)
            for k in range(ln):
                out.append(out[pred + k])
            for q in range(start + 1, start + ln):
                if q >= 4:
                    tab[lzp_hash(bytes(out[q - 4:q]))] = q
        else:
            if ip >= len(data):
                raise ValueError("LZP literal truncado")
            out.append(data[ip])
            ip += 1
    if ip != len(data):
        raise ValueError("LZP dados extras")
    return bytes(out)


# --- Huffman canonico estatico ---------------------------------------------
def huff_table(freq: list[int]) -> tuple[list[int], list[int], int]:
    nz = [i for i, f in enumerate(freq) if f]
    lens = [0] * 256
    codes = [0] * 256
    if not nz:
        return lens, codes, 0
    if len(nz) == 1:
        lens[nz[0]] = 1
        return lens, codes, 1
    nodes: list[list[int]] = []
    pq: list[tuple[int, int, int]] = []
    for i in nz:
        idx = len(nodes)
        nodes.append([freq[i], i, -1, -1, i])
        heapq.heappush(pq, (freq[i], i, idx))
    next_ord = 256
    while len(pq) > 1:
        fa, _oa, ia = heapq.heappop(pq)
        fb, _ob, ib = heapq.heappop(pq)
        idx = len(nodes)
        nodes.append([fa + fb, next_ord, ia, ib, -1])
        heapq.heappush(pq, (fa + fb, next_ord, idx))
        next_ord += 1
    lens = [0] * 256
    maxlen = 0
    stack = [(pq[0][2], 0)]
    while stack:
        idx, depth = stack.pop()
        f, o, l, r, sym = nodes[idx]
        if sym >= 0:
            lens[sym] = max(1, depth)
            maxlen = max(maxlen, lens[sym])
        else:
            stack.append((l, depth + 1))
            stack.append((r, depth + 1))
    bl = [0] * (maxlen + 1)
    for ln in lens:
        if ln:
            bl[ln] += 1
    next_code = [0] * (maxlen + 2)
    code = 0
    for bits in range(1, maxlen + 1):
        code = (code + bl[bits - 1]) << 1
        next_code[bits] = code
    for i, ln in enumerate(lens):
        if ln:
            codes[i] = next_code[ln]
            next_code[ln] += 1
    return lens, codes, maxlen


def huff_enc(data: bytes) -> bytes:
    freq = [0] * 256
    for b in data:
        freq[b] += 1
    lens, codes, _maxlen = huff_table(freq)
    out = bytearray(b"".join(struct.pack("<I", f) for f in freq))
    bw = BitWriter()
    for b in data:
        bw.put(codes[b], lens[b])
    out.extend(bw.finish())
    return bytes(out)


def huff_dec(data: bytes, expected: int) -> bytes:
    if len(data) < 1024:
        raise ValueError("Huffman truncado")
    freq = list(struct.unpack("<256I", data[:1024]))
    if sum(freq) != expected:
        raise ValueError("Huffman frequencias nao conferem")
    lens, _codes, maxlen = huff_table(freq)
    if expected == 0:
        if len(data) != 1024:
            raise ValueError("Huffman dados extras")
        return b""
    count = [0] * (maxlen + 1)
    for ln in lens:
        if ln:
            count[ln] += 1
    first = [0] * (maxlen + 1)
    code = 0
    for bits in range(1, maxlen + 1):
        code = (code + count[bits - 1]) << 1
        first[bits] = code
    syms = [[] for _ in range(maxlen + 1)]
    for i, ln in enumerate(lens):
        if ln:
            syms[ln].append(i)
    br = BitReader(data[1024:])
    out = bytearray()
    while len(out) < expected:
        c = 0
        sym = -1
        for ln in range(1, maxlen + 1):
            c = (c << 1) | br.get(1)
            if syms[ln] and first[ln] <= c < first[ln] + len(syms[ln]):
                sym = syms[ln][c - first[ln]]
                break
        if sym < 0:
            raise ValueError("Huffman codigo invalido")
        out.append(sym)
    rest = len(data[1024:]) * 8 - br.pos
    if rest >= 8:
        raise ValueError("Huffman dados extras")
    if rest > 0 and br.get(rest) != 0:
        raise ValueError("Huffman padding invalido")
    return bytes(out)


# --- filtros ----------------------------------------------------------------
def filtro_enc(f: int, data: bytes) -> bytes:
    n = len(data)
    if f == 0 or n == 0:
        return bytes(data)
    if f == 1:
        out = bytearray(n)
        out[0] = data[0]
        for i in range(1, n):
            out[i] = (data[i] - data[i - 1]) & 0xFF
        return bytes(out)
    if f == 2:
        out = bytearray(data)
        i = 0
        while i + 5 <= n:
            if data[i] in (0xE8, 0xE9):
                rel = struct.unpack_from("<I", data, i + 1)[0]
                struct.pack_into("<I", out, i + 1, (rel + i + 5) & 0xFFFFFFFF)
                i += 5
            else:
                i += 1
        return bytes(out)
    q, r = n // 4, n % 4
    out = bytearray(n)
    for lane in range(4):
        for g in range(q):
            out[lane * q + g] = data[4 * g + lane]
    out[4 * q:] = data[4 * q:]
    return bytes(out)


def filtro_dec(f: int, data: bytes) -> bytes:
    n = len(data)
    if f == 0 or n == 0:
        return bytes(data)
    if f == 1:
        out = bytearray(n)
        acc = 0
        for i in range(n):
            acc = (acc + data[i]) & 0xFF
            out[i] = acc
        return bytes(out)
    if f == 2:
        out = bytearray(data)
        i = 0
        while i + 5 <= n:
            if data[i] in (0xE8, 0xE9):
                absv = struct.unpack_from("<I", data, i + 1)[0]
                struct.pack_into("<I", out, i + 1, (absv - (i + 5)) & 0xFFFFFFFF)
                i += 5
            else:
                i += 1
        return bytes(out)
    q, r = n // 4, n % 4
    out = bytearray(n)
    for g in range(q):
        for lane in range(4):
            out[4 * g + lane] = data[lane * q + g]
    out[4 * q:] = data[4 * q:]
    return bytes(out)


# ---------------------------------------------------------------------------
# Wrappers ctypes e CLI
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

    core_path = caminho_core()
    cli = caminho_cli()
    if not core_path.exists():
        print(f"PULADO: {core_path} ausente (rode tools/build_gpurar_core.ps1)")
        return 0
    if not cli.exists():
        print(f"PULADO: {cli} ausente (rode tools/build_cli_rust.ps1)")
        return 0

    lib = ctypes.CDLL(str(core_path))
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    lib.gpurar_core_versao.restype = ctypes.c_char_p
    lib.gpurar_core_codec_total.restype = ctypes.c_int
    lib.gpurar_core_codec_info_por_indice.argtypes = [ctypes.c_int, ctypes.POINTER(CodecInfo)]
    lib.gpurar_core_codec_info_por_indice.restype = ctypes.c_int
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

    def erro_core() -> str:
        p = lib.gpurar_core_ultimo_erro()
        return p.decode("utf-8", "replace") if p else "?"

    def comp_codec(cid: int, data: bytes, nivel: int = 0, filtro: int = 0) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_comprimir(
            cid, data if data else b"\x00", len(data), nivel, filtro, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"codec_comprimir({cid}) falhou: {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def decomp_codec(cid: int, payload: bytes, max_out: int) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            cid, payload if payload else b"\x00", len(payload), max_out, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"codec_descomprimir({cid}) falhou: {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def info_id(cid: int) -> CodecInfo:
        inf = CodecInfo()
        if lib.gpurar_core_codec_info_por_id(cid, ctypes.byref(inf)) != 0:
            raise RuntimeError(f"info_por_id({cid}): {erro_core()}")
        return inf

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

    print("[registro de codecs / API C]")
    total = lib.gpurar_core_codec_total()
    checa(total >= 32, f"catalogo com {total} codecs (IDs 0..31)")
    implementados = []
    nomes = {}
    for idx in range(total):
        inf = CodecInfo()
        rc = lib.gpurar_core_codec_info_por_indice(idx, ctypes.byref(inf))
        checa(rc == 0, f"info_por_indice({idx}) ok") if rc != 0 else None
        nomes[inf.id] = campo(inf.nome)
        if inf.implementado:
            implementados.append(inf.id)
    checa(implementados == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
          f"implementados nesta build: {implementados}")
    checa(lib.gpurar_core_codec_id_por_nome(b"rle") == 12, "id_por_nome('rle') == 12")
    checa(lib.gpurar_core_codec_id_por_nome(b"alg2") == 2, "id_por_nome('alg2') == 2")
    checa(lib.gpurar_core_codec_id_por_nome(b"nao_existe") == -1, "nome desconhecido -> -1")
    inf = info_id(12)
    checa(inf.faixa == ord("A") and inf.filtros == 0xF and inf.nivel_max == 0,
          "rle: faixa A, filtros 0xF, sem niveis")
    inf = info_id(11)
    checa(inf.faixa == ord("B") and inf.implementado == 0, "lzo: faixa B, nao implementado")
    inf = info_id(3)
    checa(inf.implementado == 1 and campo(inf.nome) == "lz4" and inf.nivel_max == 12 and
          inf.filtros == 0xF, "lz4: implementado (Onda 1), niveis 0..12, filtros 0xF")
    inf = info_id(28)
    checa(inf.implementado == 1 and campo(inf.nome) == "lzh" and inf.faixa == ord("A") and
          inf.nivel_max == 0 and inf.filtros == 0xF,
          "lzh: implementado (Onda 4), faixa A, sem niveis, filtros 0xF")
    try:
        comp_codec(28, b"abc", 1, 0)
        checa(False, "nivel invalido do lzh deveria falhar")
    except RuntimeError as e:
        checa("nivel" in str(e), f"lzh --nivel 1 rejeitado: {e}")
    try:
        comp_codec(12, b"abc", 1, 0)
        checa(False, "nivel invalido deveria falhar")
    except RuntimeError as e:
        checa("nivel" in str(e), f"rle --nivel 1 rejeitado: {e}")
    try:
        comp_codec(1, b"abc", 0, 0)
        checa(False, "codec_comprimir(1) deveria falhar (use gpurar_compress)")
    except RuntimeError as e:
        checa("IDs >= 3" in str(e), "API generica rejeita alg1/alg2")

    # Dados de teste variados
    rng = random.Random(20261220)
    texto = (b"gpu-rar codec livre 2026: compressao sem perdas com GPU! " * 60 +
             b"abcdefghijklmnopqrstuvwxyz0123456789\n" * 30)
    estruturado = bytes(range(256)) * 8 + b"ABCD" * 100 + b"\x00" * 300
    dados_bcj = (b"\x90\xE8\x10\x00\x00\x00\xE9\xF0\xFF\xFF\xFF\x90" * 20 +
                 b"\x55\x48\x89\xE5\xE8\x00\x00\x00\x00\xC3" * 15 + bytes(range(64)))
    amostras = [
        ("vazio", b""),
        ("1byte", b"a"),
        ("repetitivo", b"ab" * 150 + b"c" * 200 + b"xyz" * 40),
        ("texto", texto),
        ("estruturado", estruturado),
        ("aleatorio", rng.randbytes(3000)),
        ("bcj", dados_bcj),
    ]

    ref_enc = {
        12: rle_enc, 13: lzss_enc, 14: lzw_enc, 15: lzrw_enc, 16: lzp_enc,
        29: huff_enc,
    }
    ref_dec = {
        12: rle_dec, 13: lzss_dec, 14: lzw_dec, 15: lzrw_dec, 16: lzp_dec,
        29: huff_dec,
    }

    print("[codecs da Onda 0: API C x referencias Python x filtros]")
    for cid in (12, 13, 14, 15, 16, 29, 30, 31):
        nome = nomes[cid]
        for rotulo, data in amostras:
            payload = comp_codec(cid, data)
            hdr = struct.unpack("<8BQ", payload[:16])
            if rotulo == "texto":
                checa(hdr[0] == 1 and hdr[1] == cid and hdr[2] == 0 and hdr[3] == 0 and
                      hdr[4:8] == (0, 0, 0, 0) and hdr[8] == len(data),
                      f"{nome}/{rotulo}: mini-header valido")
            if cid == 31:
                # sem referencia Python (formato NEU1C, binário C determinístico)
                ok_ref = ok_py = True
            elif cid == 30:
                corpo = payload[16:]
                try:
                    dec_ref = zlib.decompress(corpo, -15)
                except zlib.error as e:
                    dec_ref = None
                    print(f"    zlib erro {nome}/{rotulo}: {e}")
                ok_ref = dec_ref == data
                co = zlib.compressobj(6, zlib.DEFLATED, -15)
                py_body = co.compress(data) + co.flush()
                ok_py = decomp_codec(30, mini(30, len(data)) + py_body, len(data)) == data
            else:
                corpo = payload[16:]
                try:
                    ok_ref = ref_dec[cid](corpo, len(data)) == data
                except Exception as e:  # noqa: BLE001
                    ok_ref = False
                    print(f"    ref_dec {nome}/{rotulo}: {e!r}")
                try:
                    py_body = ref_enc[cid](data)
                    ok_py = decomp_codec(cid, mini(cid, len(data)) + py_body, len(data)) == data
                except Exception as e:  # noqa: BLE001
                    ok_py = False
                    print(f"    ref_enc/core_dec {nome}/{rotulo}: {e!r}")
            if cid != 31:
                checa(ok_ref, f"{nome}/{rotulo}: decoder Python le saida do core ({len(payload)} B)")
                checa(ok_py, f"{nome}/{rotulo}: core le saida do encoder Python")
            checa(decomp_codec(cid, payload, len(data)) == data,
                  f"{nome}/{rotulo}: roundtrip API C")
            if data:
                try:
                    decomp_codec(cid, payload, len(data) - 1)
                    checa(False, f"{nome}/{rotulo}: max_out menor deveria falhar")
                except RuntimeError:
                    checa(True, f"{nome}/{rotulo}: max_out menor rejeitado")
            # truncamentos basicos: nunca crashar; deve retornar erro
            cortes = sorted({0, 1, 7, 15, 16, len(payload) // 2, len(payload) - 1} & set(range(len(payload))))
            todos_erro = True
            for k in cortes:
                p = ctypes.c_void_p()
                n = ctypes.c_uint64(0)
                rc = lib.gpurar_core_codec_descomprimir(
                    cid, payload[:k] if k else b"\x00", k, len(data), None, None,
                    ctypes.byref(p), ctypes.byref(n),
                )
                if rc == 0:
                    todos_erro = False
                    lib.gpurar_core_free(p)
            if rotulo in ("texto", "aleatorio"):
                checa(todos_erro, f"{nome}/{rotulo}: {len(cortes)} truncamentos rejeitados")

        # filtros delta/bcj/shuffle nos dois sentidos
        for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
            data = dados_bcj if filtro == 2 else (texto if filtro == 3 else texto)
            expect = filtro_enc(filtro, data)
            checa(filtro_dec(filtro, expect) == data, f"filtro {fname}: referencia reversivel")
            payload = comp_codec(cid, data, 0, filtro)
            hdr = struct.unpack("<8BQ", payload[:16])
            checa(hdr[3] == filtro, f"{nome}/{fname}: mini-header registra filtro")
            if cid == 31:
                ok_meio = True  # sem referencia Python
            elif cid == 30:
                ok_meio = zlib.decompress(payload[16:], -15) == expect
            elif cid == 29:
                ok_meio = huff_dec(payload[16:], len(data)) == expect
            else:
                ok_meio = ref_dec[cid](payload[16:], len(data)) == expect
            if cid != 31:
                checa(ok_meio, f"{nome}/{fname}: corpo = filtro(dados)")
            checa(decomp_codec(cid, payload, len(data)) == data,
                  f"{nome}/{fname}: roundtrip API C")
            if cid in ref_enc:
                py_body = ref_enc[cid](expect)
                checa(decomp_codec(cid, mini(cid, len(data), filtro=filtro) + py_body, len(data)) == data,
                      f"{nome}/{fname}: core le filtro+corpo de referencia")

    # amostras maiores (roundtrip API C apenas)
    print("[amostras maiores]")
    grande = (b"gpu-rar " * 12000) + bytes(range(256)) * 40 + rng.randbytes(12000)
    for cid in (12, 13, 14, 15, 16, 29, 30, 31):
        payload = comp_codec(cid, grande)
        checa(decomp_codec(cid, payload, len(grande)) == grande,
              f"{nomes[cid]}: roundtrip {len(grande)} B -> {len(payload)} B ({len(grande)/len(payload):.2f}x)")

    # Golden vector NEU1C (codec 31): decode de blob fixo via core.
    golden_neu1c = bytes.fromhex(
        "4E4555314300010110402A000000D0020000000000007B82246ED0FB6A0F"
        "E455CC705880BB74D9B9A36670D40CE0331DEA6A4CE253C2780161E3DB22"
        "24485FD65F5D448B3C4C4A33AAE718EB2D6F66B648B310EE76FA2FEBC14B"
        "9B440788D0C923FE2CF0EC88BD8BA2419941930679A74417EE3F9FAD7B41"
        "3FCE0FF1B963A4930F528BC9918F34AD00389A3EB81E0C1B5DCEAFBFE6D0"
        "3C22EC25C3CE1D44DA1A59E3AD63DBF4E176C867EA903C904DCA610BA31E"
        "7E701B3117175FAF3C3EDEC637EAF11771C7E816025ED775506A8F0C84DF"
        "31F116860252F148F22AED00C584173C633C66D7D4CF02FF539C82419299"
        "4BD37CF34BCED77CC621346736AEDEA44A527B0043EC512B493732274382"
        "E5BBBC73153C0229B5F99315705896A90D08E1F84B0AFFEA61DB72AACE87"
        "661CAEC2A8457A01C7FB85202CA44A2C94BD98884A0AFC5FF9369165F98B"
        "35426DFDB893BF3F0C18A83CA468FDEBF970BCB782EA076941603F167CD7"
        "087CE8B53F3A3F52BB0EC0"
    )
    golden_in = b'O rato roeu a roupa do rei de Roma. ' * 20
    dec_golden = decomp_codec(31, mini(31, len(golden_in)) + golden_neu1c, len(golden_in))
    checa(dec_golden == golden_in, f"neural1c/codec31: golden vector decode via core ({len(golden_neu1c)} B)")

    print("[CLI Rust: codecs, --algoritmo nome|id, filtros, JSON e progresso]")
    rc, out, err = rodar(["codecs", "--json"])
    checa(rc == 0, "codecs --json rc=0")
    try:
        jc = json.loads(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        jc = {}
    checa(jc.get("ok") is True and jc.get("comando") == "codecs" and
          jc.get("total") == total, "codecs --json estrutura ok")
    por_nome = {c["nome"]: c for c in jc.get("codecs", [])}
    checa(por_nome.get("rle", {}).get("implementado") is True and
          por_nome.get("lz4", {}).get("estado") == "implementado" and
          por_nome.get("lzh", {}).get("estado") == "implementado" and
          por_nome.get("lzo", {}).get("estado") == "fora-escopo",
          "codecs --json estados (rle/lz4/lzh implementados, lzo fora-escopo)")
    rc, out, err = rodar(["codecs"])
    checa(rc == 0 and "rle" in out and "implementado" in out and "lz4" in out,
          "codecs (texto) lista catalogo")

    with tempfile.TemporaryDirectory(prefix="gpurar_codecs_") as td:
        d = Path(td)
        entrada = d / "entrada.bin"
        entrada.write_bytes(grande[: 60_000])
        for cid, nome in ((12, "rle"), (13, "lzss"), (14, "lzw"), (15, "lzrw"),
                          (16, "lzp"), (29, "huffman"), (30, "deflate")):
            g = d / f"{nome}.gpurar"
            o = d / f"{nome}.out"
            rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                                    "--algoritmo", nome, "--json"])
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            blob = g.read_bytes() if g.exists() else b""
            checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and
                  o.exists() and o.read_bytes() == entrada.read_bytes(),
                  f"CLI {nome}: roundtrip .gpurar (razao {j1.get('razao', 0)})")
            checa(len(blob) >= 8 and blob[:6] == b"GPURAR" and blob[7] == cid,
                  f"CLI {nome}: header .gpurar alg={cid}")
            checa(j1.get("algoritmo") == cid, f"CLI {nome}: JSON algoritmo={cid}")
        # id numerico
        g = d / "numerico.gpurar"
        o = d / "numerico.out"
        rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", "14", "--json"])
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc == 0 and rc2 == 0 and o.read_bytes() == entrada.read_bytes(),
              "CLI --algoritmo 14 (numerico) = lzw")
        # filtros via CLI
        for fname in ("delta", "bcj", "shuffle"):
            g = d / f"f_{fname}.gpurar"
            o = d / f"f_{fname}.out"
            rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                                    "--algoritmo", "lzss", "--filtro", fname, "--json"])
            rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            checa(rc == 0 and rc2 == 0 and o.read_bytes() == entrada.read_bytes(),
                  f"CLI lzss --filtro {fname}: roundtrip")
        # progresso em varios chunks
        g = d / "prog.gpurar"
        o = d / "prog.out"
        rc, out, err = rodar(["compress", str(entrada), "-o", str(g), "--algoritmo", "lzss",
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
        ok_prog = (rc == 0 and len(eventos) >= 2 and
                   all(e.get("comando") == "compress" for e in eventos) and
                   all(eventos[i]["feito"] <= eventos[i + 1]["feito"] for i in range(len(eventos) - 1)) and
                   eventos[-1].get("pct") == 100 and eventos[-1].get("feito") == eventos[-1].get("total") == entrada.stat().st_size)
        checa(ok_prog, f"CLI --progresso emite {len(eventos)} eventos monotonicos ate 100%")
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc2 == 0 and o.read_bytes() == entrada.read_bytes(), "CLI progresso: roundtrip ok")
        # erros esperados
        for argv, trecho in (
            (["compress", str(entrada), "-o", str(d / "x.gpurar"), "--algoritmo", "lzh", "--nivel", "1", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x.gpurar"), "--algoritmo", "rle", "--nivel", "1", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x.gpurar"), "--algoritmo", "alg2", "--filtro", "delta", "--json"], "alg1/alg2"),
            (["compress", str(entrada), "-o", str(d / "x.gpurar"), "--algoritmo", "nao_existe", "--json"], "desconhecido"),
        ):
            rc, j, _ = rodar_json(argv)
            checa(rc != 0 and j.get("ok") is False and trecho in j.get("erro", "").lower(),
                  f"CLI erro esperado ({trecho})")
        # alg2/alg1 continuam funcionando
        for alg in ("alg1", "alg2"):
            g = d / f"{alg}.gpurar"
            o = d / f"{alg}.out"
            rc, _j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", alg, "--json"])
            rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            checa(rc == 0 and rc2 == 0 and o.read_bytes() == entrada.read_bytes(),
                  f"CLI {alg}: roundtrip preservado")
        # com gpurar_cuda presente, --motor cuda em codec novo cai para CPU
        suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
        if (RAIZ / "native" / f"gpurar_cuda{suf}").exists():
            g = d / "cuda_rle.gpurar"
            o = d / "cuda_rle.out"
            rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                                    "--algoritmo", "rle", "--motor", "cuda", "--json"])
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o),
                                     "--motor", "cuda", "--json"])
            checa(rc == 0 and rc2 == 0 and j1.get("motor", "").startswith("nativo_cpu") and
                  j2.get("motor", "").startswith("nativo_cpu") and
                  o.read_bytes() == entrada.read_bytes(),
                  "CUDA presente: codec novo usa fallback CPU e roundtrip ok")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
