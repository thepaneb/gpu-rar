"""Testes da Fase 6/Onda 4: formatos legados e contêineres.

Cobre:
- registry/API: codec 28 lzh implementado; API C de contêineres standalone
  (gzip, bzip2, xz, lzma, zstd, brotli, lz4, lzfse, .Z, zpaq, lzh), nomes,
  aliases e detecção por magic;
- LZH/LHA (ID 28): encoder LH5/LH0 próprio, decoder lhasa vendorizado (lhasa
  ISC), fixtures históricas (lh0..lh7, lz5, pm2), níveis/filtros/limites,
  lixo/truncamentos/bytes extras;
- .Z (compress/LZW): encoder/decoder próprios; interoperabilidade com gzip
  (quando disponível) e encoder de referência Python (block/non-block, 9..16
  bits);
- contêineres standalone: roundtrip, níveis, limites, rejeição de extras,
  referências Python (gzip/bz2/lzma/xz/zstd/brotli/lz4), gzip FEXTRA/FNAME/
  FCOMMENT/FHCRC e membros concatenados;
- ZIP leitura métodos 12 (bzip2), 14 (LZMA) e 93 (Zstandard) no Python
  (`gpurar.zipmod.ler_zip`/`ler_zip_gpu`, inclusive fallback nativo) e na CLI
  Rust (`unzip`);
- CLI Rust: `container`, `tar`/`untar` (tar ustar + gzip/bzip2/xz/lzma/zstd/
  brotli/lz4/lzfse), extração segura (path traversal/symlink/limites), JSON e
  erros; `.gpurar`/`codec` com --algoritmo lzh.

Uso: .venv\\Scripts\\python.exe tests\\test_formatos.py
"""

from __future__ import annotations

import bz2
import ctypes
import gzip
import io
import json
import lzma
import os
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
import zlib
from pathlib import Path

try:
    import brotli as _brotli  # type: ignore
except Exception:  # pragma: no cover
    _brotli = None
try:
    import zstandard as _zstandard  # type: ignore
except Exception:  # pragma: no cover
    _zstandard = None
try:
    import lz4.frame as _lz4frame  # type: ignore
except Exception:  # pragma: no cover
    _lz4frame = None

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codecs import filtro_dec, filtro_enc, mini  # noqa: E402

CONTAINER_IDS = {
    1: "gzip", 2: "bzip2", 3: "xz", 4: "lzma", 5: "zstd", 6: "brotli",
    7: "lz4", 8: "lzfse", 9: "z", 10: "zpaq", 11: "lzh",
}
FIXTURES = RAIZ / "tests" / "fixtures" / "lhasa"


class CodecInfo(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32), ("nome", ctypes.c_char * 24),
        ("descricao", ctypes.c_char * 96), ("licenca", ctypes.c_char * 32),
        ("faixa", ctypes.c_int32), ("implementado", ctypes.c_int32),
        ("gpu", ctypes.c_int32), ("nivel_min", ctypes.c_int32),
        ("nivel_max", ctypes.c_int32), ("filtros", ctypes.c_int32),
    ]


def campo(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("utf-8", "replace")


def z_enc_ref(data: bytes, maxbits: int = 16, block: bool = True) -> bytes:
    """Encoder .Z de referência independente (LZW LSB-first, block opcional)."""
    flags = (0x80 if block else 0) | maxbits
    saida = bytearray([0x1F, 0x9D, flags])
    if not data:
        return bytes(saida)
    buf = bytearray()
    acc = 0
    nbits_buf = 0

    def put(code: int, n: int) -> None:
        nonlocal acc, nbits_buf
        acc |= (code & ((1 << n) - 1)) << nbits_buf
        nbits_buf += n
        while nbits_buf >= 8:
            buf.append(acc & 0xFF)
            acc >>= 8
            nbits_buf -= 8

    maxmax = 1 << maxbits
    width = 9
    maxcode = (1 << width) - 1
    free = 257 if block else 256
    dic: dict[tuple[int, int], int] = {}

    def emit(code: int) -> None:
        nonlocal width, maxcode
        put(code, width)
        if free > maxcode and width < maxbits:
            width += 1
            maxcode = maxmax if width == maxbits else (1 << width) - 1

    ent = data[0]
    for c in data[1:]:
        key = (ent, c)
        if key in dic:
            ent = dic[key]
            continue
        emit(ent)
        if free < maxmax:
            dic[key] = free
            free += 1
        elif block:
            put(256, width)
            width = 9
            maxcode = (1 << width) - 1
            free = 257
            dic = {}
        ent = c
    emit(ent)
    if nbits_buf:
        buf.append(acc & 0xFF)
    saida += buf
    return bytes(saida)


def zip_single_entry(nome: str, meth: int, comp: bytes, data: bytes) -> bytes:
    """Monta um ZIP de uma entrada (para testar métodos sem zipfile)."""
    nb = nome.encode("utf-8")
    crc = zlib.crc32(data) & 0xFFFFFFFF
    local = struct.pack(
        "<IHHHHHIIIHH", 0x04034B50, 20, 0x0800, meth, 0, 0, crc,
        len(comp), len(data), len(nb), 0,
    ) + nb + comp
    central = struct.pack(
        "<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0x0800, meth, 0, 0, crc,
        len(comp), len(data), len(nb), 0, 0, 0, 0, 0, 0,
    ) + nb
    eocd = struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, 1, 1, len(central), len(local), 0)
    return local + central + eocd


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    core_path = RAIZ / "native" / f"gpurar_core{suf}"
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
    lib.gpurar_core_container_total.restype = ctypes.c_int
    lib.gpurar_core_container_nome.argtypes = [ctypes.c_int]
    lib.gpurar_core_container_nome.restype = ctypes.c_char_p
    lib.gpurar_core_container_id_por_nome.argtypes = [ctypes.c_char_p]
    lib.gpurar_core_container_id_por_nome.restype = ctypes.c_int
    lib.gpurar_core_container_detectar.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.gpurar_core_container_detectar.restype = ctypes.c_int
    lib.gpurar_core_container_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_container_comprimir.restype = ctypes.c_int
    lib.gpurar_core_container_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_container_descomprimir.restype = ctypes.c_int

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
            raise RuntimeError(f"comp({cid}, nv={nivel}): {erro_core()}")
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

    def ccomp(cid: int, data: bytes, nivel: int = 0) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_container_comprimir(
            cid, data if data else b"\x00", len(data), nivel, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"ccomp({cid}, nv={nivel}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def cdecomp(cid: int, payload: bytes, max_out: int = 64 << 20) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_container_descomprimir(
            cid, payload if payload else b"\x00", len(payload), max_out, None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc != 0:
            raise RuntimeError(f"cdecomp({cid}): {erro_core()}")
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def detectar(data: bytes) -> int:
        return lib.gpurar_core_container_detectar(data if data else b"\x00", len(data))

    def falha(fn, *args) -> bool:
        try:
            fn(*args)
            return False
        except RuntimeError:
            return True

    def falha_zip(fn, *args) -> bool:
        try:
            fn(*args)
            return False
        except (ValueError, RuntimeError):
            return True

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

    rng = random.Random(20261224)
    texto = (b"gpu-rar Fase 6 Onda 4: LZH/LHA, .Z, gzip, tar+codecs e ZIP extras! " * 70 +
             b"0123456789abcdefghijklmnopqrstuvwxyz\n" * 25)
    estruturado = bytes(range(256)) * 6 + b"ABCD" * 80 + b"\x00" * 300
    dados_bcj = (b"\x90\xE8\x10\x00\x00\x00\xE9\xF0\xFF\xFF\xFF\x90" * 20 +
                 b"\x55\x48\x89\xE5\xE8\x00\x00\x00\x00\xC3" * 15 + bytes(range(64)))
    amostras = [
        ("vazio", b""), ("1byte", b"a"), ("8byte", b"abcdefg" * 2),
        ("repetitivo", b"ab" * 400 + b"c" * 600 + b"xyz" * 80),
        ("texto", texto), ("estruturado", estruturado),
        ("aleatorio", rng.randbytes(2500)), ("bcj", dados_bcj),
    ]

    print("[registro/API Onda 4: lzh 28 e contêineres standalone]")
    inf = CodecInfo()
    rc = lib.gpurar_core_codec_info_por_id(28, ctypes.byref(inf))
    checa(rc == 0 and inf.implementado == 1 and campo(inf.nome) == "lzh" and
          inf.faixa == ord("A") and inf.gpu == 0 and inf.nivel_min == 0 and
          inf.nivel_max == 0 and inf.filtros == 0xF and
          lib.gpurar_core_codec_id_por_nome(b"lzh") == 28,
          "lzh (28): implementado, faixa A, gpu=0, sem niveis, filtros 0xF")
    checa(lib.gpurar_core_container_total() == len(CONTAINER_IDS),
          f"container_total = {len(CONTAINER_IDS)}")
    todos_cont = True
    for cid, nome in CONTAINER_IDS.items():
        p = lib.gpurar_core_container_nome(cid)
        got = p.decode() if p else ""
        if got != nome or lib.gpurar_core_container_id_por_nome(nome.encode()) != cid:
            todos_cont = False
    checa(todos_cont, "container_nome/id_por_nome para os 11 formatos")
    checa(lib.gpurar_core_container_id_por_nome(b"gz") == 1 and
          lib.gpurar_core_container_id_por_nome(b"bz2") == 2 and
          lib.gpurar_core_container_id_por_nome(b"zst") == 5 and
          lib.gpurar_core_container_id_por_nome(b"br") == 6 and
          lib.gpurar_core_container_id_por_nome(b"lha") == 11 and
          lib.gpurar_core_container_id_por_nome(b"inexistente") == -1 and
          lib.gpurar_core_container_nome(99) is None,
          "aliases gz/bz2/zst/br/lha e nome invalido")

    print("[LZH/LHA (codec 28): roundtrip, formato, filtros e limites]")
    for rotulo, data in amostras:
        pl = comp(28, data)
        hdr = struct.unpack("<8BQ", pl[:16])
        body = pl[16:]
        ok = hdr[0] == 1 and hdr[1] == 28 and hdr[8] == len(data) and \
            decomp(28, pl, len(data)) == data
        # body tem cabeçalho LHA level 0 + 1 byte terminador NUL
        ok = ok and len(body) >= 25 and body[2:7] in (b"-lh5-", b"-lh0-") and body[-1] == 0
        checa(ok, f"lzh/{rotulo}: roundtrip + header ({len(data)} B -> {len(body)} B, {body[2:7].decode()})")
        if data:
            checa(falha(decomp, 28, pl, len(data) - 1), f"lzh/{rotulo}: max_out menor rejeitado")
    rep = comp(28, texto)
    randp = comp(28, rng.randbytes(4000))
    checa(rep[16 + 2:16 + 7] == b"-lh5-" and randp[16 + 2:16 + 7] == b"-lh0-",
          "lzh: dados repetitivos usam -lh5- e aleatorios usam -lh0-")
    checa(falha(comp, 28, texto, 1), "lzh: nivel 1 rejeitado (sem niveis)")
    for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
        data = dados_bcj if filtro == 2 else texto
        pl = comp(28, data, 0, filtro)
        hdr = struct.unpack("<8BQ", pl[:16])
        checa(hdr[3] == filtro and decomp(28, pl, len(data)) == data,
              f"lzh/filtro {fname}: mini-header + roundtrip")
    # truncamentos e corrupções
    pl = comp(28, texto)
    cortes = sorted({0, 1, 7, 15, 16, 17, 18, 24, 30, len(pl) // 2, len(pl) - 5, len(pl) - 3})
    todos = True
    for k in cortes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            28, pl[:k] if k else b"\x00", k, len(texto), None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc == 0:
            todos = False
            lib.gpurar_core_free(p)
    checa(todos, f"lzh: {len(cortes)} truncamentos rejeitados")
    # byte extra nao-zero rejeitado; terminador NUL extra e' padding aceito
    bad = bytearray(pl)
    bad[16 + 2] ^= 0xFF  # metodo invalido
    checa(falha(decomp, 28, bytes(bad), len(texto)), "lzh: metodo corrompido rejeitado")
    checa(falha(decomp, 28, pl + b"\x01", len(texto)), "lzh: byte extra nao-zero rejeitado")
    bad = bytearray(pl)
    bad[16 + 1] ^= 0x55  # checksum do header level 0
    checa(falha(decomp, 28, bytes(bad), len(texto)), "lzh: checksum de header invalido rejeitado")

    print("[LZH/LHA (codec 28): fixtures historicas do lhasa (lh0..lh7/lz5/pm2)]")
    fixture_casos = [
        ("lha213_lh5.lzh", 18092, 0x4E46F4A1),
        ("lha213_lh0.lzh", 6829, 0xE4690583),
        ("lharc113_lh1.lzh", 18092, 0x4E46F4A1),
        ("lha_unix114i_h0_lh6.lzh", 18092, 0x4E46F4A1),
        ("lha_unix114i_h1_lh7.lzh", 18092, 0x4E46F4A1),
        ("lharc_atari_313a_lz5.lzh", 18092, 0x4E46F4A1),
        ("pmarc2_pm2.pma", 18176, 0x8E2093A7),
        ("lha_os2_208_lfn.lzh", 14, 0xB19B306E),
    ]
    for nome, tam, crc in fixture_casos:
        blob = (FIXTURES / nome).read_bytes()
        try:
            out = decomp(28, mini(28, tam) + blob, tam)
            ok = len(out) == tam and (zlib.crc32(out) & 0xFFFFFFFF) == crc
        except Exception as e:  # noqa: BLE001
            ok = False
            out = b""
            print(f"    erro {nome}: {e}")
        checa(ok, f"lzh fixture {nome}: {tam} B CRC32 {crc:08x}")
    blob = (FIXTURES / "lha213_lh5.lzh").read_bytes()
    checa(falha(decomp, 28, mini(28, 18092) + blob + b"\x7f", 18092),
          "lzh fixture: byte extra nao-zero apos arquivo rejeitado")
    checa(falha(decomp, 28, mini(28, 18091) + blob, 18091),
          "lzh fixture: tamanho esperado divergente rejeitado")

    print("[.Z (compress/LZW): encoder/decoder proprios e referencias]")
    for data in (b"", b"a", b"abracadabra " * 500, bytes(7000),
                 rng.randbytes(1800), texto * 2):
        for maxbits, block in ((9, True), (12, True), (16, True), (16, False)):
            ref = z_enc_ref(data, maxbits=maxbits, block=block)
            try:
                out = cdecomp(9, ref)
                ok = out == data
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f"    erro .Z ref maxbits={maxbits} block={block}: {e}")
            checa(ok, f".Z ref (maxbits={maxbits}, block={int(block)}): core decodifica ({len(data)} B)")
        pl = ccomp(9, data)
        checa(pl[:3] == b"\x1f\x9d\x90" and cdecomp(9, pl) == data,
              f".Z: core roundtrip ({len(data)} B -> {len(pl)} B)")
        if data:
            try:
                cdecomp(9, pl, len(data) - 1)
                ok_lim = False
            except RuntimeError:
                ok_lim = True
            checa(ok_lim, f".Z: max_out menor rejeitado ({len(data)} B)")
    gz_bin = shutil.which("gzip")
    if not gz_bin and sys.platform == "win32":
        cand = Path(r"C:\Program Files\Git\usr\bin\gzip.exe")
        if cand.exists():
            gz_bin = str(cand)
    if gz_bin:
        ok_gz = True
        with tempfile.TemporaryDirectory(prefix="gpurar_z_") as td:
            for i, data in enumerate((texto, bytes(5000), rng.randbytes(1200), b"")):
                p = Path(td) / f"t{i}.Z"
                p.write_bytes(ccomp(9, data))
                r = subprocess.run([gz_bin, "-dc", str(p)], capture_output=True)
                if r.returncode != 0 or r.stdout != data:
                    ok_gz = False
        checa(ok_gz, "gzip -dc (referencia independente) decodifica nosso .Z")
    else:
        print("  OK  gzip CLI ausente; interop do encoder .Z pulado (roundtrip/ref Python validam)")
    checa(falha(cdecomp, 9, b"\x1f\x9d\x88" + bytes(10)),
          ".Z: maxbits invalido (8) rejeitado")
    checa(falha(cdecomp, 9, b"nao e Z"), ".Z: magic invalido rejeitado")

    print("[conteineres standalone: roundtrip, deteccao, niveis e limites]")
    for cid, nome in CONTAINER_IDS.items():
        for rotulo, data in (("vazio", b""), ("1B", b"x"), ("texto", texto[:7000]),
                             ("aleatorio", rng.randbytes(1800))):
            try:
                blob = ccomp(cid, data)
                out = cdecomp(cid, blob)
                ok = out == data
            except Exception as e:  # noqa: BLE001
                ok = False
                blob = b""
                print(f"    erro {nome}/{rotulo}: {e}")
            checa(ok, f"{nome}/{rotulo}: container roundtrip ({len(data)} B -> {len(blob)} B)")
            if rotulo == "texto":
                det = detectar(blob)
                if nome == "brotli":
                    checa(det == -1, "brotli: sem magic (deteccao exige extensao .br)")
                else:
                    checa(det == cid, f"{nome}: detectado por magic (id {det})")
                if data:
                    checa(falha(cdecomp, cid, blob, len(data) - 1),
                          f"{nome}: max_out menor rejeitado")
                if nome != "z":
                    checa(falha(cdecomp, cid, blob + b"\x01", 64 << 20),
                          f"{nome}: byte extra rejeitado")
    # niveis validos/invalidos
    for cid, nome, nv_ok, nv_bad in (
        (1, "gzip", 9, 10), (2, "bzip2", 9, 10), (3, "xz", 9, 10),
        (4, "lzma", 9, 10), (5, "zstd", 19, 20), (6, "brotli", 11, 12),
        (7, "lz4", 4, 13), (8, "lzfse", 0, 1), (9, "z", 0, 1),
        (10, "zpaq", 5, 6), (11, "lzh", 0, 1),
    ):
        ok_nv = cdecomp(cid, ccomp(cid, texto[:3000], nv_ok)) == texto[:3000]
        checa(ok_nv and falha(ccomp, cid, texto[:3000], nv_bad),
              f"{nome}: nivel {nv_ok} ok e nivel {nv_bad} rejeitado")
    checa(falha(ccomp, 0, b"x"), "container id 0 invalido rejeitado")
    checa(falha(ccomp, 99, b"x"), "container id 99 invalido rejeitado")
    checa(detectar(rng.randbytes(200)) == -1, "deteccao: dados aleatorios = -1")

    print("[gzip/bzip2/xz/lzma: referencias Python, membros concatenados e corrupcoes]")
    # gzip referencia + concat + header com FEXTRA/FNAME/FCOMMENT/FHCRC
    pg = gzip.compress(texto)
    checa(cdecomp(1, pg) == texto, "gzip: core le stream gzip.compress")
    gz_our = ccomp(1, texto)
    checa(gzip.decompress(gz_our) == texto, "gzip: gzip.decompress le nosso stream")
    dois = gzip.compress(texto[:3000]) + gzip.compress(texto[3000:])
    checa(cdecomp(1, dois) == texto, "gzip: membros concatenados")
    # header manual com flags
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    rawdef = co.compress(texto) + co.flush()
    flg = 0x02 | 0x04 | 0x08 | 0x10
    hdr = bytearray(b"\x1f\x8b\x08" + bytes([flg]) + b"\x00\x00\x00\x00\x00\xff")
    extra = b"\x01\x00A"
    hdr += struct.pack("<H", len(extra)) + extra + b"nome.txt\x00" + b"comentario\x00"
    hdr += struct.pack("<H", zlib.crc32(hdr) & 0xFFFF)
    custom = bytes(hdr) + rawdef + struct.pack("<II", zlib.crc32(texto) & 0xFFFFFFFF, len(texto))
    checa(cdecomp(1, custom) == texto, "gzip: FEXTRA+FNAME+FCOMMENT+FHCRC aceitos")
    bad = bytearray(custom)
    bad[len(hdr) - 1] ^= 0xFF
    checa(falha(cdecomp, 1, bytes(bad)), "gzip: FHCRC invalido rejeitado")
    bad = bytearray(gz_our)
    bad[-8] ^= 0xFF
    checa(falha(cdecomp, 1, bytes(bad)), "gzip: CRC32 invalido rejeitado")
    bad = bytearray(gz_our)
    bad[-4] ^= 0xFF
    checa(falha(cdecomp, 1, bytes(bad)), "gzip: ISIZE invalido rejeitado")
    # bzip2
    pb = bz2.compress(texto)
    checa(cdecomp(2, pb) == texto, "bzip2: core le stream bz2.compress")
    bz_our = ccomp(2, texto)
    checa(bz2.decompress(bz_our) == texto, "bzip2: bz2.decompress le nosso stream")
    pbc = bz2.compress(texto[:2500]) + bz2.compress(texto[2500:])
    checa(cdecomp(2, pbc) == texto, "bzip2: membros concatenados")
    bad = bytearray(bz_our)
    bad[len(bad) // 2] ^= 0xFF
    checa(falha(cdecomp, 2, bytes(bad)), "bzip2: stream corrompido rejeitado")
    # xz / lzma
    for chk, cnome in ((lzma.CHECK_NONE, "None"), (lzma.CHECK_CRC32, "CRC32"),
                       (lzma.CHECK_CRC64, "CRC64"), (lzma.CHECK_SHA256, "SHA256")):
        px = lzma.compress(texto, format=lzma.FORMAT_XZ, check=chk)
        checa(cdecomp(3, px) == texto, f"xz: core le stream Python check {cnome}")
    xz_our = ccomp(3, texto)
    checa(lzma.decompress(xz_our, format=lzma.FORMAT_XZ) == texto,
          "xz: lzma.decompress le nosso stream")
    bad = bytearray(xz_our)
    bad[len(bad) // 2] ^= 0xFF
    checa(falha(cdecomp, 3, bytes(bad)), "xz: stream corrompido rejeitado")
    pl = lzma.compress(texto, format=lzma.FORMAT_ALONE)
    checa(pl[5:13] == b"\xff" * 8 and cdecomp(4, pl) == texto,
          "lzma: core le LZMA-alone Python (tamanho desconhecido no header)")
    lm_our = ccomp(4, texto)
    checa(lzma.decompress(lm_our, format=lzma.FORMAT_ALONE) == texto,
          "lzma: lzma.decompress le nosso LZMA-alone")
    bad = bytearray(lm_our)
    bad[-5] ^= 0xFF
    checa(falha(cdecomp, 4, bytes(bad)), "lzma: stream corrompido rejeitado")

    print("[zstd/brotli/lz4: interop com bibliotecas Python quando presentes]")
    if _zstandard is not None:
        zs = _zstandard.ZstdCompressor(level=5).compress(texto)
        checa(cdecomp(5, zs) == texto, "zstd: core le frame zstandard (nv5)")
        zs_our = ccomp(5, texto, 5)
        checa(_zstandard.ZstdDecompressor().decompress(zs_our) == texto,
              "zstd: zstandard le nosso frame")
        dois = _zstandard.ZstdCompressor(level=3).compress(texto[:2000]) + \
            _zstandard.ZstdCompressor(level=3).compress(texto[2000:])
        try:
            ok_conc = cdecomp(5, dois) == texto
        except Exception:  # noqa: BLE001
            ok_conc = False
        checa(ok_conc, "zstd: frames concatenados")
        bad = bytearray(zs_our)
        bad[0] ^= 0xFF
        checa(falha(cdecomp, 5, bytes(bad)), "zstd: magic/frame corrompido rejeitado")
        checa(falha(cdecomp, 5, zs_our[:-2]), "zstd: frame truncado rejeitado")
    else:
        print("  OK  zstandard Python ausente; interop zstd pulado (roundtrip/limites validam)")
    if _brotli is not None:
        br = _brotli.compress(texto)
        checa(cdecomp(6, br) == texto, "brotli: core le stream do pacote brotli")
        br_our = ccomp(6, texto)
        checa(_brotli.decompress(br_our) == texto, "brotli: pacote brotli le nosso stream")
        bad = bytearray(br_our)
        bad[len(bad) // 2] ^= 0xFF
        checa(falha(cdecomp, 6, bytes(bad)), "brotli: stream corrompido rejeitado")
    else:
        print("  OK  brotli Python ausente; interop brotli pulado")
    if _lz4frame is not None:
        lz = _lz4frame.compress(texto)
        checa(cdecomp(7, lz) == texto, "lz4 frame: core le frame do lz4.frame")
        lz_our = ccomp(7, texto)
        checa(_lz4frame.decompress(lz_our) == texto, "lz4 frame: lz4.frame le nosso frame")
        bad = bytearray(lz_our)
        bad[len(bad) // 2] ^= 0xFF
        checa(falha(cdecomp, 7, bytes(bad)), "lz4 frame: frame corrompido rejeitado")
    else:
        print("  OK  lz4.frame Python ausente; interop lz4 pulado (roundtrip/limites validam)")
    # lzfse/zpaq: limites/truncamentos
    for cid, nome in ((8, "lzfse"), (10, "zpaq")):
        blob = ccomp(cid, texto)
        checa(falha(cdecomp, cid, blob[:-1], 64 << 20), f"{nome}: truncado rejeitado")
        bad = bytearray(blob)
        bad[0] ^= 0xFF
        checa(falha(cdecomp, cid, bytes(bad), 64 << 20), f"{nome}: magic/corrompido rejeitado")
    checa(detectar(ccomp(9, b"x")) == 9 and detectar(ccomp(10, b"x")) == 10 and
          detectar(ccomp(11, b"x")) == 11, ".Z/zpaq/lzh detectados por magic")

    print("[CLI Rust: container (auto por extensao/magic, JSON e erros)]")
    with tempfile.TemporaryDirectory(prefix="gpurar_cont_") as td:
        d = Path(td)
        entrada = d / "entrada.bin"
        entrada.write_bytes(texto)
        for cid, nome in CONTAINER_IDS.items():
            ext = {"gzip": "gz", "bzip2": "bz2", "zstd": "zst", "brotli": "br"}.get(nome, nome)
            arq = d / f"x.{ext}"
            out = d / f"x.{ext}.out"
            rc, j, _ = rodar_json(["container", "compress", str(entrada), "-o", str(arq),
                                   "--formato", "auto", "--json"])
            rc2, j2, _ = rodar_json(["container", "decompress", str(arq), "-o", str(out),
                                     "--formato", "auto", "--json"])
            ok = rc == 0 and j.get("ok") is True and j.get("formato") == nome and \
                j.get("formato_id") == cid and rc2 == 0 and j2.get("ok") is True and \
                j2.get("formato") == nome and out.exists() and out.read_bytes() == texto
            checa(ok, f"CLI container {nome}: auto compress/decompress + JSON")
        # extensao default sem -o e nivel
        rc, j, _ = rodar_json(["container", "compress", str(entrada), "--formato", "zstd",
                               "--nivel", "7", "--json"])
        auto = d / "entrada.bin.zst"
        checa(rc == 0 and j.get("formato") == "zstd" and j.get("nivel") == 7 and
              auto.exists() and cdecomp(5, auto.read_bytes()) == texto,
              "CLI container zstd nv7: saida padrao entrada.bin.zst")
        # decompress sem -o remove extensao
        rc, j, _ = rodar_json(["container", "decompress", str(auto), "--json"])
        sem = d / "entrada.bin"
        checa(rc == 0 and j.get("ok") is True and sem.exists() and sem.read_bytes() == texto,
              "CLI container decompress sem -o remove extensao")
        # erros esperados
        for argv, trecho in (
            (["container", "compress", str(entrada), "--formato", "auto", "--json"], "informe -o"),
            (["container", "compress", str(entrada), "-o", str(d / "x.foo"), "--formato", "auto", "--json"], "formato"),
            (["container", "compress", str(entrada), "-o", str(d / "x.xz"), "--formato", "xz", "--nivel", "10", "--json"], "nivel"),
            (["container", "decompress", str(entrada), "--formato", "gzip", "--json"], "gzip"),
            (["container", "compress", str(entrada), "-o", str(d / "x.tar"), "--formato", "tar", "--json"], "tar"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "rle", "--formato", "gzip", "--json"], "--formato"),
        ):
            rc, j, _ = rodar_json(argv)
            checa(rc != 0 and j.get("ok") is False and trecho in j.get("erro", "").lower(),
                  f"CLI container erro esperado ({trecho}): {j.get('erro', '')[:70]}")
        # .gpurar e payload com lzh (ID 28)
        g = d / "lzh.gpurar"
        o = d / "lzh.out"
        rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", "lzh",
                                "--filtro", "delta", "--json"])
        rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        blob = g.read_bytes() if g.exists() else b""
        checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and
              o.read_bytes() == texto and len(blob) >= 8 and blob[:6] == b"GPURAR" and blob[7] == 28,
              "CLI .gpurar com algoritmo lzh (ID 28) + filtro delta")
        p = d / "lzh.payload"
        o2 = d / "lzh.payload.out"
        rc, j1, _ = rodar_json(["codec", "compress", str(entrada), "-o", str(p),
                                "--algoritmo", "lzh", "--filtro", "shuffle", "--json"])
        rc2, j2, _ = rodar_json(["codec", "decompress", str(p), "-o", str(o2),
                                 "--algoritmo", "lzh", "--json"])
        checa(rc == 0 and rc2 == 0 and j2.get("ok") is True and
              o2.read_bytes() == texto and p.read_bytes()[:2] == b"\x01\x1c",
              "CLI codec payload lzh + filtro shuffle")

    print("[ZIP leitura: metodos 12 bzip2, 14 LZMA e 93 Zstandard]")
    from gpurar import zipmod
    dados_zip = {
        "a.txt": texto[:4000], "dir/b.bin": bytes(range(256)) * 10, "vazio": b"",
    }
    metodos_zip = [(zipfile.ZIP_STORED, "stored"), (zipfile.ZIP_DEFLATED, "deflate"),
                   (zipfile.ZIP_BZIP2, "bzip2"), (zipfile.ZIP_LZMA, "lzma")]
    if hasattr(zipfile, "ZIP_ZSTANDARD"):
        metodos_zip.append((zipfile.ZIP_ZSTANDARD, "zstd"))
    for comp_t, nome in metodos_zip:
        bio = io.BytesIO()
        try:
            with zipfile.ZipFile(bio, "w", compression=comp_t) as zf:
                for k, v in dados_zip.items():
                    zf.writestr(k, v)
        except Exception as e:  # noqa: BLE001
            print(f"  OK  zipfile sem suporte a {nome} ({e}); pulado")
            continue
        blob = bio.getvalue()
        checa(zipmod.ler_zip(blob) == dados_zip and zipmod.ler_zip_gpu(blob) == dados_zip,
              f"zipmod.ler_zip/ler_zip_gpu: ZIP {nome} do zipfile")
    # method 93 sintetico (funciona em Python 3.12 sem compression.zstd via fallback nativo)
    comp_zstd = ccomp(5, dados_zip["a.txt"])
    zip93 = zip_single_entry("a.txt", 93, comp_zstd, dados_zip["a.txt"])
    try:
        ok93 = zipmod.ler_zip(zip93) == {"a.txt": dados_zip["a.txt"]} and \
            zipmod.ler_zip_gpu(zip93) == {"a.txt": dados_zip["a.txt"]}
    except Exception as e:  # noqa: BLE001
        ok93 = False
        print(f"    erro zip93: {e}")
    checa(ok93, "zipmod: ZIP metodo 93 sintetico (Zstandard)")
    zraw = zipmod._zstd_nativo(comp_zstd, len(dados_zip["a.txt"]))
    checa(zraw == dados_zip["a.txt"], "zipmod._zstd_nativo: fallback ctypes do codec 17")
    # CRC errado / criptografado / metodo desconhecido rejeitados
    bad = bytearray(zip93)
    bad[14] ^= 0xFF  # CRC no header local
    co = bad.find(b"PK\x01\x02")
    bad[co + 16] ^= 0xFF  # CRC no diretorio central (autoritativo)
    checa(falha_zip(zipmod.ler_zip, bytes(bad)), "zipmod: CRC32 divergente rejeitado")
    enc = zip_single_entry("a.txt", 8, zlib.compress(dados_zip["a.txt"])[2:-4], dados_zip["a.txt"])
    bad = bytearray(enc)
    # flag bit 0 (criptografado) no header local (offset 6) e central
    bad[6] |= 1
    co = bad.find(b"PK\x01\x02")
    bad[co + 8] |= 1
    checa(falha_zip(zipmod.ler_zip, bytes(bad)), "zipmod: entrada criptografada rejeitada")
    desconhecido = zip_single_entry("a.txt", 77, b"\x00\x01\x02", dados_zip["a.txt"])
    checa(falha_zip(zipmod.ler_zip, desconhecido),
          "zipmod: metodo ZIP desconhecido rejeitado")

    print("[CLI Rust: unzip metodos 12/14/93, deteccao de erros e JSON]")
    with tempfile.TemporaryDirectory(prefix="gpurar_uzip_") as td:
        d = Path(td)
        zips = {}
        for comp_t, nome in ((zipfile.ZIP_BZIP2, "bz2"), (zipfile.ZIP_LZMA, "lzma")):
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w", compression=comp_t) as zf:
                for k, v in dados_zip.items():
                    zf.writestr(k, v)
            zips[nome] = bio.getvalue()
        zips["zstd"] = zip_single_entry("a.txt", 93, comp_zstd, dados_zip["a.txt"])
        esperado = {"bz2": dados_zip, "lzma": dados_zip,
                    "zstd": {"a.txt": dados_zip["a.txt"]}}
        for nome, blob in zips.items():
            zp = d / f"m_{nome}.zip"
            zp.write_bytes(blob)
            od = d / f"out_{nome}"
            rc, j, _ = rodar_json(["unzip", str(zp), "-o", str(od), "--json"])
            ok = rc == 0 and j.get("ok") is True
            for k, v in esperado[nome].items():
                if not (od / k).exists() or (od / k).read_bytes() != v:
                    ok = False
            checa(ok, f"CLI unzip: metodo {nome} extraido com sucesso")
        # criptografado rejeitado
        zp = d / "enc.zip"
        zp.write_bytes(bad)
        rc, j, _ = rodar_json(["unzip", str(zp), "-o", str(d / "out_enc"), "--json"])
        checa(rc != 0 and j.get("ok") is False and "criptograf" in j.get("erro", "").lower(),
              "CLI unzip: entrada criptografada rejeitada")
        # caminho inseguro no ZIP rejeitado
        inseguro = zip_single_entry("../evil.txt", 0, b"x", b"x")
        zp = d / "inseguro.zip"
        zp.write_bytes(inseguro)
        rc, j, _ = rodar_json(["unzip", str(zp), "-o", str(d / "out_ins"), "--json"])
        checa(rc != 0 and j.get("ok") is False and "inseguro" in j.get("erro", "").lower(),
              "CLI unzip: caminho ../ rejeitado")

    print("[CLI Rust: tar/untar com codecs, tarfile, seguranca e limites]")
    with tempfile.TemporaryDirectory(prefix="gpurar_tar_") as td:
        d = Path(td)
        f1 = d / "a.txt"
        f2 = d / "b.bin"
        vazio = d / "vazio.dat"
        f1.write_bytes(texto[:5000] + bytes(700))
        f2.write_bytes(bytes(range(256)) * 20)
        vazio.write_bytes(b"")
        for outname, fmt in (
            ("arq.tar", "auto"), ("arq.tar.gz", "auto"), ("arq.tar.bz2", "auto"),
            ("arq.tar.xz", "auto"), ("arq.tar.zst", "auto"), ("arq.tar.br", "auto"),
            ("arq.tar.lz4", "auto"), ("arq.tar.lzfse", "auto"), ("arq.tar.lzma", "auto"),
            ("forcado.bin", "gzip"),
        ):
            tp = d / outname
            rc, j1, _ = rodar_json(["tar", str(f1), str(f2), str(vazio), "-o", str(tp),
                                    "--formato", fmt, "--json"])
            ud = d / ("u_" + outname.replace(".", "_"))
            rc2, j2, _ = rodar_json(["untar", str(tp), "-o", str(ud), "--json"])
            ok = rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and \
                (ud / "a.txt").read_bytes() == f1.read_bytes() and \
                (ud / "b.bin").read_bytes() == f2.read_bytes() and \
                (ud / "vazio.dat").read_bytes() == b""
            checa(ok, f"CLI tar/untar {outname} (formato pedido {fmt})")
        # nosso tar lido por tarfile
        tp = d / "arq.tar"
        with tarfile.open(tp, "r:") as tf:
            nomes = sorted(m.name for m in tf.getmembers())
            lidos = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
        checa(nomes == ["a.txt", "b.bin", "vazio.dat"] and lidos["a.txt"] == f1.read_bytes() and
              lidos["b.bin"] == f2.read_bytes(),
              "tarfile Python le nosso tar ustar")
        # tarfile Python (com diretorio) lido por untar
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            td_info = tarfile.TarInfo("pasta")
            td_info.type = tarfile.DIRTYPE
            tf.addfile(td_info)
            ti = tarfile.TarInfo("pasta/x.txt")
            ti.size = 1234
            tf.addfile(ti, io.BytesIO(b"Z" * 1234))
        py_tar = d / "py.tar.gz"
        py_tar.write_bytes(gzip.compress(bio.getvalue()))
        ud = d / "u_py"
        rc, j, _ = rodar_json(["untar", str(py_tar), "-o", str(ud), "--json"])
        checa(rc == 0 and j.get("ok") is True and (ud / "pasta" / "x.txt").read_bytes() == b"Z" * 1234,
              "untar: tar.gz criado pelo tarfile Python (com diretorio)")
        # auto pela extensao .tar.gz sem -o (pasta padrao)
        rc, j, _ = rodar_json(["untar", str(d / "arq.tar.gz"), "-o", str(d / "u_auto"), "--json"])
        checa(rc == 0 and (d / "u_auto" / "a.txt").exists(), "untar auto gzip ok")
        # seguranca: path traversal
        for rotulo, membro in (
            ("../evil.txt", tarfile.REGTYPE),
            ("/abs.txt", tarfile.REGTYPE),
            ("link", tarfile.SYMTYPE),
        ):
            bio = io.BytesIO()
            with tarfile.open(fileobj=bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                ti = tarfile.TarInfo(rotulo)
                ti.type = membro
                if membro == tarfile.SYMTYPE:
                    ti.linkname = "../fora"
                    ti.size = 0
                    tf.addfile(ti)
                else:
                    dados_m = b"malicioso"
                    ti.size = len(dados_m)
                    tf.addfile(ti, io.BytesIO(dados_m))
            maus = d / ("mal_" + rotulo.replace("/", "_").replace(".", "_") + ".tar")
            maus.write_bytes(bio.getvalue())
            ud = d / ("out_" + rotulo.replace("/", "_").replace(".", "_"))
            rc, j, _ = rodar_json(["untar", str(maus), "-o", str(ud), "--json"])
            invalido = not (d / "evil.txt").exists() and not (d / "abs.txt").exists()
            checa(rc != 0 and j.get("ok") is False and invalido,
                  f"untar: entrada maliciosa rejeitada ({rotulo})")
        # tar corrompido (checksum) e truncado e lixo apos bloco zero
        bom = (d / "arq.tar").read_bytes()
        bad = bytearray(bom)
        bad[0] ^= 0xFF
        mau = d / "bad_checksum.tar"
        mau.write_bytes(bytes(bad))
        rc, j, _ = rodar_json(["untar", str(mau), "-o", str(d / "out_bad"), "--json"])
        checa(rc != 0 and "checksum" in j.get("erro", "").lower(),
              "untar: checksum invalido rejeitado")
        mau = d / "trunc.tar"
        mau.write_bytes(bom[:-700])
        rc, j, _ = rodar_json(["untar", str(mau), "-o", str(d / "out_trunc"), "--json"])
        checa(rc != 0 and j.get("ok") is False, "untar: tar truncado rejeitado")
        mau = d / "lixo.tar"
        mau.write_bytes(bom + b"\x01" * 512)
        rc, j, _ = rodar_json(["untar", str(mau), "-o", str(d / "out_lixo"), "--json"])
        checa(rc != 0 and j.get("ok") is False, "untar: lixo nao-zero apos bloco final rejeitado")
        # limite de extracao
        grande = d / "grande.bin"
        grande.write_bytes(b"\x00" * (1200 * 1024))
        tp = d / "grande.tar"
        rc, j, _ = rodar_json(["tar", str(grande), "-o", str(tp), "--json"])
        rc2, j2, _ = rodar_json(["untar", str(tp), "-o", str(d / "out_grande"),
                                 "--limite-mib", "1", "--json"])
        checa(rc == 0 and rc2 != 0 and "limite" in j2.get("erro", "").lower(),
              "untar: --limite-mib 1 rejeita tar de 1.2 MiB")
        # erros de CLI
        for argv, trecho in (
            (["untar", str(tp), "-o", str(d / "x"), "--formato", "inexistente", "--json"], "formato"),
            (["tar", str(f1), "-o", str(d / "x.foo"), "--formato", "auto", "--json"], "formato"),
            (["tar", str(d), "-o", str(d / "x.tar"), "--json"], "apenas arquivos regulares"),
        ):
            rc, j, _ = rodar_json(argv)
            checa(rc != 0 and j.get("ok") is False and trecho in j.get("erro", "").lower(),
                  f"CLI tar/untar erro esperado ({trecho}): {j.get('erro', '')[:70]}")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
