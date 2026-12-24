"""Testes da Fase 6/Onda 3: codecs de alto razao (Brotli, LZMA, LZMA2/xz,
bzip2, PPMd var.I e ZPAQ).

Valida:
- registry/API C: IDs 18 (brotli), 19 (lzma), 20 (lzma2/xz), 21 (bzip2),
  22 (ppmd) e 23 (zpaq) implementados, niveis, filtros, mini-header e limites;
- roundtrip em vazio/1 B/8 B/repetitivo/texto/estruturado/aleatorio/BCJ,
  niveis, filtros delta/bcj/shuffle, `max_out` menor e truncamentos;
- interoperabilidade com as referencias Python (stdlib `lzma` e `bz2`) nos
  dois sentidos para LZMA-alone, LZMA2/xz (checks None/CRC32/CRC64/SHA256) e
  bzip2; pacote `brotli` quando instalado (opcional; CI usa roundtrip/formato);
- formatos: Brotli RFC 7932, LZMA-alone header 13 B, xz header/block/index/
  footer + CRC64, bzip2 BZh, PPMd header interno (3 B) e ZPAQ bloco nivel 2;
- CLI Rust: codecs --json, .gpurar com --algoritmo/--nivel/--filtro, JSON,
  progresso e erros esperados.

Uso: .venv\\Scripts\\python.exe tests\\test_codecs_alto.py
"""

from __future__ import annotations

import bz2
import ctypes
import json
import lzma
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import brotli as _brotli  # type: ignore
except Exception:  # pragma: no cover - opcional
    _brotli = None

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codecs import filtro_dec, filtro_enc, mini  # noqa: E402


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


def vli_enc(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def vli_dec(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def xz_multiblock(parts: list[bytes], check: int) -> bytes:
    """Monta um stream .xz valido com um bloco por parte (para testar o
    parser de multiplos blocos/indice do decoder)."""
    import zlib
    streams = [lzma.compress(p, format=lzma.FORMAT_XZ, check=check) for p in parts]
    blocks = []
    recs = []
    for s in streams:
        idx_size = (int.from_bytes(s[-8:-4], "little") + 1) * 4
        idx_start = len(s) - 12 - idx_size
        blocks.append(s[12:idx_start])
        idx = s[idx_start:len(s) - 12]
        pos = 2  # indicador 0 + contagem 1 (streams de 1 bloco)
        unpad, pos = vli_dec(idx, pos)
        unpack, pos = vli_dec(idx, pos)
        recs.append((unpad, unpack))
    hdr = streams[0][:12]
    idx = bytearray([0]) + vli_enc(len(recs))
    for unpad, unpack in recs:
        idx += vli_enc(unpad) + vli_enc(unpack)
    while len(idx) % 4:
        idx.append(0)
    idx += zlib.crc32(idx).to_bytes(4, "little")
    backward = (len(idx) // 4) - 1
    fields = backward.to_bytes(4, "little") + bytes([0, check & 0x0F])
    footer = zlib.crc32(fields).to_bytes(4, "little") + fields + b"YZ"
    out = hdr + b"".join(blocks) + bytes(idx) + footer
    if lzma.decompress(out) != b"".join(parts):
        raise ValueError("multi-bloco xz invalido")
    return out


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

    print("[registro Onda 3]")
    infos = {
        18: ("brotli", 1, 11), 19: ("lzma", 1, 9), 20: ("lzma2", 1, 9),
        21: ("bzip2", 1, 9), 22: ("ppmd", 1, 5), 23: ("zpaq", 1, 5),
    }
    for cid, (nome, nmin, nmax) in infos.items():
        inf = CodecInfo()
        rc = lib.gpurar_core_codec_info_por_id(cid, ctypes.byref(inf))
        gpu_esp = 1 if cid == 21 else 0
        checa(rc == 0 and inf.implementado == 1 and campo(inf.nome) == nome and
              inf.faixa == ord("A") and inf.gpu == gpu_esp and
              inf.nivel_min == nmin and inf.nivel_max == nmax and
              inf.filtros == 0xF and lib.gpurar_core_codec_id_por_nome(nome.encode()) == cid,
              f"codec {cid} {nome}: implementado, faixa A, gpu={gpu_esp}, niveis {nmin}..{nmax}, filtros 0xF")
    inf = CodecInfo()
    lib.gpurar_core_codec_info_por_id(28, ctypes.byref(inf))
    checa(inf.implementado == 1 and campo(inf.nome) == "lzh" and
          inf.faixa == ord("A") and inf.gpu == 0 and
          inf.nivel_min == 0 and inf.nivel_max == 0 and inf.filtros == 0xF and
          lib.gpurar_core_codec_id_por_nome(b"lzh") == 28,
          "lzh (28): implementado na Onda 4 (faixa A, gpu=0, sem niveis, filtros 0xF)")

    rng = random.Random(20261223)
    texto = (b"gpu-rar Fase 6 Onda 3: Brotli LZMA LZMA2/xz bzip2 PPMd ZPAQ alto razao! " * 40 +
             b"0123456789abcdefghijklmnopqrstuvwxyz\n" * 15)
    estruturado = bytes(range(256)) * 7 + b"ABCD" * 70 + b"\x00" * 220
    dados_bcj = (b"\x90\xE8\x10\x00\x00\x00\xE9\xF0\xFF\xFF\xFF\x90" * 20 +
                 b"\x55\x48\x89\xE5\xE8\x00\x00\x00\x00\xC3" * 15 + bytes(range(64)))
    amostras = [
        ("vazio", b""), ("1byte", b"a"), ("8byte", b"abcdefg" * 2),
        ("repetitivo", b"ab" * 150 + b"c" * 200 + b"xyz" * 40),
        ("texto", texto), ("estruturado", estruturado),
        ("aleatorio", rng.randbytes(1500)), ("bcj", dados_bcj),
    ]
    nomes = {18: "brotli", 19: "lzma", 20: "lzma2", 21: "bzip2", 22: "ppmd", 23: "zpaq"}
    niveis_por_codec = {
        18: [0, 1, 6, 11], 19: [0, 1, 6, 9], 20: [0, 1, 6, 9],
        21: [0, 1, 9], 22: [0, 1, 3, 5], 23: [0, 1, 3, 5],
    }

    def dec_ref(cid: int, body: bytes, data: bytes) -> bool:
        if cid == 18:
            if _brotli is None:
                return len(body) >= 1
            try:
                return _brotli.decompress(body) == data
            except Exception:  # noqa: BLE001
                return False
        if cid == 19:
            try:
                return lzma.decompress(body, format=lzma.FORMAT_ALONE) == data
            except Exception:  # noqa: BLE001
                return False
        if cid == 20:
            try:
                return lzma.decompress(body, format=lzma.FORMAT_XZ) == data
            except Exception:  # noqa: BLE001
                return False
        if cid == 21:
            try:
                return bz2.decompress(body) == data
            except Exception:  # noqa: BLE001
                return False
        return True

    def enc_ref(cid: int, data: bytes) -> bytes:
        if cid == 18:
            assert _brotli is not None
            return _brotli.compress(data)
        if cid == 19:
            return lzma.compress(data, format=lzma.FORMAT_ALONE)
        if cid == 20:
            return lzma.compress(data, format=lzma.FORMAT_XZ)
        if cid == 21:
            return bz2.compress(data)
        raise ValueError("sem ref")

    print("[codecs de alto razao: API C, niveis, filtros, formatos e limites]")
    for cid, nome in nomes.items():
        for rotulo, data in amostras:
            payload = comp(cid, data)
            hdr = struct.unpack("<8BQ", payload[:16])
            body = payload[16:]
            if rotulo == "texto":
                checa(hdr[0] == 1 and hdr[1] == cid and hdr[8] == len(data),
                      f"{nome}: mini-header valido")
            ok = decomp(cid, payload, len(data)) == data
            if cid in (18, 19, 20, 21):
                if cid == 18 and _brotli is None:
                    ok = ok and len(body) >= 1
                else:
                    ok = ok and dec_ref(cid, body, data)
            checa(ok, f"{nome}/{rotulo}: roundtrip + formato/referencia ({len(data)} B -> {len(body)} B)")
            if cid in (18, 19, 20, 21):
                if cid == 18 and _brotli is None:
                    if rotulo == "texto":
                        print("  OK  brotli: pacote Python ausente; cross-check reverso pulado")
                else:
                    refb = enc_ref(cid, data)
                    try:
                        ok_ref = decomp(cid, mini(cid, len(data)) + refb, len(data)) == data
                    except Exception:  # noqa: BLE001
                        ok_ref = False
                    checa(ok_ref, f"{nome}/{rotulo}: core le stream gerado pela referencia Python")
            if data:
                try:
                    decomp(cid, payload, len(data) - 1)
                    checa(False, f"{nome}/{rotulo}: max_out menor deveria falhar")
                except RuntimeError:
                    pass
            if rotulo == "texto" and len(payload) > 17:
                cortes = sorted({0, 1, 7, 15, 16, 17, 18, len(payload) // 2, len(payload) - 5,
                                 len(payload) - 1})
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

        for nv in niveis_por_codec[cid]:
            pl = comp(cid, texto, nv)
            ok = decomp(cid, pl, len(texto)) == texto
            if cid in (18, 19, 20, 21) and not (cid == 18 and _brotli is None):
                ok = ok and dec_ref(cid, pl[16:], texto)
            checa(ok, f"{nome}: nivel {nv} roundtrip")
        bad_levels = {18: (12, 99), 19: (10, 99), 20: (10, 99), 21: (10, 99),
                      22: (6, 99), 23: (6, 99)}[cid]
        for bad in bad_levels:
            try:
                comp(cid, texto, bad)
                checa(False, f"{nome} nivel {bad} deveria falhar")
            except RuntimeError:
                checa(True, f"{nome} nivel {bad} rejeitado")

        for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
            data = dados_bcj if filtro == 2 else texto
            expect = filtro_enc(filtro, data)
            pl = comp(cid, data, 0, filtro)
            hdr = struct.unpack("<8BQ", pl[:16])
            ok = hdr[3] == filtro and decomp(cid, pl, len(data)) == data
            if cid in (18, 19, 20, 21) and not (cid == 18 and _brotli is None):
                try:
                    if cid == 18:
                        ok = ok and _brotli.decompress(pl[16:]) == expect
                    elif cid == 19:
                        ok = ok and lzma.decompress(pl[16:], format=lzma.FORMAT_ALONE) == expect
                    elif cid == 20:
                        ok = ok and lzma.decompress(pl[16:], format=lzma.FORMAT_XZ) == expect
                    elif cid == 21:
                        ok = ok and bz2.decompress(pl[16:]) == expect
                except Exception:  # noqa: BLE001
                    ok = False
            checa(ok, f"{nome}/{fname}: filtro + roundtrip")

    # xz: checksum None/CRC32/CRC64/SHA256 nos dois sentidos + corrupcoes
    print("[LZMA2/xz: checksums e corrupcoes]")
    for chk, chk_nome in ((lzma.CHECK_NONE, "None"), (lzma.CHECK_CRC32, "CRC32"),
                          (lzma.CHECK_CRC64, "CRC64"), (lzma.CHECK_SHA256, "SHA256")):
        body = lzma.compress(texto, format=lzma.FORMAT_XZ, check=chk)
        try:
            ok = decomp(20, mini(20, len(texto)) + body, len(texto)) == texto
        except Exception:  # noqa: BLE001
            ok = False
        checa(ok, f"xz/check {chk_nome}: core le stream Python")
    pl_xz = comp(20, texto, 6)
    body_xz = pl_xz[16:]
    cortes_xz = []
    for pos in (0, 5, 6, 7, 8, 11, 12, 13, len(body_xz) // 2, len(body_xz) - 12, len(body_xz) - 1):
        if 0 <= pos < len(body_xz):
            bad = bytearray(body_xz)
            bad[pos] ^= 0xFF
            cortes_xz.append(bytes(bad))
    todos = True
    for bad in cortes_xz:
        try:
            decomp(20, mini(20, len(texto)) + bad, len(texto))
            todos = False
        except RuntimeError:
            pass
    checa(todos and len(body_xz) > 12, f"xz: {len(cortes_xz)} corrupcoes rejeitadas")

    # xz multi-bloco (varios blocos + registros no indice)
    print("[LZMA2/xz: multiplos blocos e indice]")
    partes_xz = [texto[:len(texto) // 2], texto[len(texto) // 2:], b"terceiro bloco xz!"]
    total_partes = sum(len(x) for x in partes_xz)
    for chk in (lzma.CHECK_NONE, lzma.CHECK_CRC32, lzma.CHECK_CRC64):
        try:
            mb = xz_multiblock(partes_xz, chk)
            ok = decomp(20, mini(20, total_partes) + mb, total_partes) == b"".join(partes_xz)
        except Exception:  # noqa: BLE001
            ok = False
        checa(ok, f"xz multi-bloco: {len(partes_xz)} blocos, check {chk}")

    # xz com filtros internos Delta e BCJ x86 (cadeia antes do LZMA2)
    print("[LZMA2/xz: filtros internos Delta e BCJ x86]")
    for rotulo_xf, dado_xf, filtros_xf in (
        ("delta4", texto, [{"id": lzma.FILTER_DELTA, "dist": 4},
                           {"id": lzma.FILTER_LZMA2, "preset": 6}]),
        ("x86", dados_bcj, [{"id": lzma.FILTER_X86},
                            {"id": lzma.FILTER_LZMA2, "preset": 6}]),
        ("x86+start16", dados_bcj, [{"id": lzma.FILTER_X86, "start_offset": 16},
                                    {"id": lzma.FILTER_LZMA2, "preset": 6}]),
        ("delta2+x86", dados_bcj, [{"id": lzma.FILTER_DELTA, "dist": 2},
                                   {"id": lzma.FILTER_X86},
                                   {"id": lzma.FILTER_LZMA2, "preset": 6}]),
    ):
        body_xf = lzma.compress(dado_xf, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64,
                                filters=filtros_xf)
        try:
            ok_xf = decomp(20, mini(20, len(dado_xf)) + body_xf, len(dado_xf)) == dado_xf
        except Exception:  # noqa: BLE001
            ok_xf = False
        checa(ok_xf, f"xz/filtro interno {rotulo_xf}: stream Python -> core")
    filtro_arm = getattr(lzma, "FILTER_ARM", None)
    if filtro_arm is not None:
        body_arm = lzma.compress(texto, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32,
                                 filters=[{"id": filtro_arm}, {"id": lzma.FILTER_LZMA2, "preset": 6}])
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            20, mini(20, len(texto)) + body_arm, 16 + len(body_arm), len(texto),
            None, None, ctypes.byref(p), ctypes.byref(n),
        )
        if rc == 0:
            lib.gpurar_core_free(p)
        checa(rc != 0, "xz: filtro interno nao suportado (ARM) rejeitado")

    # ZPAQ multi-bloco (blocos validos concatenados)
    pa = comp(23, texto[:len(texto) // 2])
    pb = comp(23, texto[len(texto) // 2:])
    body_multi = pa[16:] + pb[16:]
    try:
        ok = decomp(23, mini(23, len(texto)) + body_multi, len(texto)) == texto
    except Exception:  # noqa: BLE001
        ok = False
    checa(ok, "zpaq multi-bloco: 2 blocos validos concatenados")
    # dois blocos cujo corpo combinado passa de 64 KiB (buffer interno do decoder)
    r70 = random.Random(70).randbytes(70000)
    qa = comp(23, r70[:35000], 1)
    qb = comp(23, r70[35000:], 1)
    body_q = qa[16:] + qb[16:]
    try:
        ok = decomp(23, mini(23, len(r70)) + body_q, len(r70)) == r70
    except Exception:  # noqa: BLE001
        ok = False
    checa(ok and len(body_q) > 65536,
          f"zpaq multi-bloco grande: 2 blocos, corpo {len(body_q)} B (> 64 KiB)")

    # corrupcoes estruturais extras
    print("[corrupcoes estruturais]")
    for rotulo, cid, payload in (
        ("lzma props invalidas", 19, mini(19, len(texto)) + b"\xff" + comp(19, texto)[17:]),
        ("lzma tamanho header divergente", 19, comp(19, texto)[:16 + 5] + (len(texto) + 1).to_bytes(8, "little") + comp(19, texto)[16 + 13:]),
        ("brotli payload vazio", 18, mini(18, len(texto))),
        ("bzip2 payload vazio", 21, mini(21, len(texto))),
        ("ppmd versao invalida", 22, mini(22, len(texto)) + b"\x02\x08\x10\x00"),
        ("ppmd ordem invalida", 22, mini(22, len(texto)) + b"\x01\x01\x10\x00"),
        ("zpaq lixo", 23, mini(23, len(texto)) + b"nao e zpaq"),
        ("zpaq prefixo lixo", 23, mini(23, len(texto)) + b"lixo" + comp(23, texto)[16:]),
    ):
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            cid, payload if payload else b"\x00", len(payload), len(texto), None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc == 0:
            lib.gpurar_core_free(p)
        checa(rc != 0, f"corrupcao rejeitada: {rotulo}")

    # byte extra rejeitado em todos os 6 codecs (ZPAQ valida tag do proximo bloco)
    for cid in (18, 19, 20, 21, 22, 23):
        pl = comp(cid, texto, 0)
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            cid, pl + b"\x00", len(pl) + 1, len(texto), None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc == 0:
            lib.gpurar_core_free(p)
        checa(rc != 0, f"{nomes[cid]}: byte extra rejeitado")
    # e byte extra em streams gerados pelas referencias Python
    for cid in (18, 19, 20, 21):
        if cid == 18 and _brotli is None:
            continue
        payload = mini(cid, len(texto)) + enc_ref(cid, texto) + b"\x00"
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_codec_descomprimir(
            cid, payload, len(payload), len(texto), None, None,
            ctypes.byref(p), ctypes.byref(n),
        )
        if rc == 0:
            lib.gpurar_core_free(p)
        checa(rc != 0, f"{nomes[cid]}: byte extra em stream da referencia rejeitado")

    print("[bzip2 GPU (hook BWT CUDA opcional)]")
    cuda_path = RAIZ / "native" / f"gpurar_cuda{suf}"
    cuda_lib = None
    disp_cuda = False
    if cuda_path.exists():
        try:
            cuda_lib = ctypes.CDLL(str(cuda_path))
            cuda_lib.gpurar_cuda_disponivel.restype = ctypes.c_int
            disp_cuda = cuda_lib.gpurar_cuda_disponivel() == 1
        except Exception:  # noqa: BLE001
            disp_cuda = False
    if not disp_cuda:
        print("  OK  bzip2 GPU pulado (gpurar_cuda/device ausente)")
    else:
        cuda_lib.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
        cuda_lib.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
        cuda_lib.gpurar_cuda_codec_comprimir.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        cuda_lib.gpurar_cuda_codec_comprimir.restype = ctypes.c_int
        cuda_lib.gpurar_cuda_codec_descomprimir.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        cuda_lib.gpurar_cuda_codec_descomprimir.restype = ctypes.c_int

        def erro_gpu() -> str:
            p = cuda_lib.gpurar_cuda_ultimo_erro()
            return p.decode("utf-8", "replace") if p else "?"

        def comp_gpu(cid: int, data: bytes, nivel: int = 0, filtro: int = 0) -> bytes:
            p = ctypes.c_void_p()
            n = ctypes.c_uint64(0)
            rc = cuda_lib.gpurar_cuda_codec_comprimir(
                cid, data if data else b"\x00", len(data), nivel, filtro, None, None,
                ctypes.byref(p), ctypes.byref(n),
            )
            if rc != 0:
                raise RuntimeError(f"comp_gpu({cid}, nv={nivel}): {erro_gpu()}")
            out = ctypes.string_at(p, n.value)
            cuda_lib.gpurar_cuda_free(p)
            return out

        def decomp_gpu(cid: int, payload: bytes, max_out: int) -> bytes:
            p = ctypes.c_void_p()
            n = ctypes.c_uint64(0)
            rc = cuda_lib.gpurar_cuda_codec_descomprimir(
                cid, payload if payload else b"\x00", len(payload), max_out, None, None,
                ctypes.byref(p), ctypes.byref(n),
            )
            if rc != 0:
                raise RuntimeError(f"decomp_gpu({cid}): {erro_gpu()}")
            out = ctypes.string_at(p, n.value)
            cuda_lib.gpurar_cuda_free(p)
            return out

        import time as _time
        # aquecimento: contexto CUDA + clocks, fora das medicoes
        for _ in range(3):
            _w = comp_gpu(21, texto * 8, 9)
        checa(_w[16:19] == b"BZh", "bzip2 GPU: aquecimento gera stream BZh")

        rng_gpu = random.Random(20261223)
        linha = b"linha %06d: gpu-rar bzip2 GPU BWT ciclico + MTF + RLE + Huffman\n"
        texto_2blocos = b"".join(linha % i for i in range(26000))
        assert len(texto_2blocos) > 900_000 and len(texto_2blocos) > (1 << 20)
        base_niveis = b"bzip2 GPU niveis 1..9: " * 4000 + rng_gpu.randbytes(4000)
        amostras_gpu = [
            ("pequeno_cpu", texto[:20000]),
            ("abaixo_threshold", (texto * 1000)[:256 * 1024 - 1]),
            ("no_threshold", (texto * 1000)[:256 * 1024]),
            ("zeros", bytes(400_000)),
            ("periodico", (b"abcde" * 240_000)[:1_200_000]),
            ("texto_2blocos", texto_2blocos),
            ("aleatorio", rng_gpu.randbytes(600_000)),
        ]
        for rotulo, data in amostras_gpu:
            pg = comp_gpu(21, data, 9)
            pc = comp(21, data, 9)
            try:
                ok_vendor = bz2.decompress(pg[16:]) == data
                ok_gpu = decomp_gpu(21, pg, len(data)) == data
                ok_core = decomp(21, pg, len(data)) == data
            except Exception:  # noqa: BLE001
                ok_vendor = ok_gpu = ok_core = False
            iguais = pg == pc
            checa(ok_vendor and ok_gpu and ok_core and (iguais or rotulo == "periodico"),
                  f"bzip2 GPU/{rotulo}: {len(data)} B -> {len(pg)} B, bz2 valida, "
                  f"roundtrip GPU/core, CPU==GPU={iguais}")
        # niveis 1..9: CPU==GPU byte-identico e interoperavel com bz2
        ok_niveis = True
        for nv in range(1, 10):
            pg = comp_gpu(21, base_niveis, nv)
            pc = comp(21, base_niveis, nv)
            if pg != pc or bz2.decompress(pg[16:]) != base_niveis or \
                    decomp_gpu(21, pg, len(base_niveis)) != base_niveis:
                ok_niveis = False
                break
        checa(ok_niveis, "bzip2 GPU: niveis 1..9 CPU==GPU e roundtrip contra bz2")
        # corrupcao/truncamento/limites no decoder da DLL CUDA
        dado_lim = (texto * 30)[:60000]
        pref = comp_gpu(21, dado_lim, 9)
        rejeitados = True
        cortes = sorted({0, 1, 7, 15, 16, 17, 18, len(pref) // 2, len(pref) - 5, len(pref) - 1})
        for k in cortes:
            try:
                decomp_gpu(21, pref[:k] if k else b"\x00", len(dado_lim))
                rejeitados = False
                break
            except RuntimeError:
                pass
        # corrompe apenas o corpo bzip2 (header carrega metadados nao validados no decode)
        for pos in (16, 20, 24, 16 + (len(pref) - 16) // 2, len(pref) - 2):
            if pos >= len(pref):
                continue
            ruim = bytearray(pref)
            ruim[pos] ^= 0x5A
            try:
                decomp_gpu(21, bytes(ruim), len(dado_lim))
                rejeitados = False
                break
            except RuntimeError:
                pass
        try:
            decomp_gpu(21, pref, len(dado_lim) - 1)
            rejeitados = False
        except RuntimeError:
            pass
        try:
            decomp_gpu(21, pref + b"\x00", len(dado_lim))
            rejeitados = False
        except RuntimeError:
            pass
        checa(rejeitados, "bzip2 GPU: truncamentos, corrupcoes, max_out menor e byte extra rejeitados")
        # CLI Python com --device cuda e --limite-mib
        with tempfile.TemporaryDirectory(prefix="gpurar_bz2gpu_") as td:
            d = Path(td)
            ent = d / "grande.bin"
            ent.write_bytes(texto_2blocos)
            pay = d / "grande.bz2"
            r1 = subprocess.run(
                [sys.executable, "-m", "gpurar", "codec", "compress", str(ent), "-o", str(pay),
                 "--algoritmo", "bzip2", "--nivel", "9", "--device", "cuda", "--json"],
                cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            try:
                j1 = json.loads(r1.stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                j1 = {}
            out1 = d / "ok.out"
            r2 = subprocess.run(
                [sys.executable, "-m", "gpurar", "codec", "decompress", str(pay), "-o", str(out1),
                 "--algoritmo", "bzip2", "--device", "cuda", "--limite-mib", "2", "--json"],
                cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            try:
                j2 = json.loads(r2.stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                j2 = {}
            out2 = d / "limite.out"
            r3 = subprocess.run(
                [sys.executable, "-m", "gpurar", "codec", "decompress", str(pay), "-o", str(out2),
                 "--algoritmo", "bzip2", "--device", "cuda", "--limite-mib", "1", "--json"],
                cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            try:
                j3 = json.loads(r3.stdout.strip().splitlines()[-1])
            except Exception:  # noqa: BLE001
                j3 = {}
            checa(r1.returncode == 0 and j1.get("ok") is True and
                  j1.get("device") == "cuda" and j1.get("motor") == "nativo_cuda" and
                  pay.exists() and bz2.decompress(pay.read_bytes()[16:]) == texto_2blocos,
                  "CLI Python bzip2 GPU: codec compress --device cuda valido para bz2")
            checa(r2.returncode == 0 and j2.get("ok") is True and
                  j2.get("device") == "cuda" and out1.read_bytes() == texto_2blocos,
                  "CLI Python bzip2 GPU: codec decompress --device cuda + --limite-mib 2")
            checa(r3.returncode != 0 and j3.get("ok") is False and
                  "limite" in str(j3.get("erro", "")).lower(),
                  "CLI Python bzip2 GPU: --limite-mib 1 rejeita expansao de >2 MiB")

    print("[CLI Rust: .gpurar com Brotli/LZMA/LZMA2/bzip2/PPMd/ZPAQ]")
    rc, out, _err = rodar(["codecs", "--json"])
    try:
        jc = json.loads(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        jc = {}
    por_nome = {c["nome"]: c for c in jc.get("codecs", [])}
    checa(rc == 0 and all(por_nome.get(n, {}).get("implementado") is True
                          for n in ("brotli", "lzma", "lzma2", "bzip2", "ppmd", "zpaq", "lzh")),
          "codecs --json: Onda 3 + lzh (Onda 4) implementados")

    with tempfile.TemporaryDirectory(prefix="gpurar_alto_") as td:
        d = Path(td)
        grande = texto * 6 + estruturado * 3 + rng.randbytes(6000)
        entrada = d / "entrada.bin"
        entrada.write_bytes(grande)
        for cid, nome, nivel in ((18, "brotli", 11), (19, "lzma", 9), (20, "lzma2", 9),
                                 (21, "bzip2", 9), (22, "ppmd", 5), (23, "zpaq", 3)):
            g = d / f"{nome}.gpurar"
            o = d / f"{nome}.out"
            rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", nome,
                                    "--nivel", str(nivel), "--json"])
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            blob = g.read_bytes() if g.exists() else b""
            checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and
                  o.exists() and o.read_bytes() == grande,
                  f"CLI {nome} nv={nivel}: roundtrip .gpurar (razao {j1.get('razao', 0)})")
            checa(len(blob) >= 8 and blob[:6] == b"GPURAR" and blob[7] == cid,
                  f"CLI {nome}: header .gpurar alg={cid}")
        for cid, nome, nivel, filtro in ((18, "brotli", 6, "delta"), (19, "lzma", 6, "bcj"),
                                         (20, "lzma2", 6, "shuffle"), (21, "bzip2", 9, "delta"),
                                         (22, "ppmd", 3, "bcj"), (23, "zpaq", 3, "shuffle")):
            p = d / f"{nome}.payload"
            o = d / f"{nome}.payload.out"
            rc, j1, _ = rodar_json(["codec", "compress", str(entrada), "-o", str(p),
                                    "--algoritmo", nome, "--nivel", str(nivel),
                                    "--filtro", filtro, "--json"])
            rc2, j2, _ = rodar_json(["codec", "decompress", str(p), "-o", str(o),
                                     "--algoritmo", nome, "--json"])
            checa(rc == 0 and j1.get("ok") is True and j1.get("formato") == "payload" and
                  rc2 == 0 and j2.get("ok") is True and o.read_bytes() == grande and
                  p.read_bytes()[:1] == b"\x01",
                  f"CLI codec payload {nome} (nv={nivel} + {filtro}) ok")
        g = d / "brotli_delta.gpurar"
        o = d / "brotli_delta.out"
        rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", "brotli",
                                "--nivel", "6", "--filtro", "delta", "--chunk-mib", "0.02",
                                "--progresso", "--json"])
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and o.read_bytes() == grande and
              j1.get("motor", "").startswith("nativo_cpu"),
              "CLI brotli nv=6 + filtro delta + chunk 0.02 + progresso ok")
        for argv, trecho in (
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "brotli", "--nivel", "12", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzma", "--nivel", "10", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzma2", "--nivel", "10", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "bzip2", "--nivel", "10", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "ppmd", "--nivel", "6", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "zpaq", "--nivel", "6", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzh", "--nivel", "1", "--json"], "aceita n"),
            (["codec", "compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzma2", "--frame", "--json"], "frame"),
        ):
            rc, j, _ = rodar_json(argv)
            erro = j.get("erro", "").lower()
            checa(rc != 0 and j.get("ok") is False and trecho in erro,
                  f"CLI erro esperado ({trecho}): {j.get('erro', '')[:60]}")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
