"""Testes da Fase 6/Onda 2: codecs modernos/entropia + complemento LZHAM/Lizard 20..49
(Zstd, LZFSE, LZVN, Density, LZHAM e Lizard LIZv1/Huffman).

Valida:
- registry/API C: IDs 17 (zstd), 24 (lzfse), 25 (lzvn), 27 (density)
  implementados, niveis, filtros, mini-header e limites;
- roundtrip em vazio/1 B/pequenos/repetitivo/texto/estruturado/aleatorio/BCJ,
  niveis (Zstd 1/3/19, Density Chameleon/Cheetah/Lion), filtros
  delta/bcj/shuffle, truncamentos e max_out;
- formatos: Zstd frame magic 0xFD2FB528 (e interoperabilidade optional com o
  pacote Python `zstandard` se instalado), LZFSE EOS 0x24787662, LZVN EOS
  0x06, Density header/algoritmo, LZHAM raw (dominio publico) e Lizard
  niveis 20..49 (LIZv1 20..29 / LIZv1+Huffman 30..49, BSD-2);
- CLI Rust: codecs --json, .gpurar com --algoritmo/--nivel/--filtro, JSON,
  progresso e erros esperados.

Uso: .venv\\Scripts\\python.exe tests\\test_codecs_modern.py
"""

from __future__ import annotations

import ctypes
import json
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_codecs import filtro_dec, filtro_enc, mini  # noqa: E402

try:
    import zstandard as _zstd  # type: ignore
except Exception:  # pragma: no cover - opcional
    _zstd = None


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

    print("[registro Onda 2]")
    infos = {17: ("zstd", 1, 19, 1, 0), 24: ("lzfse", 0, 0, 1, 0),
             25: ("lzvn", 0, 0, 1, 1), 26: ("lzham", 1, 5, 1, 0), 27: ("density", 1, 3, 1, 0)}
    for cid, (nome, nmin, nmax, impl, gpu_esp) in infos.items():
        inf = CodecInfo()
        rc = lib.gpurar_core_codec_info_por_id(cid, ctypes.byref(inf))
        checa(rc == 0 and inf.implementado == impl and campo(inf.nome) == nome and
              inf.gpu == gpu_esp and
              inf.nivel_min == nmin and inf.nivel_max == nmax and
              lib.gpurar_core_codec_id_por_nome(nome.encode()) == cid,
              f"codec {cid} {nome}: implementado, gpu={gpu_esp}, niveis {nmin}..{nmax}, filtros 0x{inf.filtros:x}")
    inf_liz = CodecInfo()
    lib.gpurar_core_codec_info_por_id(10, ctypes.byref(inf_liz))
    checa(inf_liz.implementado == 1 and campo(inf_liz.nome) == "lizard" and
          inf_liz.nivel_min == 10 and inf_liz.nivel_max == 49 and inf_liz.gpu == 0,
          "codec 10 lizard: implementado, niveis 10..49 (10..19 proprios; 20..49 vendorizados)")
    inf = CodecInfo()
    lib.gpurar_core_codec_info_por_id(28, ctypes.byref(inf))
    checa(inf.implementado == 1 and campo(inf.nome) == "lzh" and inf.faixa == ord("A") and
          inf.gpu == 0 and inf.nivel_min == 0 and inf.nivel_max == 0 and inf.filtros == 0xF,
          "lzh (28): implementado na Onda 4 (faixa A, gpu=0, sem niveis, filtros 0xF)")

    rng = random.Random(20261222)
    texto = (b"gpu-rar Fase 6 Onda 2: Zstd LZFSE LZVN Density FSE/ANS! " * 45 +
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
    nomes = {17: "zstd", 24: "lzfse", 25: "lzvn", 26: "lzham", 27: "density"}

    def checar_formato(cid: int, body: bytes, data: bytes) -> bool:
        if cid == 17:
            if not body.startswith(b"\x28\xb5\x2f\xfd"):
                return False
            if _zstd is not None:
                try:
                    if _zstd.ZstdDecompressor().decompress(body) != data:
                        return False
                except Exception:  # noqa: BLE001
                    return False
            return True
        if cid == 24:
            return len(body) >= 12 and body[-4:] == b"\x62\x76\x78\x24" and \
                body[:4] in (b"\x62\x76\x78\x2d", b"\x62\x76\x78\x6e",
                             b"\x62\x76\x78\x31", b"\x62\x76\x78\x32")
        if cid == 25:
            return len(body) >= 8 and body[-8:] == b"\x06" + b"\x00" * 7
        if cid == 27:
            return len(body) >= 16 and body[0] == 0
        if cid == 26:
            return len(body) >= 5  # stream raw LZHAM com adler32 embutido
        return False

    print("[codecs modernos: API C, niveis, filtros, formatos e limites]")
    niveis_por_codec = {17: [0, 1, 3, 19], 24: [0], 25: [0], 26: [0, 1, 2, 3, 4, 5],
                        27: [0, 1, 2, 3]}
    for cid, nome in nomes.items():
        for rotulo, data in amostras:
            payload = comp(cid, data)
            hdr = struct.unpack("<8BQ", payload[:16])
            body = payload[16:]
            if rotulo == "texto":
                checa(hdr[0] == 1 and hdr[1] == cid and hdr[8] == len(data),
                      f"{nome}: mini-header valido")
            ok = decomp(cid, payload, len(data)) == data and checar_formato(cid, body, data)
            checa(ok, f"{nome}/{rotulo}: roundtrip + formato ({len(data)} B -> {len(body)} B)")
            if cid == 17 and rotulo == "texto":
                # interop reverso com modulo zstandard (se instalado)
                if _zstd is not None:
                    py = _zstd.ZstdCompressor(level=3).compress(data)
                    ok_py = decomp(17, mini(17, len(data)) + py, len(data)) == data
                    checa(ok_py, "zstd: core le frame gerado por python-zstandard")
                else:
                    print("  OK  zstd: python-zstandard ausente; cross-check opcional pulado")
            if data:
                try:
                    decomp(cid, payload, len(data) - 1)
                    checa(False, f"{nome}/{rotulo}: max_out menor deveria falhar")
                except RuntimeError:
                    pass
            if rotulo == "texto" and len(payload) > 17:
                cortes = sorted({0, 1, 7, 15, 16, 17, 18, len(payload) // 2, len(payload) - 1})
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
        for nv in niveis_por_codec[cid]:
            pl = comp(cid, texto, nv)
            checa(decomp(cid, pl, len(texto)) == texto and
                  checar_formato(cid, pl[16:], texto),
                  f"{nome}: nivel {nv} roundtrip")
        if cid == 17:
            for bad in (20, 23):
                try:
                    comp(17, texto, bad)
                    checa(False, f"zstd nivel {bad} deveria falhar")
                except RuntimeError:
                    checa(True, f"zstd nivel {bad} rejeitado")
        if cid == 26:
            for bad in (6, 99):
                try:
                    comp(26, texto, bad)
                    checa(False, f"lzham nivel {bad} deveria falhar")
                except RuntimeError:
                    checa(True, f"lzham nivel {bad} rejeitado")
        if cid == 27:
            for bad in (4, 99):
                try:
                    comp(27, texto, bad)
                    checa(False, f"density nivel {bad} deveria falhar")
                except RuntimeError:
                    checa(True, f"density nivel {bad} rejeitado")
            # algoritmos devem produzir streams diferentes (em geral)
            p1 = comp(27, texto, 1)[16:]
            p2 = comp(27, texto, 2)[16:]
            p3 = comp(27, texto, 3)[16:]
            checa(len({p1, p2, p3}) >= 2 and len(p3) <= len(p1) + 64,
                  f"density niveis 1/2/3 geram streams distintos (Lion={len(p3)}, Cheetah={len(p2)}, Cham={len(p1)})")
            # Regressao: bloco grande/misto em que o Lion do vendor 0.14.2 nao
            # reconstruia o proprio stream; o wrapper verifica roundtrip e cai
            # para Cheetah (cabecalho do corpo com algoritmo 2), mantendo nivel 3
            # no mini-header e roundtrip correto.
            rng_lion = random.Random(20261221)
            total_l = 4 * 1024 * 1024
            rand_l = 300 * 1024
            meio_l = (total_l - rand_l) // 2
            frase_l = (b"gpu-rar Fase 6 Onda 2: codecs livres, Zstandard, LZFSE, LZVN e Density; "
                       b"compressao sem perdas de texto, dados estruturados e binarios. ")
            texto_l = (frase_l * (meio_l // len(frase_l) + 1))[:meio_l]
            padrao_l = (bytes(range(256)) * (meio_l // 256 + 1))[:meio_l]
            dados_l = (texto_l + padrao_l + rng_lion.randbytes(rand_l))[:total_l]
            bloco_lion = dados_l[3 * 1048576:]
            pl_l = comp(27, bloco_lion, 3)
            checa(struct.unpack("<8BQ", pl_l[:16])[2] == 3 and pl_l[16 + 3] == 2 and
                  decomp(27, pl_l, len(bloco_lion)) == bloco_lion,
                  f"density/Lion fallback Cheetah em bloco misto 1 MiB ({len(pl_l)-16} B)")

        # filtros
        for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
            data = dados_bcj if filtro == 2 else texto
            expect = filtro_enc(filtro, data)
            pl = comp(cid, data, 0, filtro)
            hdr = struct.unpack("<8BQ", pl[:16])
            ok = hdr[3] == filtro and decomp(cid, pl, len(data)) == data
            # o corpo deve ser o codec aplicado aos dados filtrados
            if cid == 17 and _zstd is not None:
                try:
                    ok = ok and _zstd.ZstdDecompressor().decompress(pl[16:]) == expect
                except Exception:  # noqa: BLE001
                    ok = False
            checa(ok, f"{nome}/{fname}: filtro + roundtrip")

    print("[Lizard 20..49: LIZv1 (20..29) e LIZv1+Huffman (30..49), vendorizado]")
    for nv in (20, 25, 29, 30, 35, 49):
        for rotulo, data in amostras:
            payload = comp(10, data, nv)
            body = payload[16:]
            ok = (len(body) >= 1 and body[0] == nv and
                  decomp(10, payload, len(data)) == data)
            checa(ok, f"lizard/nv{nv}/{rotulo}: roundtrip + nivel no stream ({len(data)} B -> {len(body)} B)")
            if rotulo == "texto":
                if len(payload) > 17:
                    cortes = sorted({0, 1, 7, 15, 16, 17, 18, len(payload) // 2, len(payload) - 1})
                    todos = True
                    for k in cortes:
                        p = ctypes.c_void_p()
                        n = ctypes.c_uint64(0)
                        rc = lib.gpurar_core_codec_descomprimir(
                            10, payload[:k] if k else b"\x00", k, len(data), None, None,
                            ctypes.byref(p), ctypes.byref(n),
                        )
                        if rc == 0:
                            todos = False
                            lib.gpurar_core_free(p)
                    checa(todos, f"lizard/nv{nv}: {len(cortes)} truncamentos rejeitados")
            if data:
                try:
                    decomp(10, payload, len(data) - 1)
                    checa(False, f"lizard/nv{nv}/{rotulo}: max_out menor deveria falhar")
                except RuntimeError:
                    pass
        pl = comp(10, texto, nv)
        checa(decomp(10, pl, len(texto)) == texto,
              f"lizard/nv{nv}: texto roundtrip")
    for bad in (9, 50, 99):
        try:
            comp(10, texto, bad)
            checa(False, f"lizard nivel {bad} deveria falhar")
        except RuntimeError:
            checa(True, f"lizard nivel {bad} rejeitado")
    for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
        data = dados_bcj if filtro == 2 else texto
        pl = comp(10, data, 35, filtro)
        hdr = struct.unpack("<8BQ", pl[:16])
        checa(hdr[3] == filtro and decomp(10, pl, len(data)) == data,
              f"lizard/nv35/{fname}: filtro + roundtrip")

    print("[CLI Rust: .gpurar com Zstd/LZFSE/LZVN/Density/LZHAM/Lizard]")
    rc, out, _err = rodar(["codecs", "--json"])
    try:
        jc = json.loads(out.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        jc = {}
    por_nome = {c["nome"]: c for c in jc.get("codecs", [])}
    checa(rc == 0 and all(por_nome.get(n, {}).get("implementado") is True
                          for n in ("zstd", "lzfse", "lzvn", "lzham", "density", "lizard", "lzh")),
          "codecs --json: Onda 2 + lzh (Onda 4) implementados")

    with tempfile.TemporaryDirectory(prefix="gpurar_modern_") as td:
        d = Path(td)
        grande = texto * 6 + estruturado * 3 + rng.randbytes(6000)
        entrada = d / "entrada.bin"
        entrada.write_bytes(grande)
        for cid, nome, nivel in ((17, "zstd", 19), (24, "lzfse", 0),
                                 (25, "lzvn", 0), (26, "lzham", 3), (27, "density", 3),
                                 (10, "lizard", 35)):
            g = d / f"{nome}.gpurar"
            o = d / f"{nome}.out"
            argv = ["compress", str(entrada), "-o", str(g), "--algoritmo", nome,
                    "--json"]
            if nivel:
                argv[-1:-1] = ["--nivel", str(nivel)]
            rc, j1, _ = rodar_json(argv)
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
            blob = g.read_bytes() if g.exists() else b""
            checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and j2.get("ok") is True and
                  o.exists() and o.read_bytes() == grande,
                  f"CLI {nome} nv={nivel}: roundtrip .gpurar (razao {j1.get('razao', 0)})")
            checa(len(blob) >= 8 and blob[:6] == b"GPURAR" and blob[7] == cid,
                  f"CLI {nome}: header .gpurar alg={cid}")
        # comando codec (payload interno) com nivel + filtro por codec novo
        for cid, nome, nivel, filtro in ((17, "zstd", 19, "delta"), (24, "lzfse", 0, "bcj"),
                                         (25, "lzvn", 0, "shuffle"), (26, "lzham", 3, "shuffle"),
                                         (27, "density", 3, "delta"), (10, "lizard", 35, "bcj")):
            p = d / f"{nome}.payload"
            o = d / f"{nome}.payload.out"
            argv = ["codec", "compress", str(entrada), "-o", str(p),
                    "--algoritmo", nome, "--filtro", filtro, "--json"]
            if nivel:
                argv[-1:-1] = ["--nivel", str(nivel)]
            rc, j1, _ = rodar_json(argv)
            rc2, j2, _ = rodar_json(["codec", "decompress", str(p), "-o", str(o),
                                     "--algoritmo", nome, "--json"])
            checa(rc == 0 and j1.get("ok") is True and j1.get("formato") == "payload" and
                  rc2 == 0 and j2.get("ok") is True and o.read_bytes() == grande and
                  p.read_bytes()[:1] == b"\x01",
                  f"CLI codec payload {nome} (nv={nivel} + {filtro}) ok")
        # corrupcoes estruturais rejeitadas sem crash
        pl_dens = comp(27, texto, 2)
        bad_alg = bytearray(pl_dens)
        bad_alg[16 + 3] = 0x7F
        for rotulo, cid, payload in (
            ("density header curto", 27, pl_dens[:20]),
            ("density algoritmo invalido", 27, bytes(bad_alg)),
            ("lzfse sem EOS", 24, comp(24, texto)[:-4] + b"\x00\x00\x00\x00"),
            ("lzvn corpo vazio", 25, mini(25, len(texto))),
            ("lzham truncado", 26, comp(26, texto)[:-2]),
            ("lzham byte extra", 26, comp(26, texto) + b"\x00"),
            ("lizard nivel invalido", 10, mini(10, len(texto)) + b"\x09"),
            ("zstd byte extra", 17, comp(17, texto) + b"\x00"),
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

        # filtro e progresso
        g = d / "zstd_delta.gpurar"
        o = d / "zstd_delta.out"
        rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g), "--algoritmo", "zstd",
                                "--nivel", "3", "--filtro", "delta", "--chunk-mib", "0.02",
                                "--progresso", "--json"])
        # stderr com --progresso + stdout JSON: rodar_json usa stdout; progresso ja coberto
        rc2, _j2, _ = rodar_json(["decompress", str(g), "-o", str(o), "--json"])
        checa(rc == 0 and j1.get("ok") is True and rc2 == 0 and o.read_bytes() == grande and
              j1.get("motor", "").startswith("nativo_cpu"),
              "CLI zstd nv=3 + filtro delta + chunk 0.02 + progresso ok")
        for argv, trecho in (
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "zstd", "--nivel", "20", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "density", "--nivel", "4", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzfse", "--nivel", "1", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzham", "--nivel", "6", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lzh", "--nivel", "1", "--json"], "aceita n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "lizard", "--nivel", "50", "--json"], "aceita n"),
            (["codec", "compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "zstd", "--frame", "--json"], "frame"),
        ):
            rc, j, _ = rodar_json(argv)
            erro = j.get("erro", "").lower()
            checa(rc != 0 and j.get("ok") is False and trecho in erro,
                  f"CLI erro esperado ({trecho}): {j.get('erro', '')[:60]}")

    print("[GPU em lote LZVN (25): CUDA]")
    cuda_path = RAIZ / "native" / f"gpurar_cuda{suf}"
    if not cuda_path.exists():
        print("PULADO GPU LZVN: gpurar_cuda ausente")
    else:
        cudalib = ctypes.CDLL(str(cuda_path))
        cudalib.gpurar_cuda_disponivel.restype = ctypes.c_int
        if cudalib.gpurar_cuda_disponivel() == 0:
            print("PULADO GPU LZVN: sem device CUDA")
        else:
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
            lib.gpurar_core_gpurar_compress_ex_progresso.argtypes = [
                ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.gpurar_core_gpurar_compress_ex_progresso.restype = ctypes.c_int

            def cuda_motor() -> str:
                p = cudalib.gpurar_cuda_ultimo_motor()
                return p.decode("utf-8", "replace") if p else ""

            def cuda_erro() -> str:
                p = cudalib.gpurar_cuda_ultimo_erro()
                return p.decode("utf-8", "replace") if p else ""

            def cuda_comp(dados: bytes, chunk: int, filtro: int = 0) -> bytes:
                p = ctypes.c_void_p()
                n = ctypes.c_uint64(0)
                rc = cudalib.gpurar_cuda_gpurar_compress_ex_progresso(
                    dados if dados else b"\x00", len(dados), chunk, 25, 0, filtro,
                    None, None, ctypes.byref(p), ctypes.byref(n))
                if rc != 0:
                    raise RuntimeError(f"cuda_comp lzvn: {cuda_erro()}")
                out = ctypes.string_at(p, n.value)
                cudalib.gpurar_cuda_free(p)
                return out

            def cuda_dec(blob: bytes, max_out: int) -> bytes:
                p = ctypes.c_void_p()
                n = ctypes.c_uint64(0)
                rc = cudalib.gpurar_cuda_gpurar_decompress_limit_progresso(
                    blob if blob else b"\x00", len(blob), max_out, None, None,
                    ctypes.byref(p), ctypes.byref(n))
                if rc != 0:
                    raise RuntimeError(f"cuda_dec lzvn: {cuda_erro()}")
                out = ctypes.string_at(p, n.value)
                cudalib.gpurar_cuda_free(p)
                return out

            cudalib.gpurar_cuda_filtro_gpu.argtypes = [
                ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
            ]
            cudalib.gpurar_cuda_filtro_gpu.restype = ctypes.c_int
            cudalib.gpurar_cuda_crc32_gpu.argtypes = [
                ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
            ]
            cudalib.gpurar_cuda_crc32_gpu.restype = ctypes.c_int
            cudalib.gpurar_cuda_crc64_gpu.argtypes = [
                ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
            ]
            cudalib.gpurar_cuda_crc64_gpu.restype = ctypes.c_int

            def cuda_filtro(f: int, rev: bool, dados: bytes) -> bytes:
                p = ctypes.c_void_p()
                n = ctypes.c_uint64(0)
                rc = cudalib.gpurar_cuda_filtro_gpu(
                    f, 1 if rev else 0, dados if dados else b"\x00", len(dados),
                    ctypes.byref(p), ctypes.byref(n))
                if rc != 0:
                    raise RuntimeError(f"cuda_filtro: {cuda_erro()}")
                out = ctypes.string_at(p, n.value)
                cudalib.gpurar_cuda_free(p)
                return out

            def cuda_crc32(dados: bytes) -> int:
                c = ctypes.c_uint32(0)
                rc = cudalib.gpurar_cuda_crc32_gpu(
                    dados if dados else b"\x00", len(dados), ctypes.byref(c))
                if rc != 0:
                    raise RuntimeError(f"cuda_crc32: {cuda_erro()}")
                return int(c.value)

            def cuda_crc64(dados: bytes) -> int:
                c = ctypes.c_uint64(0)
                rc = cudalib.gpurar_cuda_crc64_gpu(
                    dados if dados else b"\x00", len(dados), ctypes.byref(c))
                if rc != 0:
                    raise RuntimeError(f"cuda_crc64: {cuda_erro()}")
                return int(c.value)

            def cpu_gpurar(dados: bytes, chunk: int, filtro: int = 0) -> bytes:
                p = ctypes.c_void_p()
                n = ctypes.c_uint64(0)
                rc = lib.gpurar_core_gpurar_compress_ex_progresso(
                    dados if dados else b"\x00", len(dados), chunk, 25, 0, filtro,
                    None, None, ctypes.byref(p), ctypes.byref(n))
                if rc != 0:
                    raise RuntimeError(f"cpu_gpurar lzvn: {erro_core()}")
                out = ctypes.string_at(p, n.value)
                lib.gpurar_core_free(p)
                return out

            def chunks_lzvn(blob: bytes):
                if len(blob) < 24 or blob[:6] != b"GPURAR" or blob[6] != 2 or blob[7] != 25:
                    raise ValueError("cabecalho .gpurar lzvn invalido")
                nch = struct.unpack_from("<Q", blob, 16)[0]
                ip = 24
                saida = []
                for _ in range(nch):
                    clen, _crc, comp = struct.unpack_from("<QIQ", blob, ip)
                    ip += 20
                    algc = blob[ip]
                    ip += 1
                    payload = blob[ip:ip + comp]
                    ip += comp
                    saida.append((algc, payload, clen))
                if ip != len(blob):
                    raise ValueError("dados extras no .gpurar")
                return saida

            dados_gpu = (texto * 5 + estruturado * 3 +
                         bytes((i * 37 + (i >> 3)) & 255 for i in range(12000)))
            chunk_gpu = 32 * 1024
            blob_gpu = b""
            motor_c = ""
            try:
                blob_gpu = cuda_comp(dados_gpu, chunk_gpu)
                motor_c = cuda_motor()
                ok_ref = motor_c == "gpu"
                pos = 0
                if ok_ref:
                    for algc, payload, clen in chunks_lzvn(blob_gpu):
                        esperado = dados_gpu[pos:pos + clen]
                        pos += clen
                        if algc == 0:
                            ok_ref = ok_ref and payload == esperado
                        else:
                            hdr = struct.unpack("<8BQ", payload[:16])
                            body = payload[16:]
                            ok_ref = (ok_ref and algc == 25 and hdr[0] == 1 and
                                      hdr[1] == 25 and hdr[8] == clen and
                                      len(body) >= 8 and body[-8:] == b"\x06" + b"\x00" * 7)
                            if ok_ref:
                                # decodifica o corpo pelo vendor CPU (core)
                                pp = ctypes.c_void_p()
                                nn = ctypes.c_uint64(0)
                                rc_d = lib.gpurar_core_codec_descomprimir(
                                    25, payload, len(payload), clen, None, None,
                                    ctypes.byref(pp), ctypes.byref(nn))
                                if rc_d != 0:
                                    ok_ref = False
                                else:
                                    dec = ctypes.string_at(pp, nn.value)
                                    lib.gpurar_core_free(pp)
                                    ok_ref = ok_ref and dec == esperado
                    ok_ref = ok_ref and pos == len(dados_gpu)
            except Exception as e:  # noqa: BLE001
                ok_ref = False
                print(f"    GPU lzvn compress: {e!r}")
            checa(ok_ref, f"CUDA LZVN: lote chunk={chunk_gpu}, motor={motor_c}, "
                          f"chunks validados pelo vendor CPU ({len(blob_gpu)} B)")
            if not blob_gpu:
                checa(False, "CUDA LZVN: compressao GPU falhou; testes seguintes pulados")
            else:
                checa(cuda_dec(blob_gpu, len(dados_gpu)) == dados_gpu and cuda_motor() == "gpu",
                      "CUDA LZVN: GPU->GPU roundtrip byte-identico")
                for chunk_t in (64 * 1024, 128 * 1024):
                    b_t = cuda_comp(dados_gpu, chunk_t)
                    checa(cuda_motor() == "gpu" and
                          cuda_dec(b_t, len(dados_gpu)) == dados_gpu and
                          cuda_motor() == "gpu",
                          f"CUDA LZVN: chunk {chunk_t // 1024} KiB "
                          f"({'kernel seq' if chunk_t <= 65536 else 'pipeline LZ77 CUB'}) roundtrip")
                blob_cpu = cpu_gpurar(dados_gpu, chunk_gpu)
                checa(cuda_dec(blob_cpu, len(dados_gpu)) == dados_gpu and cuda_motor() == "gpu",
                      "CUDA LZVN: CPU->GPU decodifica stream do vendor byte-identico")
                # filtros fundidos no lote: compressao aplica no dispositivo e
                # descompressao reverte no dispositivo antes do D2H
                # (32 KiB usa kernel 8192 buckets; 64 KiB usa split em 2 warps
                # com tabela da 2a metade pre-preenchida)
                for chunk_t in (chunk_gpu, 64 * 1024):
                    for filtro, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
                        blob_f = cuda_comp(dados_gpu, chunk_t, filtro)
                        ok_ff = (cuda_motor() == "gpu" and
                                 cuda_dec(blob_f, len(dados_gpu)) == dados_gpu and
                                 cuda_motor() == "gpu")
                        if ok_ff:
                            # valida o primeiro chunk (mini-header + corpo) pelo CPU
                            for algc, payload, clen in chunks_lzvn(blob_f):
                                if algc == 25:
                                    pp = ctypes.c_void_p()
                                    nn = ctypes.c_uint64(0)
                                    rc_v = lib.gpurar_core_codec_descomprimir(
                                        25, payload, len(payload), clen, None, None,
                                        ctypes.byref(pp), ctypes.byref(nn))
                                    if rc_v != 0:
                                        ok_ff = False
                                    else:
                                        lib.gpurar_core_free(pp)
                                    break
                        checa(ok_ff, f"CUDA LZVN: filtro {fname} fundido no lote GPU "
                                     f"chunk {chunk_t // 1024} KiB (compress+decompress)")
                        blob_cpu_f = cpu_gpurar(dados_gpu, chunk_t, filtro)
                        checa(cuda_dec(blob_cpu_f, len(dados_gpu)) == dados_gpu and
                              cuda_motor() == "gpu",
                              f"CUDA LZVN: CPU->GPU reverte filtro {fname} no "
                              f"dispositivo (chunk {chunk_t // 1024} KiB)")
                # LZVN split 64 KiB: tamanhos pequenos/impares e chunks parciais
                # (metades <13 B, 2a metade vazia/EOS sozinho, fronteira 32 KiB)
                for ln_t in (1, 2, 5, 12, 13, 20, 100, 32767, 32768, 32769,
                             65535, 65536, 65537, 131073):
                    dint = bytes((i * 37 + (i >> 3)) & 255 for i in range(ln_t))
                    for filtro_t in (0, 1) if ln_t in (65537, 131073) else (0,):
                        blob_e = cuda_comp(dint, 64 * 1024, filtro_t)
                        ok_e = cuda_motor() == "gpu" and cuda_dec(blob_e, len(dint)) == dint
                        if ok_e:
                            try:
                                pos_e = 0
                                for algc, payload, clen in chunks_lzvn(blob_e):
                                    esperado = dint[pos_e:pos_e + clen]
                                    pos_e += clen
                                    if algc == 0:
                                        ok_e = ok_e and payload == esperado
                                    else:
                                        hdr = struct.unpack("<8BQ", payload[:16])
                                        ok_e = ok_e and hdr[1] == 25 and hdr[3] == filtro_t
                                        pp = ctypes.c_void_p()
                                        nn = ctypes.c_uint64(0)
                                        rc_v = lib.gpurar_core_codec_descomprimir(
                                            25, payload, len(payload), clen, None, None,
                                            ctypes.byref(pp), ctypes.byref(nn))
                                        if rc_v != 0:
                                            ok_e = False
                                        else:
                                            dec_e = ctypes.string_at(pp, nn.value)
                                            lib.gpurar_core_free(pp)
                                            # codec_descomprimir aplica o reverso do filtro
                                            ok_e = ok_e and dec_e == esperado
                                ok_e = ok_e and pos_e == len(dint)
                            except Exception as e:  # noqa: BLE001
                                ok_e = False
                                print(f"    GPU lzvn split edge {ln_t}: {e!r}")
                        checa(ok_e, f"CUDA LZVN split 64 KiB borda len={ln_t} filtro={filtro_t}")
                # stream corrompido/truncado e lixo: erro limpo, sem crash
                ruins_ok = True
                for ruins in (blob_gpu[:-3], blob_gpu[: max(24, len(blob_gpu) - 40)],
                              b"GPURAR" + bytes([2, 25]) + blob_gpu[8:40],
                              blob_gpu + b"\x00"):
                    try:
                        cuda_dec(ruins, len(dados_gpu) + (1 << 20))
                        ruins_ok = False
                    except RuntimeError as e:
                        if not str(e):
                            ruins_ok = False
                checa(ruins_ok, "CUDA LZVN: 4 streams truncados/corrompidos rejeitados")

            with tempfile.TemporaryDirectory(prefix="gpurar_lzvn_gpu_") as td:
                d = Path(td)
                entrada = d / "entrada.bin"
                entrada.write_bytes(dados_gpu)
                g = d / "lzvn_cuda.gpurar"
                o = d / "lzvn_cuda.out"
                rc1, j1, _ = rodar_json([
                    "compress", str(entrada), "-o", str(g), "--algoritmo", "lzvn",
                    "--motor", "cuda", "--chunk-mib", "0.03125", "--json"])
                rc2, j2, _ = rodar_json([
                    "decompress", str(g), "-o", str(o), "--motor", "cuda", "--json"])
                o_cpu = d / "lzvn_cuda_cpu.out"
                rc3, j3, _ = rodar_json([
                    "decompress", str(g), "-o", str(o_cpu), "--motor", "cpu", "--json"])
                gc = d / "lzvn_cpu.gpurar"
                oc = d / "lzvn_cpu_gpudec.out"
                rc4, j4, _ = rodar_json([
                    "compress", str(entrada), "-o", str(gc), "--algoritmo", "lzvn",
                    "--motor", "cpu", "--json"])
                rc5, j5, _ = rodar_json([
                    "decompress", str(gc), "-o", str(oc), "--motor", "cuda", "--json"])
                gd = d / "lzvn_delta.gpurar"
                od = d / "lzvn_delta.out"
                rc6, j6, _ = rodar_json([
                    "compress", str(entrada), "-o", str(gd), "--algoritmo", "lzvn",
                    "--motor", "cuda", "--filtro", "delta", "--chunk-mib", "0.03125",
                    "--json"])
                rc7, j7, _ = rodar_json([
                    "decompress", str(gd), "-o", str(od), "--motor", "cuda", "--json"])
                checa(rc1 == 0 and rc2 == 0 and rc3 == 0 and rc4 == 0 and rc5 == 0 and
                      rc6 == 0 and rc7 == 0 and
                      j1.get("motor", "").startswith("nativo_cuda") and
                      j2.get("motor", "").startswith("nativo_cuda") and
                      j3.get("motor", "").startswith("nativo_cpu") and
                      j5.get("motor", "").startswith("nativo_cuda") and
                      j6.get("motor", "").startswith("nativo_cuda") and
                      j7.get("motor", "").startswith("nativo_cuda") and
                      o.read_bytes() == dados_gpu and o_cpu.read_bytes() == dados_gpu and
                      oc.read_bytes() == dados_gpu and od.read_bytes() == dados_gpu,
                      "CLI CUDA LZVN: GPU->GPU, GPU->CPU, CPU->GPU e filtro delta em lote")

            print("[GPU: filtros delta/BCJ/shuffle e CRC32/CRC64 em CUDA]")
            rng_f = random.Random(20261225)
            bcj_gpu_data = (b"texto com chamadas e8/e9 " * 4000 + bytes(range(256)) * 200)
            bcj_gpu_data = bytearray(bcj_gpu_data)
            for pos in range(500, len(bcj_gpu_data) - 5, 997):
                bcj_gpu_data[pos] = 0xE8 if (pos // 997) % 2 else 0xE9
                bcj_gpu_data[pos + 1:pos + 5] = (pos * 17).to_bytes(4, "little")
            bcj_gpu_data = bytes(bcj_gpu_data)
            amostras_f = [b"", b"a", b"abc", b"abcd", bytes(range(256)) * 3,
                          rng_f.randbytes(5000), texto, bcj_gpu_data]
            for f, fname in ((1, "delta"), (2, "bcj"), (3, "shuffle")):
                ok_f = True
                for dados_f in amostras_f:
                    exp_e = filtro_enc(f, dados_f)
                    exp_d = filtro_dec(f, exp_e)
                    got_e = cuda_filtro(f, False, dados_f)
                    got_d = cuda_filtro(f, True, exp_e)
                    rev = cuda_filtro(f, True, got_e)
                    if got_e != exp_e or got_d != dados_f or rev != dados_f or exp_d != dados_f:
                        ok_f = False
                        break
                checa(ok_f, f"CUDA filtro {fname}: enc/dec byte-identicos a referencia "
                            f"({len(amostras_f)} amostras, {len(bcj_gpu_data)} B bcj)")
            crc32_ok = True
            for n_c in (0, 1, 7, 511, 512, 513, 4096, 300000, 1 << 20):
                dados_c = rng_f.randbytes(n_c) if n_c not in (300000, 1 << 20) else \
                    (b"abc123" * (n_c // 6 + 1))[:n_c]
                if cuda_crc32(dados_c) != (zlib.crc32(dados_c) & 0xFFFFFFFF):
                    crc32_ok = False
                    break
            checa(crc32_ok, "CUDA CRC32: 9 tamanhos (0..1 MiB) == zlib.crc32")

            # referencia CRC-64/XZ (polinomio refletido 0xC96C5795D7870F42)
            tab64 = []
            for _i in range(256):
                c = _i
                for _k in range(8):
                    c = (0xC96C5795D7870F42 ^ (c >> 1)) if (c & 1) else (c >> 1)
                tab64.append(c)

            def ref_crc64(dados_c: bytes) -> int:
                c = (1 << 64) - 1
                for _b in dados_c:
                    c = tab64[(c ^ _b) & 0xFF] ^ (c >> 8)
                return c ^ ((1 << 64) - 1)

            crc64_ok = cuda_crc64(b"123456789") == 0x995DC9BBDF1939FA
            for n_c in (0, 1, 8, 511, 512, 513, 4096, 50000):
                dados_c = rng_f.randbytes(n_c)
                if cuda_crc64(dados_c) != ref_crc64(dados_c):
                    crc64_ok = False
                    break
            checa(crc64_ok, "CUDA CRC64: vetor 123456789 + 8 tamanhos == referencia XZ")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
