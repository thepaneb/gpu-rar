"""Fuzz determinístico e hardening dos decoders nativos (.gpurar, Deflate, CUDA e CLI Rust).

Verifica que entradas aleatórias/mutadas/truncadas e bombas de expansão:
  - nunca derrubam o processo (retornam 0/1 e erro claro);
  - rejeitam streams truncados e limites de saída (``--limite-mib``/``*_limit``);
  - bloqueiam zip bombs declaradas, subdeclaradas e por limite total no unzip;
  - mantêm CUDA e CLI Rust coerentes com o núcleo CPU.

Execução determinística (seed fixa); sem dependência de GPU/Rust (pula se ausentes).
"""

from __future__ import annotations

import ctypes
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def texto(n: int) -> bytes:
    bloco = (b"o rato roeu a roupa do rei de roma; 0123456789 abcdefghijklmnopqrstuvwxyz\n" * 16)
    return (bloco * (n // len(bloco) + 1))[:n]


def zraw(dados: bytes, nivel: int = 6) -> bytes:
    co = zlib.compressobj(nivel, zlib.DEFLATED, -15)
    return co.compress(dados) + co.flush()


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    core_path = RAIZ / "native" / ("gpurar_core" + suf)
    if not core_path.exists():
        print(f"PULADO: {core_path} ausente (compile o núcleo nativo primeiro)")
        return 0
    lib = ctypes.CDLL(str(core_path))
    lib.gpurar_core_gpurar_compress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    for nome in ("gpurar_core_gpurar_decompress", "gpurar_core_deflate_decompress"):
        getattr(lib, nome).argtypes = [
            ctypes.c_char_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
    for nome in ("gpurar_core_gpurar_decompress_limit", "gpurar_core_deflate_decompress_limit"):
        getattr(lib, nome).argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
    lib.gpurar_core_deflate_compress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p

    def chamar(nome: str, dados: bytes, *extras: int) -> tuple[int, bytes, str]:
        ptr = ctypes.c_void_p()
        ln = ctypes.c_uint64(0)
        rc = getattr(lib, nome)(dados, len(dados), *extras, ctypes.byref(ptr), ctypes.byref(ln))
        erro = lib.gpurar_core_ultimo_erro().decode("utf-8", "replace")
        if rc != 0:
            return 1, b"", erro
        out = ctypes.string_at(ptr, ln.value)
        lib.gpurar_core_free(ptr)
        return 0, out, erro

    def comp_nat(dados: bytes, chunk: int = 1 << 15, alg: int = 2) -> bytes:
        rc, out, err = chamar("gpurar_core_gpurar_compress", dados, chunk, alg)
        if rc != 0:
            raise RuntimeError(err)
        return out

    def decomp_nat(blob: bytes, limite: int | None = None) -> tuple[int, bytes, str]:
        if limite is None:
            return chamar("gpurar_core_gpurar_decompress", blob)
        return chamar("gpurar_core_gpurar_decompress_limit", blob, limite)

    def def_comp_nat(dados: bytes, chunk: int = 1 << 15) -> bytes:
        rc, out, err = chamar("gpurar_core_deflate_compress", dados, chunk)
        if rc != 0:
            raise RuntimeError(err)
        return out

    def def_decomp_nat(blob: bytes, limite: int | None = None) -> tuple[int, bytes, str]:
        if limite is None:
            return chamar("gpurar_core_deflate_decompress", blob)
        return chamar("gpurar_core_deflate_decompress_limit", blob, limite)

    # seed configurável para fuzz contínuo/noturno (default 0xC0FFEE)
    try:
        seed = int(os.environ.get("GPURAR_FUZZ_SEED", str(0xC0FFEE)), 0)
    except ValueError:
        seed = 0xC0FFEE
    if seed != 0xC0FFEE:
        print(f"  (seed do fuzz: {seed})")
    rng = random.Random(seed)
    cli = RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")

    # ------------------------------------------------------------------
    # 1) .gpurar: truncamentos, mutações, lixo e cabeçalhos extremos
    # ------------------------------------------------------------------
    print("[fuzz .gpurar — truncamentos/mutações/lixo]")
    amostras = [
        texto(2500),
        bytes(2000),
        rng.randbytes(1200),
        b"A" * 777 + texto(900),
    ]
    val_blobs = [comp_nat(s, 1024, 2) for s in amostras[:3]] + [comp_nat(amostras[3], 1024, 1)]
    for bi, blob in enumerate(val_blobs):
        # todo prefixo próprio (amostrado se grande) deve ser rejeitado
        cortes = sorted(set([1, 2, 6, 12, 20, len(blob) - 1] +
                            [rng.randrange(1, len(blob)) for _ in range(12)]))
        ok = True
        for c in cortes:
            if c <= 0 or c >= len(blob):
                continue
            t0 = time.perf_counter()
            rc, _, _ = decomp_nat(blob[:c])
            if rc != 1 or time.perf_counter() - t0 > 1.0:
                ok = False
                break
        checa(ok, f"blob {bi}: {len(cortes)} truncamentos rejeitados")
        rc, out, _ = decomp_nat(blob)
        checa(rc == 0 and len(out) > 0, f"blob {bi}: original decodifica")

    mutacoes = []
    for blob in val_blobs:
        for _ in range(35):
            b = bytearray(blob)
            op = rng.randrange(6)
            if op == 0 and len(b) > 1:
                b = b[:rng.randrange(1, len(b))]
            elif op == 1 and len(b) > 0:
                for _ in range(rng.randrange(1, 9)):
                    idx = rng.randrange(len(b))
                    b[idx] ^= 1 << rng.randrange(8)
            elif op == 2 and len(b) > 4:
                i = rng.randrange(len(b) - 1)
                j = min(len(b), i + rng.randrange(1, 24))
                b[i:j] = rng.randbytes(j - i)
            elif op == 3 and len(b) > 4:
                i = rng.randrange(len(b) - 1)
                j = min(len(b), i + rng.randrange(1, 24))
                b[i:j] = bytes(j - i)
            elif op == 4:
                b.extend(rng.randbytes(rng.randrange(1, 16)))
            else:
                # sobrescreve o cabeçalho/chunk com valores extremos
                for pos in (6, 7, 8, 15, 16, 24, 25, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45):
                    if pos < len(b) and rng.random() < 0.5:
                        b[pos] = rng.choice([0, 1, 2, 0x7F, 0x80, 0xFF])
            mutacoes.append(bytes(b))
    ok_mut = True
    pior = 0.0
    for m in mutacoes:
        t0 = time.perf_counter()
        rc, out, err = decomp_nat(m)
        dt = time.perf_counter() - t0
        pior = max(pior, dt)
        if rc not in (0, 1) or (rc == 1 and not err) or (rc == 0 and len(out) > 4 << 20) or dt > 2.0:
            ok_mut = False
            break
    checa(ok_mut, f"{len(mutacoes)} mutações de .gpurar tratadas (pior {pior * 1e3:.1f} ms)")

    # lixo aleatório e cabeçalhos estruturados extremos
    lixo = [b"", b"G", b"GPURAR"] + [rng.randbytes(n) for n in (3, 16, 64, 300)]
    lixo += [b"GPURAR" + bytes([2, 2]) + struct.pack("<QQ", 0, 0xFFFFFFFF),
             b"GPURAR" + bytes([2, 2]) + struct.pack("<QQ", 0, 0) + struct.pack("<QI", 0xFFFFFFFF, 0) + b"x",
             b"GPURAR" + bytes([9, 2]) + struct.pack("<QQ", 0, 0),
             b"GPURAR" + bytes([1, 2]) + struct.pack("<QQ", 10, 1) + struct.pack("<QI", 10, 0xFFFFFFFF) + struct.pack("<Q", 0)]
    ok_lixo = True
    for g in lixo:
        rc, _, err = decomp_nat(g)
        if rc != 1 or not err:
            ok_lixo = False
            break
    checa(ok_lixo, f"{len(lixo)} entradas de lixo/cabeçalho inválido rejeitadas")

    # cabeçalho válido com chunk declarando 17 MiB em payload de 1 byte: rejeita
    # pelo limite de chunk SEM alocar
    gigante = bytearray(comp_nat(texto(2000), 1 << 20, 2))
    # localiza 1o chunk (offset 6+1+1+8+8=24) e altera clen para 17 MiB
    bomb_chunk = bytearray(gigante)
    bomb_chunk[24:32] = struct.pack("<Q", 17 << 20)
    t0 = time.perf_counter()
    rc, _, err = decomp_nat(bytes(bomb_chunk))
    dt = time.perf_counter() - t0
    checa(rc == 1 and "limite" in err.lower() and dt < 0.5,
          f"chunk declarado 17 MiB rejeitado sem alocar ({dt * 1e3:.1f} ms: {err})")
    # chunk raw com comp != clen
    raw_bad = (b"GPURAR" + bytes([2, 0]) + struct.pack("<QQ", 5, 1) +
               struct.pack("<QI", 5, 0) + struct.pack("<Q", 1) + bytes([0]) + b"x")
    rc, _, _ = decomp_nat(raw_bad)
    checa(rc == 1, "chunk raw com comp != clen rejeitado")

    # limite de saída explícito (decompress_limit)
    base_txt = texto(120_000)
    blob_txt = comp_nat(base_txt, 1 << 16, 2)
    rc1, _, err1 = decomp_nat(blob_txt, len(base_txt) - 1)
    rc0, out0, _ = decomp_nat(blob_txt, len(base_txt))
    rcz, _, errz = decomp_nat(blob_txt, 0)
    checa(rc1 == 1 and "limite" in err1.lower() and rc0 == 0 and out0 == base_txt
          and rcz == 1 and "limite" in errz.lower(),
          "gpurar_decompress_limit respeita max_out (n-1, n, 0)")

    # ------------------------------------------------------------------
    # 2) Deflate: truncamentos, mutações, lixo e bomba de expansão
    # ------------------------------------------------------------------
    print("[fuzz Deflate — truncamentos/mutações/bomba]")
    bases = [
        ("dynamic", zraw(texto(3500), 9)),
        ("fixed", zraw(b"abracadabra " * 200, 1)),
        ("stored", zraw(rng.randbytes(500), 0)),
    ]
    for nome, b in bases:
        ok_trunc = True
        for corte in range(1, len(b)):
            rc, _, _ = def_decomp_nat(b[:corte])
            if rc != 1:
                ok_trunc = False
                break
        rc, out, _ = def_decomp_nat(b)
        checa(rc == 0, f"deflate {nome}: original decodifica ({len(b)} B)")
        checa(ok_trunc, f"deflate {nome}: todos os {len(b) - 1} truncamentos rejeitados")

    dmut = []
    for _, b in bases:
        for _ in range(40):
            bb = bytearray(b)
            op = rng.randrange(5)
            if op == 0 and len(bb) > 1:
                bb = bb[:rng.randrange(1, len(bb))]
            elif op == 1 and len(bb) > 0:
                for _ in range(rng.randrange(1, 6)):
                    idx = rng.randrange(len(bb))
                    bb[idx] ^= 1 << rng.randrange(8)
            elif op == 2 and len(bb) > 3:
                i = rng.randrange(len(bb) - 1)
                j = min(len(bb), i + rng.randrange(1, 16))
                bb[i:j] = rng.randbytes(j - i)
            elif op == 3 and len(bb) > 3:
                i = rng.randrange(len(bb) - 1)
                j = min(len(bb), i + rng.randrange(1, 16))
                bb[i:j] = bytes(j - i)
            else:
                bb.extend(rng.randbytes(rng.randrange(1, 12)))
            dmut.append(bytes(bb))
    dmut += [rng.randbytes(n) for n in (0, 1, 2, 3, 5, 10, 50, 200, 900)]
    ok_dm = True
    pior = 0.0
    for m in dmut:
        t0 = time.perf_counter()
        rc, out, err = def_decomp_nat(m)
        dt = time.perf_counter() - t0
        pior = max(pior, dt)
        if rc not in (0, 1) or (rc == 1 and not err) or (rc == 0 and len(out) > 8 << 20) or dt > 2.0:
            ok_dm = False
            break
    checa(ok_dm, f"{len(dmut)} mutações/lixo Deflate tratados (pior {pior * 1e3:.1f} ms)")

    # bomba: 4 MiB de zeros comprimidos em ~4 KB; limite de 1 MiB aborta cedo
    bomb_deflate = zraw(bytes(4 << 20), 9)
    t0 = time.perf_counter()
    rc, _, err = def_decomp_nat(bomb_deflate, 1 << 20)
    dt = time.perf_counter() - t0
    checa(len(bomb_deflate) < 8192 and rc == 1 and "limite" in err.lower() and dt < 0.5,
          f"bomba Deflate 4 MiB ({len(bomb_deflate)} B) rejeitada com limite 1 MiB ({dt * 1e3:.1f} ms)")
    rc, _, err0 = def_decomp_nat(bomb_deflate, 0)
    checa(rc == 1 and "limite" in err0.lower(), "limite 0 rejeita saída não vazia")
    rc, out, _ = def_decomp_nat(bomb_deflate, 4 << 20)
    checa(rc == 0 and out == bytes(4 << 20), "limite exato de 4 MiB aceita a bomba legítima")
    # esvaziar depois (evita manter 4 MiB no teste)
    out = b""

    # ------------------------------------------------------------------
    # 3) CUDA: mesmos blobs mutados/lixo devem concordar com o CPU
    # ------------------------------------------------------------------
    print("[fuzz CUDA — CPU x CUDA em entradas mutadas]")
    cuda_path = RAIZ / "native" / ("gpurar_cuda" + suf)
    usa_cuda = False
    if not cuda_path.exists():
        print(f"  PULADO: {cuda_path} ausente")
    else:
        gpu = ctypes.CDLL(str(cuda_path))
        gpu.gpurar_cuda_gpurar_decompress.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
        gpu.gpurar_cuda_gpurar_decompress_limit.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
        gpu.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
        gpu.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
        gpu.gpurar_cuda_disponivel.restype = ctypes.c_int
        gpu.gpurar_cuda_ultimo_motor.restype = ctypes.c_char_p
        if gpu.gpurar_cuda_disponivel() != 1:
            print("  PULADO: nenhum device CUDA disponível")
        else:
            usa_cuda = True

            def cuda_decomp(blob: bytes) -> tuple[int, bytes, str]:
                ptr = ctypes.c_void_p()
                ln = ctypes.c_uint64(0)
                rc = gpu.gpurar_cuda_gpurar_decompress(blob, len(blob), ctypes.byref(ptr), ctypes.byref(ln))
                err = gpu.gpurar_cuda_ultimo_erro().decode("utf-8", "replace")
                if rc != 0:
                    return 1, b"", err
                out = ctypes.string_at(ptr, ln.value)
                gpu.gpurar_cuda_free(ptr)
                return 0, out, err

            ok_eq = True
            for m in mutacoes[:40] + lixo[:4]:
                rc_cpu, out_cpu, _ = decomp_nat(m)
                rc_gpu, out_gpu, _ = cuda_decomp(m)
                if rc_cpu != rc_gpu or (rc_cpu == 0 and out_cpu != out_gpu):
                    ok_eq = False
                    break
            checa(ok_eq, "44 entradas mutadas/lixo: CPU e CUDA concordam (rc e bytes)")
            rc, out, err = cuda_decomp(blob_txt)
            checa(rc == 0 and out == base_txt, "CUDA decodifica blob válido")
            # limite explícito no CUDA
            ptr = ctypes.c_void_p()
            ln = ctypes.c_uint64(0)
            rc = gpu.gpurar_cuda_gpurar_decompress_limit(
                blob_txt, len(blob_txt), len(base_txt) - 1, ctypes.byref(ptr), ctypes.byref(ln))
            err = gpu.gpurar_cuda_ultimo_erro().decode("utf-8", "replace")
            checa(rc == 1 and "limite" in err.lower(), "CUDA decompress_limit rejeita acima do limite")

    # ------------------------------------------------------------------
    # 4) CLI Rust: zip bombs, stream subdeclarado, limites e fuzz ponta a ponta
    # ------------------------------------------------------------------
    print("[fuzz/hardening CLI Rust — zip bomb/limites]")
    if not cli.exists():
        print(f"  PULADO: {cli} ausente")
    else:
        with tempfile.TemporaryDirectory(prefix="gpurar_fuzz_") as tmp:
            d = Path(tmp)

            def run_cli(*args: object, timeout: float = 20.0) -> subprocess.CompletedProcess:
                return subprocess.run([str(cli), *map(str, args)], capture_output=True, text=True, timeout=timeout)

            # zip bomb declarada (4 MiB zeros em ~4 KB) contra --limite-mib 1
            bomb_zip = d / "bomb.zip"
            zeros4 = bytes(4 << 20)
            with zipfile.ZipFile(bomb_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("zeros.bin", zeros4)
            saida_b = d / "bomb_out"
            r = run_cli("unzip", bomb_zip, "-o", saida_b, "--limite-mib", "1", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout and "limite" in r.stdout.lower()
                  and not (saida_b / "zeros.bin").exists(),
                  f"unzip rejeita zip bomb declarada (4 MiB > 1 MiB): {r.stdout.strip()[:120]}")
            # sem limite explícito grande: o mesmo zip extrai normalmente
            saida_ok = d / "ok_out"
            r = run_cli("unzip", bomb_zip, "-o", saida_ok, "--limite-mib", "8", "--json")
            checa(r.returncode == 0 and (saida_ok / "zeros.bin").read_bytes() == zeros4,
                  "unzip aceita a mesma entrada com limite suficiente (8 MiB)")

            # zip bomb subdeclarada: cabecalho central diz 100 bytes, deflate expande 4 MiB
            lie_zip = d / "lie.zip"
            with zipfile.ZipFile(lie_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("lie.bin", zeros4)
            zb = bytearray(lie_zip.read_bytes())
            eocd = zb.rfind(b"PK\x05\x06")
            cd_off = struct.unpack_from("<I", zb, eocd + 16)[0]
            assert zb[cd_off:cd_off + 4] == b"PK\x01\x02"
            struct.pack_into("<I", zb, cd_off + 24, 100)   # usize declarado = 100
            lie_zip.write_bytes(bytes(zb))
            saida_l = d / "lie_out"
            t0 = time.perf_counter()
            r = run_cli("unzip", lie_zip, "-o", saida_l, "--json")
            dt = time.perf_counter() - t0
            checa(r.returncode == 1 and "limite" in r.stdout.lower() and dt < 2.0
                  and not (saida_l / "lie.bin").exists(),
                  f"unzip aborta stream que expande alem do usize declarado ({dt * 1e3:.0f} ms)")

            # limite total: duas entradas de 700 KiB > 1 MiB somadas
            duas = d / "duas.zip"
            with zipfile.ZipFile(duas, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("a.bin", texto(700 * 1024))
                zf.writestr("b.bin", texto(700 * 1024))
            r = run_cli("unzip", duas, "-o", d / "duas_out", "--limite-mib", "1", "--json")
            checa(r.returncode == 1 and "limite" in r.stdout.lower(),
                  "unzip rejeita soma das entradas acima do limite total")

            # inflate com limite e bomba
            bomb_def = zraw(zeros4, 9)
            bd = d / "bomb.deflate"
            bd.write_bytes(bomb_def)
            out_bd = d / "bomb_inflate.out"
            r = run_cli("inflate", bd, "-o", out_bd, "--limite-mib", "1", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout and not out_bd.exists(),
                  "CLI inflate --limite-mib 1 rejeita bomba de 4 MiB")
            small = zraw(texto(5000), 6)
            ps = d / "small.deflate"
            ps.write_bytes(small)
            r = run_cli("inflate", ps, "-o", d / "small.out")
            checa(r.returncode == 0 and (d / "small.out").read_bytes() == texto(5000),
                  "CLI inflate normal continua funcionando")

            # decompress .gpurar com --limite-mib 1 acima de 1 MiB de saida
            grande_txt = texto(1_300_000)
            gblob = d / "grande.gpurar"
            gblob.write_bytes(comp_nat(grande_txt, 1 << 20, 2))
            r = run_cli("decompress", gblob, "-o", d / "grande_limit.out", "--limite-mib", "1", "--json")
            checa(r.returncode == 1 and "limite" in r.stdout.lower()
                  and not (d / "grande_limit.out").exists(),
                  "CLI decompress --limite-mib 1 rejeita .gpurar > 1 MiB")
            r = run_cli("decompress", gblob, "-o", d / "grande.ok", "--json")
            checa(r.returncode == 0 and (d / "grande.ok").read_bytes() == grande_txt,
                  "CLI decompress com limite default (1024 MiB) decodifica normalmente")
            # chunk-mib acima do teto do núcleo é rejeitado na CLI
            r = run_cli("compress", gblob, "-o", d / "x.gpurar", "--chunk-mib", "17", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --chunk-mib > 16")

            # fuzz ponta a ponta na CLI: .gpurar e Deflate mutados/lixo
            ok_cli_fuzz = True
            casos_g = [d / f"mut{i}.gpurar" for i in range(6)]
            casos_d = [d / f"mut{i}.deflate" for i in range(6)]
            for i in range(6):
                casos_g[i].write_bytes(mutacoes[i * 7 % len(mutacoes)])
                casos_d[i].write_bytes(dmut[i * 5 % len(dmut)])
            for p in casos_g + [d / "lixo.gpurar", d / "vazio.gpurar"]:
                if p.name == "lixo.gpurar":
                    p.write_bytes(rng.randbytes(33))
                elif p.name == "vazio.gpurar":
                    p.write_bytes(b"")
                r = run_cli("decompress", p, "-o", d / (p.name + ".out"), "--json", timeout=10)
                if r.returncode not in (0, 1):
                    ok_cli_fuzz = False
                    break
                if r.returncode == 1 and '"ok": false' not in r.stdout:
                    ok_cli_fuzz = False
                    break
            for p in casos_d + [d / "lixo.deflate", d / "vazio.deflate"]:
                if p.name == "lixo.deflate":
                    p.write_bytes(rng.randbytes(37))
                elif p.name == "vazio.deflate":
                    p.write_bytes(b"")
                r = run_cli("inflate", p, "-o", d / (p.name + ".out"), "--json", timeout=10)
                if r.returncode not in (0, 1) or (r.returncode == 1 and '"ok": false' not in r.stdout):
                    ok_cli_fuzz = False
                    break
            checa(ok_cli_fuzz, "CLI Rust lida com .gpurar/Deflate mutados e lixo (JSON ok true/false)")

            # 4A: opções novas e caminho CUDA no hardening (sem GPU, validação/limites valem)
            r = run_cli("unzip", bomb_zip, "-o", d / "bomb_cuda_out", "--motor", "cuda",
                        "--limite-mib", "1", "--json")
            checa(r.returncode == 1 and "limite" in r.stdout.lower()
                  and not (d / "bomb_cuda_out" / "zeros.bin").exists(),
                  "unzip --motor cuda rejeita zip bomb declarada antes do inflate")
            r = run_cli("inflate", ps, "-o", d / "x_cuda.out", "--motor", "cuda", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout,
                  "inflate --motor cuda em stream única é rejeitado (CUDA é em lote)")
            r = run_cli("deflate", ps, "-o", d / "x.deflate", "--podar", "-1", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --podar negativo")
            r = run_cli("deflate", ps, "-o", d / "x.deflate", "--iteracoes", "0", "--json")
            checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --iteracoes 0")

            # zip corrompido/mutado não derruba o unzip
            ok_zip_fuzz = True
            bom_base = (d / "bomb.zip").read_bytes()
            for i in range(5):
                zb2 = bytearray(bom_base)
                idx = rng.randrange(len(zb2))
                zb2[idx] ^= 1 << rng.randrange(8)
                if i == 0:
                    zb2 = zb2[: rng.randrange(1, len(zb2))]
                p = d / f"zmut{i}.zip"
                p.write_bytes(bytes(zb2))
                r = run_cli("unzip", p, "-o", d / f"zmut{i}_out", "--json", timeout=10)
                if r.returncode not in (0, 1):
                    ok_zip_fuzz = False
                    break
            checa(ok_zip_fuzz, "CLI unzip lida com ZIPs mutados/truncados sem travar")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
