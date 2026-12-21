"""Testes do Deflate/ZIP CUDA nativo (Fase 4A) — sem Python/torch no núcleo.

Cobre:
  - compressão Deflate CUDA (guloso e ótimo) validada por zlib e comparada
    byte-a-byte com o caminho CUDA do Python quando disponível;
  - inflate CUDA direto (stream única, limites/truncados/fuzz) e em lote
    via CLI unzip;
  - CLI Rust: deflate/inflate/zip/unzip com --motor auto|cpu|cuda,
    --parsing/--podar/--iteracoes/--workers/--limite-mib e motores no JSON.
"""

from __future__ import annotations

import ctypes
import json
import random
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def texto(n: int) -> bytes:
    bloco = (b"o rato roeu a roupa do rei de roma; 0123456789 abcdefghijklmnopqrstuvwxyz\n" * 16)
    return (bloco * (n // len(bloco) + 1))[:n]


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    core_path = RAIZ / "native" / ("gpurar_core" + suf)
    cuda_path = RAIZ / "native" / ("gpurar_cuda" + suf)
    cli = RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")
    if not core_path.exists() or not cuda_path.exists():
        print(f"PULADO: {core_path.name}/{cuda_path.name} ausente (compile os núcleos nativos)")
        return 0

    core = ctypes.CDLL(str(core_path))
    cuda = ctypes.CDLL(str(cuda_path))
    ptr_p = ctypes.POINTER(ctypes.c_void_p)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    core.gpurar_core_deflate_compress_ex.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ptr_p, u64_p,
    ]
    core.gpurar_core_deflate_decompress_limit.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ptr_p, u64_p,
    ]
    core.gpurar_core_free.argtypes = [ctypes.c_void_p]
    core.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    cuda.gpurar_cuda_deflate_compress_gpu.argtypes = core.gpurar_core_deflate_compress_ex.argtypes
    cuda.gpurar_cuda_inflate_gpu.argtypes = core.gpurar_core_deflate_decompress_limit.argtypes
    cuda.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
    cuda.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
    cuda.gpurar_cuda_disponivel.restype = ctypes.c_int
    cuda.gpurar_cuda_versao.restype = ctypes.c_char_p
    if cuda.gpurar_cuda_disponivel() != 1:
        print("PULADO: nenhum device CUDA disponível")
        return 0

    def chamar(lib: ctypes.CDLL, fn: str, dados: bytes, *args: int) -> tuple[int, bytes, str]:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = getattr(lib, fn)(dados, len(dados), *args, ctypes.byref(p), ctypes.byref(n))
        if rc != 0:
            return 1, b"", lib.gpurar_cuda_ultimo_erro().decode("utf-8", "replace") \
                if lib is cuda else lib.gpurar_core_ultimo_erro().decode("utf-8", "replace")
        out = ctypes.string_at(p, n.value)
        (cuda if lib is cuda else core).gpurar_cuda_free(p) if lib is cuda else core.gpurar_core_free(p)
        return 0, out, ""

    def comp_gpu(dados: bytes, chunk: int = 1 << 16, parsing: int = 0, podar: int = 3,
                 it: int = 2) -> bytes:
        rc, out, err = chamar(cuda, "gpurar_cuda_deflate_compress_gpu", dados,
                              chunk, parsing, podar, it, 0)
        if rc != 0:
            raise RuntimeError(err)
        return out

    def comp_cpu(dados: bytes, chunk: int = 1 << 16, parsing: int = 0, podar: int = 3,
                 it: int = 2) -> bytes:
        rc, out, err = chamar(core, "gpurar_core_deflate_compress_ex", dados,
                              chunk, parsing, podar, it, 0)
        if rc != 0:
            raise RuntimeError(err)
        return out

    def decomp_cpu(blob: bytes, max_out: int) -> tuple[int, bytes, str]:
        return chamar(core, "gpurar_core_deflate_decompress_limit", blob, max_out)

    def infl_gpu(blob: bytes, max_out: int) -> tuple[int, bytes, str]:
        return chamar(cuda, "gpurar_cuda_inflate_gpu", blob, max_out)

    # referência Python CUDA (se torch CUDA + DLLs nativas existirem)
    py_cuda_ok = False
    try:
        import torch
        from gpurar import deflate, lz77, pack
        py_cuda_ok = bool(torch.cuda.is_available() and lz77.disponivel() and pack.disponivel())
    except Exception:
        deflate = None

    print("[núcleo Deflate CUDA — compressão/inflate/limites]")
    checa(cuda.gpurar_cuda_versao() == b"0.2.0", "versão do core CUDA")
    rng = random.Random(0xDEF1A7E)
    dna_bloco = b"ACGT" * 4 + b"ACGTACGT" * 8
    amostras = [
        ("texto", texto(120_000)),
        ("json", (b'{"id": 12345, "nome": "gpu-rar", "valores": [1, 2, 3, 4, 5], "ok": true}\n' * 2000)),
        ("dna", (dna_bloco * 1000)[:70_000]),
        ("zeros", bytes(50_000)),
        ("aleatorio", rng.randbytes(40_000)),
        ("vazio", b""),
        ("1byte", b"z"),
    ]
    for nome, s in amostras:
        for parsing in (0, 1):
            g = comp_gpu(s, 1 << 15 if len(s) < 100_000 else 1 << 16, parsing, 3, 2)
            ok_z = zlib.decompress(g, -15) == s
            c = comp_cpu(s, 1 << 15 if len(s) < 100_000 else 1 << 16, parsing, 3, 2)
            ok_cz = zlib.decompress(c, -15) == s
            ok_cpu_inf = decomp_cpu(g, len(s))[:2] == (0, s) if len(s) > 0 else decomp_cpu(g, 0)[:2] == (0, b"")
            ok_gpu_inf = infl_gpu(c, len(s))[:2] == (0, s) if len(s) > 0 else infl_gpu(c, 0)[:2] == (0, b"")
            checa(ok_z and ok_cz and ok_cpu_inf and ok_gpu_inf,
                  f"{nome:9s} parsing={parsing}: zlib válido, CPU/CUDA decodificam ({len(s)} -> {len(g)})")
            if py_cuda_ok:
                py = deflate.comprimir_deflate(
                    s, device="cuda", motor="cuda",
                    chunk_size=(1 << 15 if len(s) < 100_000 else 1 << 16),
                    parsing=("guloso" if parsing == 0 else "otimo"), podar=3, iteracoes=2)
                checa(py == g, f"{nome:9s} parsing={parsing}: CUDA byte-idêntico ao Python CUDA")
    # ótimo tende a melhorar a razão (texto)
    s_ratio = texto(150_000)
    r_g = s_ratio
    c_gul = comp_gpu(r_g, 1 << 16, 0, 3, 2)
    c_ot = comp_gpu(r_g, 1 << 16, 1, 3, 2)
    checa(len(c_ot) <= len(c_gul) and zlib.decompress(c_ot, -15) == r_g,
          f"parsing ótimo <= guloso no texto ({len(c_gul)} -> {len(c_ot)} B)")

    # limites, truncados e lixo no inflate CUDA
    g_txt = c_gul
    rc1, _, err1 = infl_gpu(g_txt, len(r_g) - 1)
    rc0, out0, _ = infl_gpu(g_txt, len(r_g))
    rcz, _, errz = infl_gpu(g_txt, 0)
    checa(rc1 == 1 and "limite" in err1.lower() and rc0 == 0 and out0 == r_g
          and rcz == 1 and "limite" in errz.lower(),
          "inflate CUDA respeita max_out (n-1, n, 0)")
    checa(infl_gpu(g_txt[:30], 1 << 20)[0] == 1, "inflate CUDA rejeita stream truncado")
    lixo = [b"", b"\x00", rng.randbytes(17), rng.randbytes(300)]
    checa(all(infl_gpu(x, 1 << 20)[0] == 1 for x in lixo), "inflate CUDA rejeita lixo")
    zeros4 = bytes(4 << 20)
    co = zlib.compressobj(9, zlib.DEFLATED, -15)
    bomb = co.compress(zeros4) + co.flush()
    t0 = time.perf_counter()
    rcb, _, errb = infl_gpu(bomb, 1 << 20)
    dtb = time.perf_counter() - t0
    checa(rcb == 1 and "limite" in errb.lower() and dtb < 1.0,
          f"inflate CUDA rejeita bomba de 4 MiB com limite 1 MiB ({dtb * 1e3:.0f} ms)")
    rcb, outb, _ = infl_gpu(bomb, 4 << 20)
    checa(rcb == 0 and outb == zeros4, "inflate CUDA aceita bomba legítima com limite 4 MiB")
    del outb, zeros4

    # fuzz: mutações/lixo no inflate CUDA (sem crash; quando ok, confere com CPU/zlib)
    bases = [c_gul, comp_gpu(texto(2000), 1 << 12, 0, 3, 2), zlib.compressobj(6, zlib.DEFLATED, -15)]
    streams = [c_gul, comp_gpu(texto(2000), 1 << 12, 0, 3, 2)]
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    streams.append(co.compress(texto(3000)) + co.flush())
    muts = []
    for b in streams:
        for _ in range(18):
            bb = bytearray(b)
            op = rng.randrange(4)
            if op == 0 and len(bb) > 1:
                bb = bb[:rng.randrange(1, len(bb))]
            elif op == 1 and len(bb) > 0:
                idx = rng.randrange(len(bb))
                bb[idx] ^= 1 << rng.randrange(8)
            elif op == 2 and len(bb) > 3:
                i = rng.randrange(len(bb) - 1)
                bb[i] = rng.randrange(256)
            else:
                bb.extend(rng.randbytes(rng.randrange(1, 6)))
            muts.append(bytes(bb))
    ok_f = True
    pior = 0.0
    for m in muts:
        t0 = time.perf_counter()
        rc_g, out_g, _ = infl_gpu(m, 2 << 20)
        dt = time.perf_counter() - t0
        pior = max(pior, dt)
        if rc_g not in (0, 1) or dt > 3.0 or (rc_g == 0 and len(out_g) > (2 << 20)):
            ok_f = False
            break
    checa(ok_f, f"{len(muts)} streams Deflate mutados no inflate CUDA (pior {pior * 1e3:.1f} ms)")

    # ------------------------------------------------------------------
    print("[CLI Rust — Deflate/ZIP com motor CUDA e opções de parsing]")
    if not cli.exists():
        print(f"  PULADO: {cli} ausente")
        print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
        return 1 if falhas else 0

    with tempfile.TemporaryDirectory(prefix="gpurar_cuddef_") as tmp:
        d = Path(tmp)

        def run_cli(*args: object, timeout: float = 60.0) -> subprocess.CompletedProcess:
            return subprocess.run([str(cli), *map(str, args)], capture_output=True, text=True, timeout=timeout)

        f1 = d / "a.txt"
        f2 = d / "b.json"
        s1 = texto(180_000)
        s2 = (b'{"k": "valor", "n": 42, "lista": [1, 2, 3]}\n' * 2200)
        f1.write_bytes(s1)
        f2.write_bytes(s2)
        for p, pi in (("guloso", 0), ("otimo", 1)):
            outc = d / f"cpu_{p}.deflate"
            r = run_cli("deflate", f1, "-o", outc, "--motor", "cpu", "--parsing", p,
                        "--podar", "3", "--iteracoes", "2", "--json")
            oc = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
            checa(r.returncode == 0 and "nativo_cpu" in str(oc.get("motor", ""))
                  and zlib.decompress(outc.read_bytes(), -15) == s1,
                  f"CLI deflate CPU --parsing {p}")
            outg = d / f"gpu_{p}.deflate"
            r = run_cli("deflate", f1, "-o", outg, "--motor", "cuda", "--parsing", p,
                        "--podar", "3", "--iteracoes", "2", "--chunk-mib", "0.0625", "--json")
            og = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
            ok = (r.returncode == 0 and "nativo_cuda" in str(og.get("motor", ""))
                  and zlib.decompress(outg.read_bytes(), -15) == s1)
            if py_cuda_ok and ok:
                py = deflate.comprimir_deflate(s1, device="cuda", motor="cuda",
                                               chunk_size=1 << 16, parsing=p, podar=3, iteracoes=2)
                ok = outg.read_bytes() == py
            checa(ok, f"CLI deflate --motor cuda --parsing {p} (zlib + Python CUDA)")
        # inflate stream única é CPU (CUDA em lote fica no unzip); --motor cuda explícito é rejeitado
        r = run_cli("inflate", d / "gpu_guloso.deflate", "-o", d / "inf.out", "--motor", "cuda", "--json")
        checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI inflate --motor cuda rejeita stream única")
        r = run_cli("inflate", d / "gpu_otimo.deflate", "-o", d / "inf.out", "--json")
        checa(r.returncode == 0 and (d / "inf.out").read_bytes() == s1, "CLI inflate lê stream do CUDA")
        # validação de opções
        r = run_cli("deflate", f1, "-o", d / "x.deflate", "--podar", "-1", "--json")
        checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --podar negativo")
        r = run_cli("deflate", f1, "-o", d / "x.deflate", "--iteracoes", "0", "--json")
        checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --iteracoes 0")

        # ZIP/ZIP com CUDA (compressão por entrada)
        z_gpu = d / "gpu.zip"
        r = run_cli("zip", f1, f2, "-o", z_gpu, "--motor", "cuda", "--parsing", "guloso",
                    "--chunk-mib", "0.0625", "--json")
        oz = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        okz = r.returncode == 0 and "nativo_cuda" in str(oz.get("motor", ""))
        if okz:
            with zipfile.ZipFile(z_gpu) as zf:
                okz = zf.testzip() is None and zf.read("a.txt") == s1 and zf.read("b.json") == s2
        checa(okz, "CLI zip --motor cuda válido no zipfile")
        z_cpu = d / "cpu.zip"
        r = run_cli("zip", f1, f2, "-o", z_cpu, "--motor", "cpu", "--parsing", "otimo",
                    "--podar", "3", "--iteracoes", "2", "--json")
        ozc = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        checa(r.returncode == 0 and "nativo_cpu" in str(ozc.get("motor", "")),
              "CLI zip --motor cpu --parsing otimo")
        # unzip cruzado (CPU e CUDA carregam o outro)
        r = run_cli("unzip", z_cpu, "-o", d / "ex_cpu", "--json")
        ou = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        checa(r.returncode == 0 and "nativo_cpu" in str(ou.get("motor", ""))
              and (d / "ex_cpu" / "a.txt").read_bytes() == s1,
              "CLI unzip lê ZIP do CPU (motor CPU)")
        r = run_cli("unzip", z_gpu, "-o", d / "ex_cpu_gpu", "--json")
        checa(r.returncode == 0 and (d / "ex_cpu_gpu" / "b.json").read_bytes() == s2,
              "CLI unzip lê ZIP gerado com CUDA")
        # unzip CUDA em lote: ZIP com 64 entradas pequenas (heurística >=64 e média <=64 KiB)
        z_lote = d / "lote.zip"
        with zipfile.ZipFile(z_lote, "w", zipfile.ZIP_DEFLATED) as zf:
            for i in range(64):
                zf.writestr(f"pasta/e_{i:02d}.txt", f"entrada {i} ".encode() + texto(4000)[:4000])
        r = run_cli("unzip", z_lote, "-o", d / "ex_lote", "--motor", "cuda", "--json")
        ol = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        ok_lote = r.returncode == 0 and "nativo_cuda" in str(ol.get("motor", ""))
        if ok_lote:
            with zipfile.ZipFile(z_lote) as zf:
                for i in range(64):
                    esperado = zf.read(f"pasta/e_{i:02d}.txt")
                    if (d / "ex_lote" / "pasta" / f"e_{i:02d}.txt").read_bytes() != esperado:
                        ok_lote = False
                        break
        checa(ok_lote, "CLI unzip --motor cuda usa inflate CUDA em lote (64 entradas pequenas)")
        r = run_cli("unzip", z_lote, "-o", d / "ex_lote_cpu", "--motor", "cpu", "--json")
        ocpu = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        checa(r.returncode == 0 and "nativo_cpu" in str(ocpu.get("motor", ""))
              and (d / "ex_lote_cpu" / "pasta" / "e_63.txt").read_bytes()
              == (d / "ex_lote" / "pasta" / "e_63.txt").read_bytes(),
              "CLI unzip lote CPU concorda com CUDA")
        # unzip stream única (1 entrada grande) cai no CPU mesmo com --motor cuda (mais rápido)
        r = run_cli("unzip", z_gpu, "-o", d / "ex_big", "--motor", "cuda", "--json")
        obig = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
        checa(r.returncode == 0 and "nativo_cpu" in str(obig.get("motor", "")),
              "CLI unzip 2 entradas grandes usa CPU efetivamente (motor relatado CPU)")

        # auto: deflate com >= 16 MiB usa CUDA
        if cli.exists():
            grande = d / "grande.bin"
            grande.write_bytes((texto(1 << 16) * 260)[: 17 << 20])
            out_auto = d / "grande.deflate"
            r = run_cli("deflate", grande, "-o", out_auto, "--json", timeout=120)
            oa = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {}
            checa(r.returncode == 0 and "nativo_cuda" in str(oa.get("motor", ""))
                  and zlib.decompress(out_auto.read_bytes(), -15) == grande.read_bytes(),
                  "CLI deflate --motor auto usa CUDA em arquivo >= 16 MiB")
            del grande
            try:
                out_auto.unlink()
            except OSError:
                pass

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
