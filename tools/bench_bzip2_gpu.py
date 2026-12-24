#!/usr/bin/env python
"""Benchmark reproduzível: bzip2 CPU (vendor/core) vs BWT em GPU (hook CUDA).

Mede `codec_comprimir` (ID 21, bzip2, nível 9) nas DLLs `gpurar_core` e
`gpurar_cuda`. O decode usa o mesmo código vendor; o ganho medido é do
caminho de compressão (BWT na GPU quando o hook está ativo).

Uso:
  .venv/Scripts/python.exe tools/bench_bzip2_gpu.py
  .venv/Scripts/python.exe tools/bench_bzip2_gpu.py --json results/bench_bzip2_gpu.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import statistics
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SUF = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")


def carregar(nome: str, prefixo: str):
    lib = ctypes.CDLL(str(RAIZ / "native" / nome))
    getattr(lib, prefixo + "free").argtypes = [ctypes.c_void_p]
    getattr(lib, prefixo + "ultimo_erro").restype = ctypes.c_char_p
    getattr(lib, prefixo + "codec_comprimir").argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    getattr(lib, prefixo + "codec_comprimir").restype = ctypes.c_int
    return lib, prefixo


def comprimir(lib, prefixo: str, data: bytes, nivel: int = 9) -> tuple[bytes, float]:
    out = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    t0 = time.perf_counter()
    rc = getattr(lib, prefixo + "codec_comprimir")(
        21, data, len(data), nivel, 0, None, None, ctypes.byref(out), ctypes.byref(n))
    dt = time.perf_counter() - t0
    if rc != 0:
        err = getattr(lib, prefixo + "ultimo_erro")()
        raise RuntimeError(err.decode("utf-8", "replace") if err else "erro")
    b = ctypes.string_at(out, n.value)
    getattr(lib, prefixo + "free")(out)
    return b, dt


def bench(lib, prefixo: str, data: bytes, reps: int) -> dict:
    tempos = []
    comp = b""
    for _ in range(reps):
        comp, dt = comprimir(lib, prefixo, data, 9)
        tempos.append(dt)
    return {
        "ms_mediana": round(statistics.median(tempos) * 1000, 2),
        "ms_min": round(min(tempos) * 1000, 2),
        "bytes": len(comp),
    }


def montar_dados() -> dict[str, bytes]:
    rnd = random.Random(20261223)
    base_texto = (
        b"O rato roeu a roupa do rei de Roma. The quick brown fox jumps over the lazy dog. "
        b"gpu-rar comprime blocos com BWT+MTF+RLE+Huffman; bzip2 usa pipeline semelhante.\n"
    )
    base_log = b"".join(
        f"2026-12-23 10:{i%60:02d}:{(i*7)%60:02d} INFO worker={i%8} req={100000+i} status=200 ms={10+(i%97)}\n".encode()
        for i in range(20000)
    )
    base_json = b"".join(
        f'{{"id":{i},"nome":"item-{i%500}","ativo":true,"score":{(i*13)%1000},"tags":["a","b","c"]}}\n'.encode()
        for i in range(20000)
    )
    base_codigo = (RAIZ / "gpurar" / "codecs.py").read_bytes() * 200
    return {
        "texto": (base_texto * 200000),
        "log": base_log * 50,
        "json": base_json * 50,
        "codigo": base_codigo,
        "random": rnd.randbytes(8_000_000),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="salva resultado JSON")
    ap.add_argument("--reps-pequeno", type=int, default=7)
    ap.add_argument("--reps-grande", type=int, default=3)
    args = ap.parse_args()

    core, pc = carregar(f"gpurar_core{SUF}", "gpurar_core_")
    cuda, pu = carregar(f"gpurar_cuda{SUF}", "gpurar_cuda_")
    disp = getattr(cuda, "gpurar_cuda_disponivel")
    disp.restype = ctypes.c_int
    if disp() != 1:
        print("CUDA indisponivel; benchmark requer device.", file=sys.stderr)
        return 2

    dados = montar_dados()
    tamanhos = [100_000, 1_000_000, 8_000_000]
    casos = ["texto", "log", "json", "codigo", "random"]

    # aquecimento
    for base in (dados["texto"], dados["random"]):
        for _ in range(4):
            comprimir(cuda, pu, base[:1_000_000], 9)
        for _ in range(2):
            comprimir(core, pc, base[:1_000_000], 9)

    linhas = []
    print(f"{'caso':<8} {'tamanho':>9} {'cpu ms':>9} {'gpu ms':>9} {'speedup':>8} {'saida':>10}")
    for nome in casos:
        for n in tamanhos:
            data = dados[nome][:n]
            reps = args.reps_pequeno if n <= 1_000_000 else args.reps_grande
            rc = bench(core, pc, data, reps)
            rg = bench(cuda, pu, data, reps)
            sp = rc["ms_mediana"] / rg["ms_mediana"] if rg["ms_mediana"] else 0.0
            linha = {
                "caso": nome, "n": n, "cpu_ms": rc["ms_mediana"], "gpu_ms": rg["ms_mediana"],
                "speedup": round(sp, 3), "bytes_cpu": rc["bytes"], "bytes_gpu": rg["bytes"], "reps": reps,
            }
            linhas.append(linha)
            print(f"{nome:<8} {n:>9} {rc['ms_mediana']:>9.2f} {rg['ms_mediana']:>9.2f} {sp:>7.2f}x {rg['bytes']:>10}")
    res = {"codec": "bzip2", "nivel": 9, "linhas": linhas}
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
