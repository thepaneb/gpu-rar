"""Benchmark do parsing ótimo (DP): guloso x ótimo (podado/exato/rápido) x zlib6.

Uso: python tools/bench_opt.py [--mib 1] [--reps 3] [--iteracoes 3] [--podar 3]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import zlib
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import data, deflate, lz77, lz77_cpu  # noqa: E402

MIB = 1 << 20


def medir(fn, reps=3, cuda=False):
    for _ in range(3):
        fn()
    if cuda:
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=float, default=1.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--iteracoes", type=int, default=3)
    ap.add_argument("--podar", type=int, default=3)
    ap.add_argument("--datasets", default="texto,json,logs,dna,aleatorio")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not lz77_cpu.disponivel():
        print("lz77_cpu indisponível:", lz77_cpu.motivo_indisponivel())
        return 1
    tem_cuda = torch.cuda.is_available() and lz77.disponivel()
    dev = "cuda" if tem_cuda else "cpu"
    it = args.iteracoes
    p0 = args.podar
    print(f"== Parsing ótimo (C=128, chunk 1 MiB) — {args.mib:g} MiB ==")
    print(f"  ótimo       = {it} iterações, podar={p0} (default)")
    print(f"  ótimo exato = {it} iterações, podar=0 (todos os comprimentos)")
    print(f"  ótimo rápido= max(1,{it - 1}) iterações, podar=3")
    print(f"{'dataset':10s} | {'guloso GPU':>15s} {'r':>6s} | {'ótimo GPU':>15s} {'r':>6s} | "
          f"{'exato GPU':>15s} {'r':>6s} | {'rápido GPU':>15s} {'r':>6s} | {'zlib6':>14s} {'r':>6s}")
    for ds in args.datasets.split(","):
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        n = len(s)
        cfg = {
            "guloso": dict(device=dev),
            "otimo": dict(device=dev, parsing="otimo", iteracoes=it, podar=p0),
            "exato": dict(device=dev, parsing="otimo", iteracoes=it, podar=0),
            "rapido": dict(device=dev, parsing="otimo", iteracoes=max(1, it - 1),
                           podar=3),
        }
        res = {}
        for nome, kw in cfg.items():
            r = deflate.comprimir_deflate(s, **kw)
            t = medir(lambda kw=kw: deflate.comprimir_deflate(s, **kw), args.reps, tem_cuda)
            res[nome] = (t, n / len(r), r)
        zr = zlib.compress(s, 6)
        tz = medir(lambda: zlib.compress(s, 6), args.reps)
        ok = (zlib.decompress(res["otimo"][2], -15) == s
              and deflate.comprimir_deflate(s, device="cpu") == res["guloso"][2])
        tc = medir(lambda: deflate.comprimir_deflate(
            s, device="cpu", parsing="otimo", iteracoes=it, podar=p0), 1)
        print(f"{ds:10s} | {res['guloso'][0] * 1e3:6.1f} ms {res['guloso'][1]:6.3f} | "
              f"{res['otimo'][0] * 1e3:6.1f} ms {res['otimo'][1]:6.3f} | "
              f"{res['exato'][0] * 1e3:6.1f} ms {res['exato'][1]:6.3f} | "
              f"{res['rapido'][0] * 1e3:6.1f} ms {res['rapido'][1]:6.3f} | "
              f"{tz * 1e3:7.1f} ms {n / len(zr):6.3f} ok={ok} cpu_otimo={tc * 1e3:.0f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
