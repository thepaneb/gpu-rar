"""Benchmark do parsing ótimo paralelo entre chunks (workers=1 x workers=0).

Uso: python tools/bench_opt_paralelo.py [--mib 8] [--reps 2]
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


def medir(fn, reps=2, cuda=False):
    for _ in range(2):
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
    ap.add_argument("--mib", type=float, default=8.0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--iteracoes", type=int, default=3)
    ap.add_argument("--podar", type=int, default=3)
    ap.add_argument("--datasets", default="texto,json,logs,dna")
    ap.add_argument("--chunks-kib", default="1024,256")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not lz77_cpu.disponivel():
        print("lz77_cpu indisponível:", lz77_cpu.motivo_indisponivel())
        return 1
    tem_cuda = torch.cuda.is_available() and lz77.disponivel()
    dev = "cuda" if tem_cuda else "cpu"
    print(f"== Parsing ótimo paralelo (iterações={args.iteracoes}, podar={args.podar}) — "
          f"{args.mib:g} MiB, workers=0 (auto) x workers=1 (sequencial) ==")
    print(f"{'dataset':10s} {'chunkK':>6s} | {'GPU seq':>9s} {'GPU par':>9s} {'speedup':>7s} | "
          f"{'CPU seq':>9s} {'CPU par':>9s} {'speedup':>7s} | {'r':>6s} ok")
    for ds in args.datasets.split(","):
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        for ck in args.chunks_kib.split(","):
            chunk = int(ck) * 1024
            kw = dict(parsing="otimo", iteracoes=args.iteracoes, podar=args.podar,
                      chunk_size=chunk)
            r_seq = deflate.comprimir_deflate(s, device=dev, workers=1, **kw)
            r_par = deflate.comprimir_deflate(s, device=dev, workers=0, **kw)
            t_gs = medir(lambda: deflate.comprimir_deflate(s, device="cuda", workers=1, **kw),
                         args.reps, True) if tem_cuda else float("nan")
            t_gp = medir(lambda: deflate.comprimir_deflate(s, device="cuda", workers=0, **kw),
                         args.reps, True) if tem_cuda else float("nan")
            t_cs = medir(lambda: deflate.comprimir_deflate(s, device="cpu", workers=1, **kw),
                         1)
            t_cp = medir(lambda: deflate.comprimir_deflate(s, device="cpu", workers=0, **kw),
                         1)
            ok = r_seq == r_par and zlib.decompress(r_par, -15) == s
            print(f"{ds:10s} {chunk // 1024:6d} | {t_gs * 1e3:8.0f}ms {t_gp * 1e3:8.0f}ms "
                  f"{t_gs / t_gp:6.2f}x | {t_cs * 1e3:8.0f}ms {t_cp * 1e3:8.0f}ms "
                  f"{t_cs / t_cp:6.2f}x | {len(s) / len(r_par):6.3f} ok={ok}")
    print("\n== Guloso nativo de CPU paralelo por chunks (parsing=guloso, "
          "chunk 1 MiB) ==")
    print(f"{'dataset':10s} | {'CPU seq':>9s} {'CPU par':>9s} {'speedup':>7s} | {'r':>6s} ok")
    for ds in args.datasets.split(","):
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        kw = dict(device="cpu", parsing="guloso", chunk_size=1 << 20)
        r_seq = deflate.comprimir_deflate(s, workers=1, **kw)
        r_par = deflate.comprimir_deflate(s, workers=0, **kw)
        t_seq = medir(lambda: deflate.comprimir_deflate(s, workers=1, **kw), 1)
        t_par = medir(lambda: deflate.comprimir_deflate(s, workers=0, **kw), 1)
        ok = r_seq == r_par and zlib.decompress(r_par, -15) == s
        print(f"{ds:10s} | {t_seq * 1e3:8.0f}ms {t_par * 1e3:8.0f}ms "
              f"{t_seq / t_par:6.2f}x | {len(s) / len(r_par):6.3f} ok={ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
