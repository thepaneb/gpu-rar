"""Compara rANS: torch CPU x torch GPU x kernel CUDA nativo (e cita nvCOMP ANS).

Uso: python tools/bench_rans_native.py [--sizes 8] [--reps 5] [--out results/rans_native.csv]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import data, kernels, native  # noqa: E402

MIB = 1 << 20


def medir(fn, reps: int, cuda: bool) -> float:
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
    ap.add_argument("--datasets", default="texto,json,logs,dna,aleatorio")
    ap.add_argument("--sizes", default="8")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results/rans_native.csv")
    args = ap.parse_args()
    torch.set_num_threads(1)

    if not native.disponivel():
        print("biblioteca nativa indisponivel:", native.motivo_indisponivel())
        return 1
    tem_cuda = torch.cuda.is_available()
    sizes = [float(s) for s in args.sizes.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    linhas: list[dict] = []

    def registrar(ds, mb, impl, n, t_c, t_d, tam, ok):
        linhas.append({
            "dataset": ds, "mib": mb, "implementacao": impl,
            "compress_ms": t_c * 1e3, "decompress_ms": t_d * 1e3,
            "compress_mib_s": (n / MIB) / t_c, "decompress_mib_s": (n / MIB) / t_d,
            "razao": n / tam, "ok": int(ok),
        })
        print(f"{ds:9s} {mb:4g}MiB {impl:11s} comp {t_c * 1e3:8.1f} ms ({n / MIB / t_c:8.1f} MiB/s) "
              f"decomp {t_d * 1e3:8.1f} ms ({n / MIB / t_d:8.1f} MiB/s) "
              f"razao {n / tam:5.2f} ok={ok}")

    for ds in datasets:
        for mb in sizes:
            n = int(mb * MIB)
            bruto = data.DATASETS[ds](n).numpy().tobytes()

            # 1) rANS nativo CUDA (tempo de parede: inclui H2D/D2H e modelo)
            blob = native.rans_compress(bruto)
            ok = native.rans_decompress(blob) == bruto
            t_c = medir(lambda: native.rans_compress(bruto), args.reps, cuda=False)
            t_d = medir(lambda: native.rans_decompress(blob), args.reps, cuda=False)
            registrar(ds, mb, "cuda_nat", n, t_c, t_d, len(blob), ok)

            # 2) rANS em primitivas torch (CPU e GPU)
            x = torch.frombuffer(bytearray(bruto), dtype=torch.uint8)
            devs = [("torch_cpu", "cpu")] + ([("torch_gpu", "cuda")] if tem_cuda else [])
            for impl, dev in devs:
                xd = x.to(dev)
                p = kernels.rans_encode(xd)
                ok_t = torch.equal(kernels.rans_decode(*p), xd.to(torch.int64))
                t_c = medir(lambda: kernels.rans_encode(xd), 1 if mb >= 8 else args.reps, dev == "cuda")
                t_d = medir(lambda: kernels.rans_decode(*p), 1 if mb >= 8 else args.reps, dev == "cuda")
                registrar(ds, mb, impl, n, t_c, t_d, p[0].numel(), bool(ok_t))

    out = RAIZ / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(f"resultados em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
