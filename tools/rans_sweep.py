"""Varredura do B (bytes por lane) do rANS nativo e breakdown aproximado."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, native  # noqa: E402

MIB = 1 << 20


def medir(fn, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    if not native.disponivel():
        print(native.motivo_indisponivel())
        return 1
    for ds in ("texto", "dna"):
        dados = data.DATASETS[ds](8 * MIB).numpy().tobytes()
        n = len(dados)
        print(f"[{ds} 8 MiB]")
        for B in (32, 64, 128, 256, 512, 1024, 2048):
            t0 = time.perf_counter()
            blob = native.rans_compress(dados, block_bytes=B)
            tc = medir(lambda: native.rans_compress(dados, block_bytes=B))
            td = medir(lambda: native.rans_decompress(blob))
            print(f"  B={B:5d} lanes={((n + B - 1) // B):6d}  comp {tc * 1e3:7.1f} ms ({n / MIB / tc:7.1f} MiB/s)"
                  f"  decomp {td * 1e3:7.1f} ms ({n / MIB / td:7.1f} MiB/s)  razao {n / len(blob):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
