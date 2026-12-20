"""Varredura fina de chunk para a inversa paralela do MTF (GPU, 1 MiB)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, kernels  # noqa: E402


def main() -> int:
    dev = torch.device("cuda")
    for ds in ("texto", "json", "dna"):
        x = data.DATASETS[ds](1 << 20).to(dev)
        m = kernels.mtf_encode(x, block=8192)
        linha = []
        for chunk in (8, 16, 24, 32, 48, 64, 128):
            if 8192 % chunk:
                continue
            kernels.mtf_decode(m, block=8192, chunk=chunk)
            torch.cuda.synchronize()
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                kernels.mtf_decode(m, block=8192, chunk=chunk)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            linha.append(f"c={chunk}: {sorted(ts)[1] * 1e3:.1f} ms")
        print(f"[{ds}] " + " | ".join(linha))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
