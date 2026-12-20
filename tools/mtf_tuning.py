"""Mede a inversa paralela do MTF (varia chunk) vs serial em CPU e GPU."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, kernels  # noqa: E402


def medir(fn, reps=3):
    fn()
    if torch.cuda.is_available() and torch.cuda.current_device() is not None:
        pass
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> int:
    torch.set_num_threads(1)
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for ds in ("texto", "json", "dna"):
        x_cpu = data.DATASETS[ds](1 << 20)
        for dev in devs:
            x = x_cpu.to(dev)
            m = kernels.mtf_encode(x, block=8192)
            t_ser = medir(lambda: kernels.mtf_decode_serial(m, block=8192))
            res = [f"serial {t_ser * 1e3:.0f} ms"]
            for chunk in (32, 64, 128, 256, 512):
                t = medir(lambda c=chunk: kernels.mtf_decode(m, block=8192, chunk=c))
                res.append(f"c={chunk}: {t * 1e3:.0f} ms ({t_ser / t:.1f}x)")
            print(f"[{ds} {dev} 1MiB A={int(m.max()) + 1}] " + " | ".join(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
