"""Compara o LZ77 nativo CUDA com o LZ77 vetorizado em torch (e o encoder completo).

Uso: python tools/bench_lz77_native.py [--mib 1]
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
from gpurar import data, deflate, kernels, lz77, lz77_cpu  # noqa: E402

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
    ap.add_argument("--datasets", default="texto,json,logs,dna,aleatorio")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not lz77.disponivel():
        print("lz77 nativo indisponível:", lz77.motivo_indisponivel())
        return 1
    print(f"== LZ77: torch x nativo CUDA (chunk 256 KiB; C=4, lazy) — {args.mib:g} MiB ==")
    for ds in args.datasets.split(","):
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        ch = s[: 1 << 18]
        x = torch.frombuffer(bytearray(ch), dtype=torch.uint8).cuda()
        a = kernels.lz77_greedy(x, 3, 258, 32768, 4, True)
        b = lz77.lz77_greedy_cuda(ch, 3, 258, 32768, 4, True)
        ident = all(torch.equal(u.cpu(), torch.from_numpy(v).to(torch.int64))
                    for u, v in zip(a, b))
        tt = medir(lambda: kernels.lz77_greedy(x, 3, 258, 32768, 4, True), 3, True)
        tn = medir(lambda: lz77.lz77_greedy_cuda(ch, 3, 258, 32768, 4, True), 5, False)
        # encoder: comparação com os mesmos parâmetros (C=8, lazy) nos dois motores
        p = dict(cadeia=8, preguicoso=True, max_lazy=4, too_far=4096,
                 chunk_size=1 << 18)
        rt = medir(lambda: deflate.comprimir_deflate(s, device="cuda", motor="torch", **p),
                   2, True)
        rn = medir(lambda: deflate.comprimir_deflate(s, device="cuda", motor="cuda", **p),
                   3, True)
        rc = deflate.comprimir_deflate(s, device="cuda", motor="cuda", **p)
        bt = deflate.comprimir_deflate(s, device="cuda", motor="torch", **p)
        ok = zlib.decompress(rc, -15) == s and rc == bt
        # default atual (C=128, chunk 1 MiB, lazy off) no CUDA e no CPU nativo
        rc_def = deflate.comprimir_deflate(s, device="cuda", motor="cuda")
        rd = medir(lambda: deflate.comprimir_deflate(s, device="cuda", motor="cuda"),
                   5, True)
        rcd = medir(lambda: deflate.comprimir_deflate(s, device="cpu", motor="cpu"),
                    1, False) if lz77_cpu.disponivel() else float("nan")
        rp_def = deflate.comprimir_deflate(s, device="cpu", motor="cpu") if lz77_cpu.disponivel() else b""
        okd = zlib.decompress(rc_def, -15) == s and (not rp_def or rc_def == rp_def)
        print(f"{ds:10s} greedy/chunk: torch {tt * 1e3:5.1f} ms | nativo {tn * 1e3:5.1f} ms "
              f"({tt / tn:4.1f}x) identico={ident} | encoder C=8 {args.mib:g}MiB: "
              f"torch {rt * 1e3:6.0f} ms | nativo {rn * 1e3:5.0f} ms ({rt / rn:4.1f}x) "
              f"r={len(s) / len(rc):.3f} ok={ok}")
        print(f"{'':10s} default (C=128, chunk 1M, lazy off): GPU {rd * 1e3:5.1f} ms | "
              f"CPU nativo {rcd * 1e3:6.0f} ms ({rcd / rd:4.1f}x GPU) | "
              f"r={len(s) / len(rc_def):.3f} ok={okd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
