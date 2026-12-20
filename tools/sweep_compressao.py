"""Varredura de parâmetros do LZ77 nativo: razão x tempo (encoder completo GPU).

Uso: python tools/sweep_compressao.py [--mib 1] [--datasets texto,json,logs,dna]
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
from gpurar import data, deflate, lz77, pack  # noqa: E402

MIB = 1 << 20


def medir(fn, reps=3):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def _ints(texto: str) -> list[int]:
    return [int(x) for x in texto.split(",") if x.strip() != ""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=float, default=1.0)
    ap.add_argument("--datasets", default="texto,json,logs,dna")
    ap.add_argument("--cadeias", default="4")
    ap.add_argument("--chunks", default="18", help="potências de 2 em KiB")
    ap.add_argument("--lazy", default="1")
    ap.add_argument("--max-lazy", dest="max_lazys", default="0")
    ap.add_argument("--too-far", dest="too_fars", default="0")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not (lz77.disponivel() and pack.disponivel()):
        print("motor nativo indisponível")
        return 1
    chunks = [1 << int(c) for c in args.chunks.split(",")]
    cadeias = _ints(args.cadeias)
    lazy_vals = [bool(int(x)) for x in args.lazy.split(",")]
    max_lazys = _ints(args.max_lazys)
    too_fars = _ints(args.too_fars)
    for ds in args.datasets.split(","):
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        base = len(s)
        rz = zlib.compress(s, 6)
        tz = medir(lambda: zlib.compress(s, 6), args.reps)
        print(f"\n== {ds} ({base / MIB:g} MiB) | zlib6: r={base / len(rz):.3f} {tz * 1e3:.1f} ms ==")
        print(f"{'C':>4s} {'lazy':>4s} {'mLazy':>5s} {'far':>5s} {'chunkK':>6s} | "
              f"{'r':>6s} | {'ms':>7s} | ok")
        for c in cadeias:
            for lz in lazy_vals:
                for ml in max_lazys:
                    for tf in too_fars:
                        for ch in chunks:
                            def rodar(c=c, lz=lz, ml=ml, tf=tf, ch=ch):
                                return deflate.comprimir_deflate(
                                    s, device="cuda", motor="cuda", cadeia=c,
                                    preguicoso=lz, max_lazy=ml, too_far=tf,
                                    chunk_size=ch)
                            rc = rodar()
                            t = medir(rodar, args.reps)
                            ok = zlib.decompress(rc, -15) == s
                            print(f"{c:4d} {int(lz):4d} {ml:5d} {tf:5d} {ch >> 10:6d} | "
                                  f"{base / len(rc):6.3f} | {t * 1e3:7.1f} | {ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
