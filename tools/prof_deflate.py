"""Perfil por etapa do encoder Deflate (GPU, motor nativo, 1 MiB texto)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, deflate, lz77, pack  # noqa: E402


def med(fn, reps=7):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2] * 1e3


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="texto")
    ap.add_argument("--mib", type=float, default=1.0)
    args = ap.parse_args()
    torch.set_num_threads(1)
    s = data.DATASETS[args.dataset](int(args.mib * (1 << 20))).numpy().tobytes()
    chunk = s[: 1 << 20]
    x = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).cuda()
    print(f"chunk {x.numel()} bytes ({args.dataset}), C=128, lazy off, motor=nativo")
    t_lz = med(lambda: lz77.lz77_greedy_cuda(chunk, 3, 258, 32768, 128, False), 5)
    print(f"  lz77 nativo (host+GPU):                 {t_lz:7.2f} ms")
    st, le, di = lz77.lz77_greedy_cuda(chunk, 3, 258, 32768, 128, False)
    t_tk = med(lambda: pack.tokens_begin(chunk, st, le, di), 5)
    print(f"  tokens_begin (tokens+histogramas):      {t_tk:7.2f} ms")
    counts_ll, counts_d, ex_len, ex_dist, T = pack.tokens_begin(chunk, st, le, di)
    print(f"    T={T} matches={len(st)} ex_len={ex_len} ex_dist={ex_dist}")

    def cab():
        return deflate._montar_dinamico(counts_ll, counts_d, False)

    t_hd = med(cab, 7)
    print(f"  _montar_dinamico (Huffman+cabecalho):   {t_hd:7.2f} ms")
    hdr, _, lens_d, ll_len_d, ll_rev_d, d_rev_d = cab()
    bits_d = sum(b for _, b in hdr) + deflate._bits_dos_tokens(
        counts_ll, counts_d, ex_len, ex_dist, ll_len_d, lens_d)
    hv = np.array([v for v, _ in hdr], dtype=np.int32)
    hb = np.array([b for _, b in hdr], dtype=np.int32)
    cap = (bits_d + 31) // 32 + 8
    t_pk = med(lambda: pack.pack_block(hv, hb, ll_len_d, ll_rev_d, lens_d, d_rev_d, cap), 5)
    print(f"  pack_block (bits+scan+scatter):         {t_pk:7.2f} ms  ({bits_d} bits)")
    t_bl = med(lambda: deflate._bloco(x, False, 3, 258, 32768, 0, 128, False, "cuda"), 5)
    print(f"  _bloco nativo completo:                 {t_bl:7.2f} ms")
    t_all = med(lambda: deflate.comprimir_deflate(s, device="cuda", motor="cuda"), 5)
    print(f"  COMPLETO 1 MiB (default, 1 chunk):      {t_all:7.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
