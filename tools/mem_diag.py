"""Diagnostico de memoria: pico de alocacao por etapa na GPU (1 e 8 MiB)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, kernels  # noqa: E402


def main() -> int:
    dev = torch.device("cuda")
    for ds in ("texto", "aleatorio"):
        for mb in (1, 8):
            x = data.DATASETS[ds](mb << 20).to(dev)
            print(f"== {ds} {mb}MiB ==")
            etapas = [
                ("bitpack", lambda: kernels.bitpack_encode(x.to(torch.int64) & 0xF, 4)),
                ("delta_zigzag", lambda: kernels.zigzag_encode(kernels.delta_encode(x.to(torch.int64)))),
                ("shuffle", lambda: kernels.shuffle_encode(x, 4)),
                ("rle", lambda: kernels.rle_encode(x)),
                ("huffman", lambda: kernels.huffman_encode(x)),
                ("rans", lambda: kernels.rans_encode(x) if mb <= 8 else None),
            ]
            if mb <= 2:
                etapas.append(("mtf_enc", lambda: kernels.mtf_encode(x)))
                etapas.append(("mtf_dec", lambda: (lambda m: kernels.mtf_decode(m))(kernels.mtf_encode(x))))
            for nome, fn in etapas:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                fn()
                torch.cuda.synchronize()
                print(f"  {nome:<14} reservado {torch.cuda.memory_reserved() / 2**20:7.0f} MB  "
                      f"pico alocado {torch.cuda.max_memory_allocated() / 2**20:7.0f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
