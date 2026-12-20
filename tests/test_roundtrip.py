"""Testes de round-trip (idempotência) das etapas de compressão.

Roda em CPU e, se disponível, também em CUDA.  Sem pytest: basta
``python tests/test_roundtrip.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, kernels  # noqa: E402


def _dispositivos() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    return devs


def _casos() -> dict[str, torch.Tensor]:
    casos = {
        "vazio": torch.empty(0, dtype=torch.uint8),
        "unico": torch.tensor([7], dtype=torch.uint8),
        "periodico": torch.tensor(list(b"abab" * 100), dtype=torch.uint8),
        "repetitivo": torch.tensor(list(b"banana" * 37), dtype=torch.uint8),
        "texto": data.texto(1 << 16),
    }
    for name in ("dna", "aleatorio"):
        casos[name] = data.DATASETS[name](1 << 16)
    return casos


def main() -> int:
    falhas = 0
    for dev in _dispositivos():
        print(f"[{dev.type}]")
        for nome, x_cpu in _casos().items():
            x = x_cpu.to(dev)
            n = x.numel()

            vals, lens = kernels.rle_encode(x)
            ok = bool(torch.equal(kernels.rle_decode(vals, lens), x))

            v4 = x.to(torch.int64) & 0xF
            ok &= bool(torch.equal(kernels.bitpack_decode(kernels.bitpack_encode(v4, 4), 4, n), v4))

            vi = x.to(torch.int64)
            ok &= bool(torch.equal(
                kernels.delta_decode(kernels.zigzag_decode(kernels.zigzag_encode(kernels.delta_encode(vi)))),
                vi,
            ))

            if n % 4 == 0:
                ok &= bool(torch.equal(kernels.shuffle_decode(kernels.shuffle_encode(x, 4), 4), x))

            mtf = kernels.mtf_encode(x, block=1024)
            ok &= bool(torch.equal(kernels.mtf_decode(mtf, block=1024), x.to(torch.int64)))

            huf = kernels.huffman_encode(x)
            ok &= bool(torch.equal(kernels.huffman_decode(*huf), x.to(torch.int64)))

            ok &= bool(torch.equal(kernels.rans_decode(*kernels.rans_encode(x)), x.to(torch.int64)))

            lz = kernels.lz77_encode(x, min_len=4, max_len=32, janela=4096)
            ok &= bool(torch.equal(kernels.lz77_decode(*lz, n), x.to(torch.int64)))

            if n > 0:
                recon = kernels.bwt_decode(*kernels.bwt_encode(x))
                ok &= bool(torch.equal(recon.to(torch.int64), x.to(torch.int64)))

            status = "OK " if ok else "FALHOU"
            if not ok:
                falhas += 1
            print(f"  {status} {nome} ({n} bytes)")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
