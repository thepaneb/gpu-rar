"""Teste da inversa paralela do MTF contra a serial (CPU e CUDA)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, kernels  # noqa: E402


def main() -> int:
    falhas = 0
    devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    casos = {
        "vazio": torch.empty(0, dtype=torch.uint8),
        "1byte": torch.tensor([5], dtype=torch.uint8),
        "periodico": torch.tensor(list(b"abab" * 100), dtype=torch.uint8),
        "repetitivo": torch.tensor(list(b"banana" * 37), dtype=torch.uint8),
        "parcial": data.texto(1500),
        "texto": data.texto(1 << 16),
        "dna": data.dna(1 << 16),
        "aleatorio": data.aleatorio(1 << 16),
    }
    for dev in devs:
        print(f"[{dev.type}]")
        for nome, x_cpu in casos.items():
            x = x_cpu.to(dev)
            for block, chunk in ((1024, 64), (8192, 64), (256, 256)):
                if block < chunk:
                    continue
                m = kernels.mtf_encode(x, block=block)
                a = kernels.mtf_decode(m, block=block, chunk=chunk)
                b = kernels.mtf_decode_serial(m, block=block)
                ok = torch.equal(a, b) and torch.equal(a, x.to(torch.int64))
                if not ok:
                    falhas += 1
                    print(f"  FALHOU {nome} block={block} chunk={chunk}")
            print(f"  OK  {nome} ({x.numel()} bytes)")
    if falhas == 0 and torch.cuda.is_available():
        dev = torch.device("cuda")
        x = data.texto(1 << 20).to(dev)
        m = kernels.mtf_encode(x, block=8192)
        kernels.mtf_decode(m, block=8192, chunk=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        kernels.mtf_decode(m, block=8192, chunk=64)
        torch.cuda.synchronize()
        t_par = time.perf_counter() - t0
        t0 = time.perf_counter()
        kernels.mtf_decode_serial(m, block=8192)
        torch.cuda.synchronize()
        t_ser = time.perf_counter() - t0
        print(f"[cuda 1MiB texto] paralela {t_par * 1e3:.1f} ms | serial {t_ser * 1e3:.1f} ms")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
