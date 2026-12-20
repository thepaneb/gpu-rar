"""Varredura (K, B) do rANS nativo v3: tempo de kernel (timers), wall e razão."""

from __future__ import annotations

import ctypes
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, native  # noqa: E402

MIB = 1 << 20


def medir(fn, reps=7):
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
    c6 = ctypes.c_double * 6
    comp, dec = c6(), c6()
    dados = data.texto(8 * MIB).numpy().tobytes()
    n = len(dados)
    print("K  B     lanes  threads  comp_ms(enc_kernel)  decomp_ms(dec_kernel)  razao")
    for K in (1, 2, 4, 8):
        for B in (256, 512, 1024, 2048, 4096):
            T = (n + B - 1) // B
            t0 = time.perf_counter()
            blob = native.rans_compress(dados, block_bytes=B, ilp=K)  # aquece
            tc = medir(lambda: native.rans_compress(dados, block_bytes=B, ilp=K))
            td = medir(lambda: native.rans_decompress(blob))
            native._lib.gpurar_rans_timings(comp, dec)
            print(f"{K:<2} {B:<5} {T:<6} {T:<8} {tc * 1e3:6.2f} ({comp[1]:5.2f})         "
                  f"{td * 1e3:6.2f} ({dec[1]:5.2f})          {n / len(blob):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
