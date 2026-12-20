"""Mostra o breakdown por fase (timers internos da DLL) do rANS nativo."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, native  # noqa: E402

MIB = 1 << 20


def main() -> int:
    if not native.disponivel():
        print(native.motivo_indisponivel())
        return 1
    lib = native._lib
    c6 = ctypes.c_double * 6
    comp, dec = c6(), c6()
    for ds in ("texto", "logs", "aleatorio"):
        dados = data.DATASETS[ds](8 * MIB).numpy().tobytes()
        for _ in range(3):
            blob = native.rans_compress(dados)
            native.rans_decompress(blob)
        lib.gpurar_rans_timings(comp, dec)
        n = len(dados)
        print(f"[{ds} 8 MiB]")
        print(f"  compress: h2d+hist+modelo {comp[0]:5.2f} ms | encode {comp[1]:5.2f} ms | "
              f"compact {comp[2]:5.2f} ms | d2h+host {comp[3]:5.2f} ms | TOTAL interno {comp[4]:5.2f} ms")
        print(f"  decompress: h2d+tabelas {dec[0]:5.2f} ms | decode {dec[1]:5.2f} ms "
              f"({n / MIB / (dec[1] / 1e3):6.0f} MiB/s) | d2h {dec[2]:5.2f} ms | "
              f"TOTAL {dec[3]:5.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
