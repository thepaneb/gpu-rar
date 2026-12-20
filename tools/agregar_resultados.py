"""Agrega speedups CPU x GPU de um resultados.csv do benchmark.

Uso:  python tools/agregar_resultados.py results/resultados.csv
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict

NOMES_BASE = ("zlib", "brotli", "zstd", "lz4", "transferencia")


def main(caminho: str) -> int:
    with open(caminho, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    tempos: dict[tuple, float] = {}
    for r in rows:
        if r["algoritmo"] in NOMES_BASE:
            continue
        chave = (r["dataset"], r["tamanho_mib"], r["algoritmo"], r["operacao"], r["dispositivo"])
        tempos[chave] = float(r["tempo_s"])

    speedups: dict[tuple, list[float]] = defaultdict(list)
    for (ds, mb, alg, op, dev), t in tempos.items():
        if dev != "cpu":
            continue
        t_gpu = tempos.get((ds, mb, alg, op, "cuda"))
        if t_gpu:
            speedups[(alg, op)].append(t / t_gpu)

    print(f"{'etapa':<28}{'n':>3}{'mediana':>10}{'min':>8}{'max':>8}")
    for (alg, op), v in sorted(speedups.items()):
        print(f"{alg + ' ' + op:<28}{len(v):>3}{statistics.median(v):>9.1f}x{min(v):>7.1f}x{max(v):>7.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "results/resultados.csv"))
