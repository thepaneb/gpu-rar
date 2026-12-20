"""Imprime a tabela consolidada do benchmark nvCOMP (throughput MiB/s)."""
import csv
from pathlib import Path

rows = []
for nome in ("nvcomp.csv", "nvcomp_lz4.csv", "nvcomp_ans.csv"):
    p = Path("results") / nome
    if p.exists():
        with p.open(encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))

print("algoritmo,dataset,mib,compress_mib_s,decompress_mib_s,razao,ok")
for r in sorted(rows, key=lambda r: (r["algoritmo"], r["arquivo"])):
    mib = float(r["mib"])
    comp = mib / (float(r["compress_ms"]) / 1e3) if float(r["compress_ms"]) > 0 else 0
    dec = mib / (float(r["decompress_ms"]) / 1e3) if float(r["decompress_ms"]) > 0 else 0
    ds = r["arquivo"].split("_")[0]
    print(f"{r['algoritmo']},{ds},{mib:g},{comp:.0f},{dec:.0f},{float(r['razao']):.2f},{r['ok']}")
