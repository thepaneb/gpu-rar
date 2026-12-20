"""Benchmark ponta a ponta do formato .gpurar (compressao x descompressao).

Compara a razao do pipeline antigo (alg 1: bwt->rle->huf) com o novo
(alg 2: bwt->mtf->rle->huf, bzip2-like) e mede tempo/throughput de
compressao e descompressao na CPU e na GPU.

Uso: python tools/bench_arquivo.py [--sizes 1,8] [--reps 1] [--out results/arquivo.csv]
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import arquivo, data  # noqa: E402

MIB = 1 << 20


def medir(fn, reps: int, dev: str = "cpu") -> float:
    ts = []
    for _ in range(reps):
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if dev == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="texto,json,logs,dna,f32,aleatorio")
    ap.add_argument("--sizes", default="1,8")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--chunk-mib", type=float, default=1.0)
    ap.add_argument("--devices", default="cpu,cuda")
    ap.add_argument("--streams", default="1", help="lista de K (CUDA streams) a testar na GPU, ex: 1,2,4")
    ap.add_argument("--out", default="results/arquivo.csv")
    args = ap.parse_args()
    torch.set_num_threads(1)

    sizes = [float(s) for s in args.sizes.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    devs = [d.strip() for d in args.devices.split(",") if d.strip()]
    if "cuda" in devs and not torch.cuda.is_available():
        devs = [d for d in devs if d != "cuda"]
    streams_list = [int(s) for s in args.streams.split(",") if s.strip()]
    chunk = int(args.chunk_mib * MIB)

    linhas: list[dict] = []
    for nome in datasets:
        for mb in sizes:
            n = int(mb * MIB)
            dados = data.DATASETS[nome](n).numpy().tobytes()
            tam_alg1 = len(arquivo.comprimir(dados, device="cpu", chunk_size=chunk,
                                              algoritmo=arquivo.ALG_BWT_RLE_HUF))
            for dev in devs:
                ks = streams_list if dev == "cuda" else [1]
                for k in ks:
                    t_c = medir(lambda: arquivo.comprimir(dados, device=dev, chunk_size=chunk,
                                                          streams=k), args.reps, dev)
                    blob = arquivo.comprimir(dados, device=dev, chunk_size=chunk, streams=k)
                    t_d = medir(lambda: arquivo.descomprimir(blob, device=dev, streams=k),
                                args.reps, dev)
                    volta = arquivo.descomprimir(blob, device=dev, streams=k)
                    ok = volta == dados
                    linhas.append({
                        "dataset": nome, "mib": mb, "dispositivo": dev, "streams": k,
                        "compress_ms": t_c * 1e3, "decompress_ms": t_d * 1e3,
                        "compress_mib_s": (n / MIB) / t_c, "decompress_mib_s": (n / MIB) / t_d,
                        "razao_mtf": n / len(blob), "razao_sem_mtf": n / tam_alg1, "ok": int(ok),
                    })
                    print(f"{nome:9s} {mb:4g}MiB {dev:4s} k={k} comp {t_c * 1e3:8.0f} ms "
                          f"({n / MIB / t_c:7.1f} MiB/s) decomp {t_d * 1e3:8.0f} ms "
                          f"({n / MIB / t_d:7.1f} MiB/s) razao {n / len(blob):5.2f} "
                          f"(sem mtf {n / tam_alg1:5.2f}) ok={ok}")
                    if dev == "cuda":
                        torch.cuda.empty_cache()

    out = RAIZ / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print(f"resultados em {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
