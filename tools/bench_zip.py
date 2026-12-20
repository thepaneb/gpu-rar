"""Benchmark do módulo ZIP/Deflate: encoder vetorizado, ZIP e inflate CUDA.

Uso: python tools/bench_zip.py [--mib 1] [--entries 128] [--entry-kib 64]
Escreve results/zip_deflate.csv e imprime um resumo.
"""

from __future__ import annotations

import argparse
import io
import statistics
import sys
import time
import zipfile
import zlib
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import data, deflate, inflate, zipmod  # noqa: E402

MIB = 1 << 20


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def medir(fn, reps: int = 3, aquecimento: int = 5) -> float:
    # aquecimento: sobe o clock da GPU (depois de compressao CPU longa a GPU
    # fica em idle e a primeira chamada pode sair 5-10x mais lenta)
    for _ in range(max(1, aquecimento)):
        fn()
    _sync_cuda()
    ts = []
    for _ in range(reps):
        _sync_cuda()
        t0 = time.perf_counter()
        fn()
        _sync_cuda()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="texto,json,logs,dna,aleatorio")
    ap.add_argument("--mib", type=float, default=1.0, help="tamanho por dataset (nosso encoder e lento)")
    ap.add_argument("--entries", type=int, default=2048)
    ap.add_argument("--entry-kib", type=int, default=4)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(1)
    tem_cuda = torch.cuda.is_available()

    print("== compressao Deflate (stream unica) ==")
    print(f"{'dataset':10s} {'MiB':>4s} | {'nosso GPU':>22s} | {'nosso CPU':>22s} | {'zlib6 CPU':>22s}")
    for ds in args.datasets.split(","):
        ds = ds.strip()
        if not ds:
            continue
        s = data.DATASETS[ds](int(args.mib * MIB)).numpy().tobytes()
        n = len(s)
        tc = medir(lambda: deflate.comprimir_deflate(s, device="cpu"),
                   max(1, min(args.reps - 1, 3)), aquecimento=1)
        r_cpu = deflate.comprimir_deflate(s, device="cpu")
        assert zlib.decompress(r_cpu, -15) == s
        linha = f"{ds:10s} {args.mib:4g} |"
        if tem_cuda:
            tg = medir(lambda: deflate.comprimir_deflate(s, device="cuda"), max(1, args.reps - 1))
            r_gpu = deflate.comprimir_deflate(s, device="cuda")
            assert r_gpu == r_cpu
            linha += f" {tg * 1e3:7.0f} ms ({n / MIB / tg:5.2f}M) r={n / len(r_gpu):.2f} |"
        else:
            tg = None
            linha += f" {'—':>21s} |"
        tz = medir(lambda: zlib.compress(s, 6), max(1, args.reps - 1))
        rz = zlib.compress(s, 6)
        linha += f" {tc * 1e3:7.0f} ms ({n / MIB / tc:5.2f}M) r={n / len(r_cpu):.2f} |"
        linha += f" {tz * 1e3:7.1f} ms ({n / MIB / tz:6.1f}M) r={n / len(rz):.2f}"
        print(linha)

    print("\n== descompressao em paralelo por entrada (ZIP do zipfile, zlib nivel 6) ==")
    E, KB = args.entries, args.entry_kib
    fontes = {
        "texto": data.texto(E * KB * 1024).numpy().tobytes(),
        "json": data.json_records(E * KB * 1024).numpy().tobytes(),
        "dna": data.dna(E * KB * 1024).numpy().tobytes(),
        "aleatorio": data.aleatorio(E * KB * 1024).numpy().tobytes(),
    }
    for base, blob_data in fontes.items():
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for i in range(E):
                zf.writestr(f"{base}/e{i:04d}.bin", blob_data[i * KB * 1024:(i + 1) * KB * 1024])
        zb = buf.getvalue()
        t_cpu = medir(lambda: zipmod.ler_zip(zb), args.reps)
        esperado = zipmod.ler_zip(zb)
        total = E * KB / 1024
        # extrai as streams defeitu... cruas uma vez; mede só o zlib.decompress (sem zipfile)
        offs = zipmod._entradas_zip(zb)
        raw_comps = [zb[o : o + cs] for (_n, _m, o, cs, _u) in offs]
        t_zdir = medir(lambda: [zlib.decompress(c, -15) for c in raw_comps], args.reps)
        if inflate.disponivel():
            ents2 = zipmod._entradas_zip(zb)
            comps2 = [zb[o : o + cs] for (_n, _m, o, cs, _u) in ents2]
            caps2 = [u for (_n, _m, _o, _cs, u) in ents2]
            t_parse = medir(lambda: zipmod._entradas_zip(zb), args.reps)
            t_inf = medir(lambda: inflate.inflate_batch(comps2, caps2), args.reps)
            t_gpu = medir(lambda: zipmod.ler_zip_gpu(zb), args.reps)
            ok = zipmod.ler_zip_gpu(zb) == esperado
            print(f"{base:10s} {total:5.1f} MiB/{E} entradas: zipfile {t_cpu * 1e3:5.1f} ms | "
                  f"zlib direto {t_zdir * 1e3:5.1f} ms | parse py {t_parse * 1e3:4.1f} ms | "
                  f"inflate CUDA {t_inf * 1e3:5.1f} ms ({total / t_inf:5.0f} MiB/s) | "
                  f"ler_zip_gpu {t_gpu * 1e3:5.1f} ms | CUDA vs zlib-dir {t_zdir / t_inf:4.2f}x ok={ok}")
        else:
            print(f"{base:10s} zipfile CPU {t_cpu * 1e3:.1f} ms | zlib direto {t_zdir * 1e3:.1f} ms (inflate CUDA indisponivel)")

    # stream unica grande: 1 thread no GPU = serial (mostra o limite)
    if inflate.disponivel():
        print("\n== descompressao de stream unica (8 MiB em 1 entrada) ==")
        s = data.texto(8 * MIB).numpy().tobytes()
        zb = zipmod.escrever_zip({"unico.bin": s}, device="cpu")
        tc = medir(lambda: zipmod.ler_zip(zb), args.reps)
        tg = medir(lambda: zipmod.ler_zip_gpu(zb), args.reps)
        ok = zipmod.ler_zip_gpu(zb) == {"unico.bin": s}
        print(f"texto 8 MiB, 1 entrada: zlib CPU {tc * 1e3:6.1f} ms | inflate GPU (1 thread) "
              f"{tg * 1e3:6.1f} ms | ok={ok}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
