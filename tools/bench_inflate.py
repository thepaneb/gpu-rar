"""Benchmark dedicado do inflate CUDA nativo (v2): DSP/batch, formas de ZIP e stream única.

Separa:
- "DLL": chamada direta a gpurar_inflate_batch (kernel + H2D/D2H), sem overhead Python
- "wrapper": inflate.inflate_batch (inclui montagem de arrays ctypes, join/split de bytes)
- "ler_zip_gpu": parse do ZIP + DLL + montagem do dicionário de saída

Uso: python tools/bench_inflate.py [--mib 8] [--entries 2048] [--entry-kib 4]
"""

from __future__ import annotations

import argparse
import ctypes
import statistics
import sys
import time
import zipfile
import io
import zlib
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import data, inflate, zipmod  # noqa: E402

MIB = 1 << 20


def medir(fn, reps=9, aquecimento=5):
    for _ in range(aquecimento):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts)


def preparar_dll(comps: list[bytes], caps: list[int]):
    lib = inflate._carregar()
    if lib is None:
        raise RuntimeError(inflate.motivo_indisponivel())
    n = len(comps)
    comp_off = (ctypes.c_uint32 * n)()
    comp_len = (ctypes.c_uint32 * n)()
    out_off = (ctypes.c_uint32 * n)()
    out_cap = (ctypes.c_uint32 * n)()
    written = (ctypes.c_int32 * n)()
    ac = ao = 0
    for i, (c, cap) in enumerate(zip(comps, caps)):
        comp_off[i] = ac
        comp_len[i] = len(c)
        ac += len(c)
        out_off[i] = ao
        out_cap[i] = cap
        ao += cap
    comp_all = b"".join(comps)
    out_all = ctypes.create_string_buffer(max(ao, 1))

    def rodar():
        rc = lib.gpurar_inflate_batch(comp_all, comp_off, comp_len, out_all,
                                      out_off, out_cap, written, n)
        if rc != 0:
            raise RuntimeError(f"gpurar_inflate_batch falhou ({rc})")

    return rodar, (out_all, written)


def zip_entradas(blob: bytes):
    ents = zipmod._entradas_zip(blob)
    comps, caps = [], []
    for (_nome, meth, off, csize, usize) in ents:
        if meth == 8:
            comps.append(blob[off : off + csize])
            caps.append(usize)
    return comps, caps


def fazer_zip(blobs: list[bytes], level: int = 6) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=level) as zf:
        for i, b in enumerate(blobs):
            zf.writestr(f"e{i:05d}.bin", b)
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=float, default=8.0)
    ap.add_argument("--entries", type=int, default=2048)
    ap.add_argument("--entry-kib", type=int, default=4)
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if not inflate.disponivel():
        print("inflate CUDA indisponível:", inflate.motivo_indisponivel())
        return 1
    total_mib = args.mib

    print(f"== Inflate CUDA v2: ZIPs do zipfile (nível 6), {args.entries} entradas x "
          f"{args.entry_kib} KiB ({total_mib:g} MiB) ==")
    print(f"{'dataset':10s} | {'zipfile':>8s} {'zlib dir':>8s} {'parse':>7s} | "
          f"{'DLL med':>8s} {'DLL min':>8s} {'MiB/s':>6s} | {'wrapper':>8s} | "
          f"{'ler_gpu':>8s} | ok")
    for ds in ("texto", "json", "dna", "aleatorio"):
        blob_src = data.DATASETS[ds](int(total_mib * MIB)).numpy().tobytes()
        blobs = [blob_src[i * args.entry_kib * 1024:(i + 1) * args.entry_kib * 1024]
                 for i in range(args.entries)]
        zb = fazer_zip(blobs)
        comps, caps = zip_entradas(zb)
        rodar_dll, (out_all, written) = preparar_dll(comps, caps)
        rodar_dll()
        esperado = zipmod.ler_zip(zb)
        ok = zipmod.ler_zip_gpu(zb) == esperado and all(
            int(written[i]) == caps[i] for i in range(len(caps)))
        t_zip, _ = medir(lambda: zipmod.ler_zip(zb), 3, 2)
        t_zlib, _ = medir(lambda: [zlib.decompress(c, -15) for c in comps], 5, 2)
        t_parse, _ = medir(lambda: zipmod._entradas_zip(zb), 5, 2)
        t_dll, t_dll_min = medir(rodar_dll, args.reps, 10)
        t_wrap, _ = medir(lambda: inflate.inflate_batch(comps, caps), 9, 5)
        t_gpu, _ = medir(lambda: zipmod.ler_zip_gpu(zb), 9, 5)
        print(f"{ds:10s} | {t_zip * 1e3:7.1f}ms {t_zlib * 1e3:7.1f}ms {t_parse * 1e3:6.1f}ms | "
              f"{t_dll * 1e3:7.1f}ms {t_dll_min * 1e3:7.1f}ms {total_mib / t_dll:6.0f} | "
              f"{t_wrap * 1e3:7.1f}ms | {t_gpu * 1e3:7.1f}ms | {ok}")

    print(f"\n== Formas de agrupamento (texto, {total_mib:g} MiB) ==")
    print(f"{'formato':>14s} | {'DLL med':>8s} {'DLL min':>8s} {'MiB/s':>6s} | "
          f"{'wrapper':>8s} | {'zlib py':>8s} | ok")
    src = data.texto(int(total_mib * MIB)).numpy().tobytes()
    for E, kb in ((128, 64), (args.entries, args.entry_kib), (8192, 1)):
        blobs = [src[i * kb * 1024:(i + 1) * kb * 1024] for i in range(E)]
        zb = fazer_zip(blobs)
        comps, caps = zip_entradas(zb)
        rodar_dll, (out_all, written) = preparar_dll(comps, caps)
        ok = zipmod.ler_zip_gpu(zb) == zipmod.ler_zip(zb)
        t_dll, t_dll_min = medir(rodar_dll, args.reps, 10)
        t_wrap, _ = medir(lambda: inflate.inflate_batch(comps, caps), 9, 5)
        t_zlib, _ = medir(lambda: [zlib.decompress(c, -15) for c in comps], 5, 2)
        print(f"{E:5d} x {kb:2d} KiB | {t_dll * 1e3:7.1f}ms {t_dll_min * 1e3:7.1f}ms "
              f"{total_mib / t_dll:6.0f} | {t_wrap * 1e3:7.1f}ms | {t_zlib * 1e3:7.1f}ms | {ok}")

    print(f"\n== Stream única (texto, {total_mib:g} MiB em 1 entrada) ==")
    zb = fazer_zip([src])
    comps, caps = zip_entradas(zb)
    rodar_dll, _ = preparar_dll(comps, caps)
    t_dll, t_dll_min = medir(rodar_dll, 3, 1)
    t_wrap, _ = medir(lambda: inflate.inflate_batch(comps, caps), 3, 1)
    t_zlib, _ = medir(lambda: zlib.compress(src, 6), 3, 1)
    t_dec, _ = medir(lambda: zlib.decompress(zb_data) if False else
                     zlib.decompress(comps[0], -15), 5, 2)
    print(f"1 entrada x {total_mib:g} MiB: DLL {t_dll * 1e3:.1f} ms (min {t_dll_min * 1e3:.1f}) | "
          f"wrapper {t_wrap * 1e3:.1f} ms | zlib decompress {t_dec * 1e3:.2f} ms | "
          f"razão {total_mib * MIB / len(comps[0]):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
