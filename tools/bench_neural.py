"""Bench do experimento neural (Python NEUR1 vs C NEU1C vs zlib)."""
from __future__ import annotations
import os, sys, time, zlib
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar.neural import compress_neural, decompress_neural, compress_neural_c, decompress_neural_c

CASES = {
    "texto repetitivo 2KB": (b"O rato roeu a roupa do rei de Roma. " * 55)[:2048],
    "log repetitivo 2KB": (b"2026-12-21 INFO service=api status=200 latency=12ms\n" * 40)[:2048],
    "codigo 1.5KB": b"def compress(data):\n    out = []\n    for i, b in enumerate(data):\n        out.append(b ^ 0x55)\n    return bytes(out)\n" * 12,
    "json 2KB": (b'{"id":1,"name":"Alice","status":"ok"},' * 45)[:2048],
    "aleatorio 256B": os.urandom(256),
}


def row(name, data, blob, comp_s, dec_s, ok):
    ratio = len(data) / len(blob) if blob else 0
    print(f"{name:24} in={len(data):5} out={len(blob):5} ratio={ratio:6.2f}x comp={comp_s:6.3f}s dec={dec_s:6.3f}s ok={ok}")


def main():
    exe = RAIZ / "native" / ("neural1c.exe" if os.name == "nt" else "neural1c")
    for cname, data in CASES.items():
        print(f"\n== {cname} ==")
        t0 = time.time(); b = compress_neural(data, mode='adaptive', ctx=16, hidden=64, seed=42, lr=0.01, mix=False); t1 = time.time()
        r = decompress_neural(b, lr=0.01); t2 = time.time()
        row("python NEUR1", data, b, t1 - t0, t2 - t1, r.data == data)
        if exe.exists():
            t0 = time.time(); b2 = compress_neural_c(data, mode='adaptive', ctx=16, hidden=64, seed=42); t1 = time.time()
            r2 = decompress_neural_c(b2); t2 = time.time()
            row("C NEU1C", data, b2, t1 - t0, t2 - t1, r2 == data)
        else:
            print("C NEU1C                  (binário ausente)")
        t0 = time.time(); z = zlib.compress(data, 9); t1 = time.time(); z2 = zlib.decompress(z); t2 = time.time()
        row("zlib -9", data, z, t1 - t0, t2 - t1, z2 == data)


if __name__ == '__main__':
    main()
