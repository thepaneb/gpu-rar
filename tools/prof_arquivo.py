"""Perfila as etapas de comprimir/descomprimir do .gpurar (1 chunk de 1 MiB, com warmup)."""

from __future__ import annotations

import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import arquivo, data, kernels  # noqa: E402


def t(nome, fn, dev, warm=True):
    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    if warm:
        fn()
    sync()
    t0 = time.perf_counter()
    r = fn()
    sync()
    print(f"  {nome:<30} {(time.perf_counter() - t0) * 1e3:9.1f} ms")
    return r


def perfil_compress(dados, dev, nome):
    print(f"== comprimir ({nome}, {dev.type}) ==")
    x = torch.frombuffer(bytearray(dados), dtype=torch.uint8).to(dev)
    bwt, primary, offset = t("bwt_encode", lambda: kernels.bwt_encode(x), dev)
    ranks = t("mtf_encode", lambda: kernels.mtf_encode(bwt, block=arquivo.MTF_BLOCK), dev)
    vals, lens = t("rle_encode", lambda: kernels.rle_encode(ranks), dev)
    uniq, inv = t("torch.unique(lens)", lambda: torch.unique(lens, return_inverse=True), dev)
    hv = t("huffman_encode(vals)", lambda: kernels.huffman_encode(vals), dev)
    hl = t("huffman_encode(inv)", lambda: kernels.huffman_encode(inv), dev)
    t("serializar hv", lambda: arquivo._serializar_stream(hv), dev)
    t("serializar hl", lambda: arquivo._serializar_stream(hl), dev)


def perfil_decompress(dados, dev, nome):
    print(f"== descomprimir ({nome}, {dev.type}) ==")
    blob = arquivo.comprimir(dados, device="cpu")
    off = len(arquivo.MAGIC) + struct.calcsize(arquivo._HEADER)
    n, crc, comp = struct.unpack_from(arquivo._CHUNK, blob, off)
    off += struct.calcsize(arquivo._CHUNK)
    primary, offset = struct.unpack_from("<Qq", blob, off)
    off += struct.calcsize("<Qq")
    hv, off = t("desserializar stream vals", lambda: arquivo._desserializar_stream(blob, off), dev)
    hl, off = t("desserializar stream lens", lambda: arquivo._desserializar_stream(blob, off), dev)
    k = struct.unpack_from("<Q", blob, off)[0]
    off += 8
    uniq, off = arquivo._t(blob, off, k, np.int64)
    vals = t("huffman_decode vals", lambda: kernels.huffman_decode(*hv).to(dev), dev)
    dec_i = t("huffman_decode lens", lambda: kernels.huffman_decode(*hl).to(dev), dev)
    seq = t("rle_decode", lambda: kernels.rle_decode(vals, uniq.to(dev)[dec_i]), dev)
    mtf_fn = kernels.mtf_decode_serial if dev.type == "cpu" else kernels.mtf_decode
    bwt2 = t("mtf_decode", lambda: mtf_fn(seq, block=arquivo.MTF_BLOCK), dev)
    x = t("bwt_decode", lambda: kernels.bwt_decode(bwt2, primary, offset), dev)
    t("tobytes+crc", lambda: (zlib.crc32(x.to(torch.uint8).cpu().numpy().tobytes()) & 0xFFFFFFFF), dev)


if __name__ == "__main__":
    dados = data.texto(1 << 20).numpy().tobytes()
    dev = torch.device("cuda")
    perfil_decompress(dados, dev, "texto")
    perfil_compress(dados, dev, "texto")
