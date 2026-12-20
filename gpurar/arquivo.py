"""Formato de arquivo .gpurar: compressão real com o pipeline do protótipo.

Layout::

    header  = magic "GPURAR" | versao u8 | algoritmo u8 | tamanho_original u64 | num_chunks u64
    chunk   = n u64 | crc32 u32 | tamanho_payload u64 | payload
    payload = primary u64 | offset i64
              | stream_huffman(vals) | stream_huffman(lens)
              | k u64 | tabela_de_simbolos int64[k]
    stream_huffman = n_bits u64 | L u8 | n_words u64 | n_syms u64
                     | syms int64[n_syms] | lens u8[n_syms]
                     | words u32[n_words] | gap u8[n_words]

Algoritmos:
  1 (legado)   bwt -> rle -> huffman
  2 (padrão)   bwt -> mtf -> rle -> huffman   (bzip2-like)
  0            chunk armazenado cru (fallback quando comprimir não compensa)

Formato v2 (atual)::
    header  = magic "GPURAR" | versao u8 (=2) | algoritmo u8 | tamanho_original u64 | num_chunks u64
    chunk   = n u64 | crc32 u32 | tamanho_payload u64 | alg_chunk u8 | payload

Formato v1 (legado, ainda legível): o mesmo header (versao 1) e
    chunk   = n u64 | crc32 u32 | tamanho_payload u64 | payload
(sem o byte alg_chunk; todos os chunks usam o algoritmo do header).

Payload comprimido (alg 1 ou 2)::

    primary u64 | offset i64
    | stream_huffman(vals) | stream_huffman(lens)
    | k u64 | tabela_de_simbolos int64[k]
    stream_huffman = n_bits u64 | L u8 | n_words u64 | n_syms u64
                     | syms int64[n_syms] | lens u8[n_syms]
                     | words u32[n_words] | gap u8[n_words]

Cada chunk é comprimido independentemente, o que permite paralelismo por chunk
e verificação de integridade (CRC32) parcial. Se o payload comprimido não for
menor que o chunk original, o chunk é gravado cru (alg_chunk = 0): o arquivo
nunca expande. Na descompressão a inversa do MTF é a paralela (scan de
permutações) na GPU e a sequencial na CPU.
"""

from __future__ import annotations

import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import kernels

MAGIC = b"GPURAR"
VERSAO = 2
VERSAO_LEGADO = 1
ALG_RAW = 0
ALG_BWT_RLE_HUF = 1       # legado: bwt -> rle -> huffman
ALG_BWT_MTF_RLE_HUF = 2   # bzip2-like: bwt -> mtf -> rle -> huffman
CHUNK_PADRAO = 1 << 20
MTF_BLOCK = 8192

_HEADER = "<BBQQ"
_CHUNK = "<QIQ"
_CHUNK_V2 = "<QIQB"
_STREAM = "<QBQQ"


# ---------------------------------------------------------------------------
# Serialização de tensores
# ---------------------------------------------------------------------------
def _b(t: torch.Tensor, dtype) -> bytes:
    return t.detach().cpu().numpy().astype(dtype, copy=False).tobytes()


def _t(buf: bytes, off: int, count: int, dtype) -> tuple[torch.Tensor, int]:
    arr = np.frombuffer(buf, dtype=dtype, count=count, offset=off)
    return torch.from_numpy(arr.copy()), off + count * np.dtype(dtype).itemsize


def _meta_da_tabela(tab_sym: torch.Tensor, tab_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extrai (símbolos, comprimentos) de uma tabela de decodificação."""
    ts = tab_sym.detach().cpu().numpy()
    tl = tab_len.detach().cpu().numpy()
    mask = tl > 0
    syms, idx = np.unique(ts[mask], return_index=True)
    lens = tl[mask][idx].astype(np.int64)
    return torch.from_numpy(syms.copy()), torch.from_numpy(lens.copy())


def _tabela_de_meta(syms: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstrói a tabela de decodificação a partir de (símbolos, comprimentos)."""
    lengths = [0] * (int(syms.max()) + 1)
    for s, l in zip(syms.tolist(), lens.tolist()):
        lengths[s] = l
    codes = kernels._canonical_codes(lengths)
    L = max(1, max(lengths))
    return kernels._decode_table(lengths, codes, L)


def _serializar_stream(h) -> bytes:
    words, gap, tab_sym, tab_len, n_bits = h
    syms, lens = _meta_da_tabela(tab_sym, tab_len)
    L = int(tab_sym.numel()).bit_length() - 1
    return b"".join(
        [
            struct.pack(_STREAM, n_bits, L, words.numel(), syms.numel()),
            _b(syms, np.int64),
            _b(lens, np.uint8),
            _b(words, np.uint32),
            _b(gap, np.uint8),
        ]
    )


def _desserializar_stream(buf: bytes, off: int):
    n_bits, _L, n_words, n_syms = struct.unpack_from(_STREAM, buf, off)
    off += struct.calcsize(_STREAM)
    syms, off = _t(buf, off, n_syms, np.int64)
    lens, off = _t(buf, off, n_syms, np.uint8)
    words, off = _t(buf, off, n_words, np.uint32)
    gap, off = _t(buf, off, n_words, np.uint8)
    tab_sym, tab_len = _tabela_de_meta(syms, lens.to(torch.int64))
    h = (words.to(torch.int64), gap.to(torch.int64), tab_sym, tab_len, int(n_bits))
    return h, off


# ---------------------------------------------------------------------------
# Compressão / descompressão
# ---------------------------------------------------------------------------
def _codificar_chunk(ch: bytes, dev: torch.device, algoritmo: int) -> bytes:
    """Payload comprimido de um chunk (bwt [+mtf] -> rle -> huffman)."""
    x = torch.frombuffer(bytearray(ch), dtype=torch.uint8).to(dev)
    bwt, primary, offset = kernels.bwt_encode(x)
    if algoritmo == ALG_BWT_MTF_RLE_HUF:
        bwt = kernels.mtf_encode(bwt, block=MTF_BLOCK)
    vals, lens = kernels.rle_encode(bwt)
    uniq, inv = torch.unique(lens, return_inverse=True)
    hv = kernels.huffman_encode(vals)
    hl = kernels.huffman_encode(inv)
    return b"".join(
        [
            struct.pack("<Qq", primary, offset),
            _serializar_stream(hv),
            _serializar_stream(hl),
            struct.pack("<Q", uniq.numel()),
            _b(uniq, np.int64),
        ]
    )


def _decodificar_payload(payload: bytes, alg: int, dev: torch.device) -> bytes:
    """Inverso de ``_codificar_chunk`` (payload já isolado do chunk)."""
    if alg not in (ALG_BWT_RLE_HUF, ALG_BWT_MTF_RLE_HUF):
        raise ValueError(f"algoritmo de chunk não suportado: {alg}")
    off = 0
    primary, offset = struct.unpack_from("<Qq", payload, off)
    off += struct.calcsize("<Qq")
    hv, off = _desserializar_stream(payload, off)
    hl, off = _desserializar_stream(payload, off)
    k = struct.unpack_from("<Q", payload, off)[0]
    off += 8
    uniq, off = _t(payload, off, k, np.int64)
    if off != len(payload):
        raise ValueError("payload inconsistente")
    vals = kernels.huffman_decode(*hv).to(dev)
    lens = uniq.to(dev)[kernels.huffman_decode(*hl).to(dev)]
    if vals.numel() != lens.numel():
        raise ValueError("chunk corrompido (streams inconsistentes)")
    bwt = kernels.rle_decode(vals, lens)
    if alg == ALG_BWT_MTF_RLE_HUF:
        # inversa paralela (scan de permutações) na GPU; na CPU a serial é mais rápida
        mtf_fn = kernels.mtf_decode_serial if dev.type == "cpu" else kernels.mtf_decode
        bwt = mtf_fn(bwt, block=MTF_BLOCK)
    x = kernels.bwt_decode(bwt, primary, offset)
    return x.to(torch.uint8).cpu().numpy().tobytes()


def _em_streams(fn, itens: list, dev: torch.device, streams: int) -> list:
    """Aplica ``fn`` a cada item; na GPU com ``streams > 1`` usa K CUDA streams.

    Uma thread por stream: enquanto o chunk i espera por sincronizações
    (``.tolist()``/``.cpu()``) o chunk j de outro stream já tem kernels
    enfileirados, sobrepondo H2D, compute e D2H. A saída é idêntica à do
    caminho sequencial (cada chunk é independente).
    """
    K = max(1, int(streams))
    if dev.type != "cuda" or K == 1 or len(itens) <= 1:
        return [fn(it) for it in itens]
    K = min(K, len(itens))
    resultado: list = [None] * len(itens)

    def worker(t: int) -> None:
        with torch.cuda.stream(torch.cuda.Stream(device=dev)):
            for i in range(t, len(itens), K):
                resultado[i] = fn(itens[i])

    with ThreadPoolExecutor(max_workers=K) as ex:
        for f in [ex.submit(worker, t) for t in range(K)]:
            f.result()
    return resultado


def comprimir(
    dados: bytes,
    device: str | torch.device = "cpu",
    chunk_size: int = CHUNK_PADRAO,
    algoritmo: int = ALG_BWT_MTF_RLE_HUF,
    streams: int = 1,
    progresso=None,
) -> bytes:
    """Comprime ``dados`` no formato .gpurar (versão 2).

    ``algoritmo``: 2 = bwt -> mtf -> rle -> huffman (padrão, bzip2-like);
    1 = bwt -> rle -> huffman (legado, útil para comparar pipelines).
    Por chunk: se o payload comprimido não for menor que o chunk original, o
    chunk é gravado cru (``alg_chunk = 0``) - o arquivo nunca expande.
    ``streams``: número de CUDA streams concorrentes para os chunks (GPU).
    ``progresso`` (opcional): callback ``(feito_bytes, total_bytes)`` chamado
    a cada chunk processado (pode vir de threads das streams CUDA).
    """
    if algoritmo not in (ALG_BWT_RLE_HUF, ALG_BWT_MTF_RLE_HUF):
        raise ValueError(f"algoritmo inválido: {algoritmo}")
    dev = torch.device(device)
    chunks = [dados[i : i + chunk_size] for i in range(0, len(dados), chunk_size)]
    if progresso is None:
        payloads = _em_streams(lambda ch: _codificar_chunk(ch, dev, algoritmo), chunks, dev, streams)
    else:
        total = len(dados)
        feito = [0]
        trava = threading.Lock()

        def codificar_e_reportar(ch: bytes) -> bytes:
            out = _codificar_chunk(ch, dev, algoritmo)
            with trava:
                feito[0] += len(ch)
                progresso(feito[0], total)
            return out

        payloads = _em_streams(codificar_e_reportar, chunks, dev, streams)
    partes = [MAGIC + struct.pack(_HEADER, VERSAO, algoritmo, len(dados), len(chunks))]
    for ch, payload in zip(chunks, payloads):
        alg_chunk = algoritmo
        if len(payload) >= len(ch):
            payload = ch
            alg_chunk = ALG_RAW
        crc = zlib.crc32(ch) & 0xFFFFFFFF
        partes.append(struct.pack(_CHUNK_V2, len(ch), crc, len(payload), alg_chunk))
        partes.append(payload)
    return b"".join(partes)


def descomprimir(
    blob: bytes,
    device: str | torch.device = "cpu",
    streams: int = 1,
    progresso=None,
) -> bytes:
    """Descomprime um blob .gpurar (v1 legado ou v2) validando magic e CRC32 por chunk."""
    if not blob.startswith(MAGIC):
        raise ValueError("não é um arquivo .gpurar (magic inválido)")
    dev = torch.device(device)
    versao, alg_hdr, _tam, n_chunks = struct.unpack_from(_HEADER, blob, len(MAGIC))
    if versao not in (VERSAO, VERSAO_LEGADO):
        raise ValueError(f"versão não suportada: {versao}")
    off = len(MAGIC) + struct.calcsize(_HEADER)
    itens: list[tuple[bytes, int, int, int]] = []
    for _ in range(n_chunks):
        if versao == VERSAO:
            n, crc, comp, alg_chunk = struct.unpack_from(_CHUNK_V2, blob, off)
            off += struct.calcsize(_CHUNK_V2)
        else:  # v1: sem byte de algoritmo por chunk
            n, crc, comp = struct.unpack_from(_CHUNK, blob, off)
            off += struct.calcsize(_CHUNK)
            alg_chunk = alg_hdr
        itens.append((blob[off : off + comp], alg_chunk, n, crc))
        off += comp

    def decodificar(item: tuple[bytes, int, int, int]) -> bytes:
        payload, alg_chunk, n, crc = item
        if alg_chunk == ALG_RAW:
            dados = payload
        else:
            try:
                dados = _decodificar_payload(payload, alg_chunk, dev)
            except ValueError:
                raise
            except Exception as e:  # payload corrompido: qualquer falha vira ValueError
                raise ValueError(f"chunk corrompido: {e}") from e
        if len(dados) != n or (zlib.crc32(dados) & 0xFFFFFFFF) != crc:
            raise ValueError("chunk corrompido (CRC32 não confere)")
        return dados

    if progresso is None:
        return b"".join(_em_streams(decodificar, itens, dev, streams))
    total = sum(it[2] for it in itens)
    feito = [0]
    trava = threading.Lock()

    def decodificar_e_reportar(item: tuple[bytes, int, int, int]) -> bytes:
        dados = decodificar(item)
        with trava:
            feito[0] += len(dados)
            progresso(feito[0], total)
        return dados

    return b"".join(_em_streams(decodificar_e_reportar, itens, dev, streams))
