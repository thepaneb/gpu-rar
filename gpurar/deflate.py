"""Encoder/decoder Deflate (RFC 1951) com primitivas vetorizadas e nativas.

Encoder:
- LZ77 guloso (default: cadeia C=128 de candidatos do mesmo k-grama, chunk
  1 MiB, janela 32768, comprimento 3..258, lazy opcional) via motor nativo
  CUDA (`lz77_native.cu` + `deflate_pack.cu`), nativo de CPU (`lz77_cpu.cpp`)
  ou primitivas torch (`motor="torch"`).
- Por chunk escolhe o menor bloco em bits entre **Huffman dinâmico**
  (BTYPE=10: árvores por bloco a partir das frequências dos tokens;
  cabeçalho RLE 16/17/18 conforme RFC), **Huffman fixo** (BTYPE=01) e
  **stored** (BTYPE=00, cru). O cabeçalho dinâmico é montado em Python
  (minúsculo); tokens e bit-packing são nativos (CUDA) ou vetorizados em
  torch (CPU), com tokens de até 64 bits.
- `parsing="guloso"` (default, rápido) ou `parsing="otimo"` (DP com custo de
  bits: fronteira de Pareto por posição — GPU ou CPU — e DP sequencial em C++
  nativo, `iteracoes` passes, `podar` opções por segmento; mesmos bytes na CPU
  e na GPU). Com vários chunks o DP roda em paralelo por chunk (`workers`).
- Blocos concatenados de forma contígua em bits.

Saída é Deflate padrão, verificada por `zlib`/`zipfile`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import kernels, lz77, lz77_cpu, pack

__all__ = ["comprimir_deflate", "TAMANHO_MAX_JANELA"]

TAMANHO_MAX_JANELA = 32768

# RFC 1951 3.2.5: comprimento -> (código 257..285, bits extras)
_LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
             35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258]
_LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
              3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0]
# RFC 1951 3.2.5: distância -> (código 0..29, bits extras)
_DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
              257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
              8193, 12289, 16385, 24577]
_DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
               7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13]
# RFC 1951 3.2.7: ordem dos códigos de comprimento de código
_ORDER_CL = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]
_N_LITLEN = 286
_N_DIST = 30


def _reverso(c: int, l: int) -> int:
    r = 0
    for _ in range(l):
        r = (r << 1) | (c & 1)
        c >>= 1
    return r


def _tabelas_fixas():
    """Comprimentos e códigos (canônicos, já invertidos) do Huffman fixo."""
    ll_len = [8] * 144 + [9] * 112 + [7] * 24 + [8] * 8  # 288 símbolos
    ll_codes = kernels._canonical_codes(ll_len)
    ll_rev = [_reverso(ll_codes[s], ll_len[s]) for s in range(288)]
    dist_len = [5] * 32
    dist_codes = kernels._canonical_codes(dist_len)
    dist_rev = [_reverso(dist_codes[s], 5) for s in range(32)]
    return ll_len, ll_rev, dist_len, dist_rev


def _length_tables():
    tab = torch.zeros(259, dtype=torch.int64)  # indexado por comprimento 3..258
    eb = torch.zeros(259, dtype=torch.int64)
    base = torch.zeros(259, dtype=torch.int64)
    for i, (b, e) in enumerate(zip(_LEN_BASE, _LEN_EXTRA)):
        hi = (_LEN_BASE[i + 1] - 1) if i + 1 < len(_LEN_BASE) else 258
        for L in range(b, hi + 1):
            tab[L] = 257 + i
            eb[L] = e
            base[L] = b
    return tab, eb, base


_LL_LEN, _LL_REV, _DIST_LEN, _DIST_REV = _tabelas_fixas()
_LEN_TAB, _LEN_EB, _LEN_BASE_OF = _length_tables()
_DIST_BASE_T = torch.tensor(_DIST_BASE, dtype=torch.int64)
_DIST_EB_T = torch.tensor(_DIST_EXTRA, dtype=torch.int64)


def _tokens(x: torch.Tensor, min_len: int, max_len: int, janela: int,
            cadeia: int = 1, preguicoso: bool = False,
            motor: str = "torch", max_lazy: int = 0, too_far: int = 0,
            parsing: str = "guloso", iteracoes: int = 3,
            podar: int = 3, matches=None) -> dict:
    """LZ77 -> arrays de tokens (código litlen, extras, distância).

    ``motor``: "torch" usa kernels.lz77_greedy; "cuda" usa o kernel nativo
    (lz77_native.dll) e falha se indisponível; "cpu" usa o LZ77 nativo de
    CPU (lz77_cpu.dll). ``parsing="otimo"`` usa o parsing ótimo (DP) da
    biblioteca nativa de CPU, independente do motor. ``matches`` (opcional)
    reusa (starts, lens, dists) previamente calculados (ex.: em paralelo).
    """
    dev = x.device
    n = x.numel()
    j = min(janela, TAMANHO_MAX_JANELA)
    if matches is not None:
        s0, l0, d0 = matches[:3]
        starts_m = torch.from_numpy(np.ascontiguousarray(s0, dtype=np.int64)).to(dev)
        lens_m = torch.from_numpy(np.ascontiguousarray(l0, dtype=np.int64)).to(dev)
        dists_m = torch.from_numpy(np.ascontiguousarray(d0, dtype=np.int64)).to(dev)
    elif parsing == "otimo":
        if not lz77_cpu.disponivel():
            raise RuntimeError("parsing ótimo requer o LZ77 nativo de CPU: "
                               + str(lz77_cpu.motivo_indisponivel()))
        dados = x.detach().contiguous().cpu().numpy().tobytes()
        s, l, d, _ = lz77_cpu.lz77_opt_cpu(
            dados, min_len, max_len, j, cadeia, too_far, iteracoes, podar)
        starts_m = torch.from_numpy(s).to(dev)
        lens_m = torch.from_numpy(l).to(dev)
        dists_m = torch.from_numpy(d).to(dev)
    elif motor == "cuda":
        if not (x.is_cuda and lz77.disponivel()):
            raise RuntimeError("LZ77 nativo indisponível: " + str(lz77.motivo_indisponivel()))
        dados = x.detach().contiguous().cpu().numpy().tobytes()
        s, l, d = lz77.lz77_greedy_cuda(
            dados, min_len, max_len, j, cadeia, preguicoso, max_lazy=max_lazy,
            too_far=too_far)
        starts_m = torch.from_numpy(s).to(dev)
        lens_m = torch.from_numpy(l).to(dev)
        dists_m = torch.from_numpy(d).to(dev)
    elif motor == "cpu":
        if x.is_cuda or not lz77_cpu.disponivel():
            raise RuntimeError("LZ77 nativo CPU indisponível: "
                               + str(lz77_cpu.motivo_indisponivel()))
        dados = x.detach().contiguous().numpy().tobytes()
        s, l, d = lz77_cpu.lz77_greedy_cpu(
            dados, min_len, max_len, j, cadeia, preguicoso, max_lazy=max_lazy,
            too_far=too_far)
        starts_m = torch.from_numpy(s)
        lens_m = torch.from_numpy(l)
        dists_m = torch.from_numpy(d)
    else:
        starts_m, lens_m, dists_m = kernels.lz77_greedy(
            x, min_len=min_len, max_len=max_len, janela=j,
            cadeia=cadeia, preguicoso=preguicoso, max_lazy=max_lazy,
            too_far=too_far,
        )
    cob = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    if starts_m.numel():
        cob.index_add_(0, starts_m, torch.ones_like(starts_m))
        cob.index_add_(0, starts_m + lens_m, -torch.ones_like(starts_m))
    coberto = torch.cumsum(cob, 0)[:n] > 0
    lit_pos = torch.nonzero(~coberto, as_tuple=True)[0]
    pos_all = torch.cat([lit_pos, starts_m])
    is_m = torch.cat([torch.zeros(lit_pos.numel(), dtype=torch.bool, device=dev),
                      torch.ones(starts_m.numel(), dtype=torch.bool, device=dev)])
    order = torch.argsort(pos_all)
    pos_all = pos_all[order]
    is_m = is_m[order]
    T = pos_all.numel()
    lit_val = x[pos_all].to(torch.int64)
    mlen = torch.ones(T, dtype=torch.int64, device=dev)
    mlen[is_m] = lens_m
    mdist = torch.zeros(T, dtype=torch.int64, device=dev)
    mdist[is_m] = dists_m

    len_tab = _LEN_TAB.to(dev)
    len_eb = _LEN_EB.to(dev)
    len_base = _LEN_BASE_OF.to(dev)
    dist_base = _DIST_BASE_T.to(dev)
    dist_eb = _DIST_EB_T.to(dev)

    mlen_c = mlen.clamp(0, 258)
    sym_len = len_tab[mlen_c]
    lcode = torch.where(is_m, sym_len, lit_val)  # símbolo litlen 0..285
    leb = len_eb[mlen_c]
    lval = mlen - len_base[mlen_c]
    dcode = (torch.searchsorted(dist_base, mdist, right=True) - 1).clamp(0, 29)
    deb = dist_eb[dcode]
    dval = mdist - dist_base[dcode]
    return {
        "T": T, "n": n, "dev": dev, "is_m": is_m, "lcode": lcode,
        "leb": leb, "lval": lval, "dcode": dcode, "deb": deb, "dval": dval,
    }


def _espalhar_bits(words: torch.Tensor, offs: torch.Tensor, vals: torch.Tensor) -> None:
    """OR de valores de até 64 bits nas posições de bit ``offs`` (palavras de 32 bits)."""
    w = offs >> 5
    sh = offs & 31
    lo = vals & 0xFFFFFFFF
    hi = vals >> 32
    words.index_add_(0, w, (lo << sh) & 0xFFFFFFFF)
    low_hi = torch.where(sh > 0, lo >> (32 - sh), torch.zeros_like(lo))
    words.index_add_(0, w + 1, low_hi)
    if bool((hi != 0).any()):
        words.index_add_(0, w + 1, (hi << sh) & 0xFFFFFFFF)
        words.index_add_(0, w + 2, torch.where(sh > 0, hi >> (32 - sh), torch.zeros_like(hi)))


def _empacotar(tk: dict, header: list[tuple[int, int]],
               ll_len: torch.Tensor, ll_rev: torch.Tensor,
               dist_len: torch.Tensor, dist_rev: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Empacota cabeçalho + tokens + EOB em palavras de 32 bits (até 64 bits/token)."""
    dev = tk["dev"]
    is_m = tk["is_m"]
    lcode, leb, lval, dcode, deb, dval = (
        tk["lcode"], tk["leb"], tk["lval"], tk["dcode"], tk["deb"], tk["dval"])
    ll_bits = ll_len[lcode]
    val_lit = ll_rev[lcode]
    if bool(is_m.any()):
        d_bits = dist_len[dcode]
        val_m = (val_lit
                 + (lval << ll_bits)
                 + (dist_rev[dcode] << (ll_bits + leb))
                 + (dval << (ll_bits + leb + d_bits)))
        nbits_m = ll_bits + leb + d_bits + deb
        val = torch.where(is_m, val_m, val_lit)
        nbits = torch.where(is_m, nbits_m, ll_bits)
    else:
        val, nbits = val_lit, ll_bits
    nbits = torch.cat([nbits, ll_len[256:257]])
    val = torch.cat([val, ll_rev[256:257]])
    if header:
        hv = torch.tensor([v for v, _ in header], dtype=torch.int64, device=dev)
        hb = torch.tensor([b for _, b in header], dtype=torch.int64, device=dev)
        nbits = torch.cat([hb, nbits])
        val = torch.cat([hv, val])
    total_bits = int(nbits.sum())
    offs = torch.cumsum(nbits, 0) - nbits
    n_words = (total_bits + 31) // 32 + 2
    words = torch.zeros(n_words, dtype=torch.int64, device=dev)
    _espalhar_bits(words, offs, val)
    return total_bits, words


def _nbits_tokens(tk: dict, ll_len: torch.Tensor, dist_len: torch.Tensor) -> int:
    """Total de bits dos tokens + EOB com as tabelas dadas (sem empacotar)."""
    is_m = tk["is_m"]
    lcode, dcode, leb, deb = tk["lcode"], tk["dcode"], tk["leb"], tk["deb"]
    ll_bits = ll_len[lcode]
    extra = torch.where(is_m, leb + dist_len[dcode] + deb, torch.zeros_like(leb))
    return int((ll_bits + extra).sum()) + int(ll_len[256])


def _rle_comprimentos(lengths: list[int]) -> list[tuple[int, int]]:
    """RLE dos comprimentos de código (símbolos 0..15, 16, 17, 18 da RFC)."""
    out: list[tuple[int, int]] = []
    i, n = 0, len(lengths)
    while i < n:
        v = lengths[i]
        j = i
        while j < n and lengths[j] == v:
            j += 1
        run = j - i
        if v == 0:
            while run > 0:
                if run >= 11:
                    c = min(run, 138)
                    out.append((18, c))
                elif run >= 3:
                    c = min(run, 10)
                    out.append((17, c))
                else:
                    c = 1
                    out.append((0, 0))
                run -= c
        else:
            out.append((v, 0))
            run -= 1
            while run > 0:
                if run >= 4:
                    c = min(run, 6)
                    out.append((16, c))
                elif run == 3:
                    c = 3
                    out.append((16, 3))
                else:
                    c = 1
                    out.append((v, 0))
                run -= c
        i = j
    return out


def _montar_dinamico(counts_ll: list[int], counts_d: list[int], final: bool):
    """Cabeçalho + tabelas do bloco dinâmico a partir dos histogramas.

    Retorna ``(hdr, lens_ll, lens_d, ll_len_list, ll_rev_list, dist_rev_list)``.
    """
    lens_ll = kernels._huffman_lengths(counts_ll, 15)
    lens_d = kernels._huffman_lengths(counts_d, 15) if any(counts_d) else [0] * _N_DIST
    hlit = max(257, max(i for i, v in enumerate(lens_ll) if v) + 1)
    hdist = max(1, max((i for i, v in enumerate(lens_d) if v), default=-1) + 1)
    comb = lens_ll[:hlit] + lens_d[:hdist]
    rle = _rle_comprimentos(comb)
    counts_cl = [0] * 19
    for sym, _cnt in rle:
        counts_cl[sym] += 1
    lens_cl = kernels._huffman_lengths(counts_cl, 7)
    codes_cl = kernels._canonical_codes(lens_cl)
    hclen = 19
    while hclen > 4 and lens_cl[_ORDER_CL[hclen - 1]] == 0:
        hclen -= 1
    hdr: list[tuple[int, int]] = [
        ((1 if final else 0) | (2 << 1), 3),
        (hlit - 257, 5), (hdist - 1, 5), (hclen - 4, 4),
    ]
    for i in range(hclen):
        hdr.append((lens_cl[_ORDER_CL[i]], 3))
    for sym, cnt in rle:
        l = lens_cl[sym]
        hdr.append((_reverso(codes_cl[sym], l), l))
        if sym == 16:
            hdr.append((cnt - 3, 2))
        elif sym == 17:
            hdr.append((cnt - 3, 3))
        elif sym == 18:
            hdr.append((cnt - 11, 7))
    ll_codes = kernels._canonical_codes(lens_ll)
    ll_len_list = lens_ll + [0, 0]  # 288
    ll_rev_list = [(_reverso(ll_codes[s], lens_ll[s]) if lens_ll[s] else 0)
                   for s in range(_N_LITLEN)] + [0, 0]
    d_codes = kernels._canonical_codes(lens_d)
    dist_rev_list = [(_reverso(d_codes[s], lens_d[s]) if lens_d[s] else 0)
                     for s in range(_N_DIST)]
    return hdr, lens_ll, lens_d, ll_len_list, ll_rev_list, dist_rev_list


def _preparar_dinamico(tk: dict, final: bool):
    """Prepara o cabeçalho/árvores do bloco dinâmico; retorna (bits, hdr, tabelas)."""
    dev = tk["dev"]
    is_m = tk["is_m"]
    counts_ll = torch.bincount(tk["lcode"], minlength=_N_LITLEN).cpu().tolist()
    counts_ll[256] += 1  # EOB
    if bool(is_m.any()):
        counts_d = torch.bincount(tk["dcode"][is_m], minlength=_N_DIST).cpu().tolist()
    else:
        counts_d = [0] * _N_DIST
    hdr, lens_ll, lens_d, ll_len_list, ll_rev_list, dist_rev_list = (
        _montar_dinamico(counts_ll, counts_d, final))
    ll_len_t = torch.tensor(ll_len_list, dtype=torch.int64, device=dev)
    ll_rev_t = torch.tensor(ll_rev_list, dtype=torch.int64, device=dev)
    dl_t = torch.tensor(lens_d, dtype=torch.int64, device=dev)
    dr_t = torch.tensor(dist_rev_list, dtype=torch.int64, device=dev)
    hdr_bits = sum(b for _, b in hdr)
    total = hdr_bits + _nbits_tokens(tk, ll_len_t, dl_t)
    return total, hdr, ll_len_t, ll_rev_t, dl_t, dr_t


def _bits_stored(n: int, off_mod8: int) -> int:
    """Bits de um bloco stored (dividido em sub-blocos de <= 65535 bytes)."""
    bits = 0
    off = off_mod8
    rem = n
    if n == 0:
        pad = (8 - ((off + 3) % 8)) % 8
        return 3 + pad + 32
    while rem > 0:
        sub = min(rem, 0xFFFF)
        pad = (8 - ((off + 3) % 8)) % 8
        b = 3 + pad + 32 + 8 * sub
        bits += b
        off = (off + b) % 8
        rem -= sub
    return bits


def _stored_words(x: torch.Tensor, final: bool, off_mod8: int) -> tuple[int, torch.Tensor]:
    """Um ou mais blocos stored (BTYPE=00) concatenados (sub-blocos <= 65535)."""
    n = x.numel()
    dados = x.to(torch.uint8).cpu().numpy()
    blocos: list[tuple[int, torch.Tensor]] = []
    off = off_mod8
    if n == 0:
        pad = (8 - ((off + 3) % 8)) % 8
        blocos.append(_stored_sub(np.zeros(0, np.uint8), final, pad))
    else:
        pos = 0
        while pos < n:
            sub = min(n - pos, 0xFFFF)
            ultimo = pos + sub >= n
            pad = (8 - ((off + 3) % 8)) % 8
            b, w = _stored_sub(dados[pos : pos + sub], final if ultimo else False, pad)
            blocos.append((b, w))
            off = (off + b) % 8
            pos += sub
    total = sum(b for b, _ in blocos)
    nw = total // 32 + 8
    out = torch.zeros(nw, dtype=torch.int64)
    o = 0
    for bits, w in blocos:
        g = o >> 5
        sh = o & 31
        k = w.numel()
        out[g : g + k] += (w << sh) & 0xFFFFFFFF
        if sh:
            out[g + 1 : g + 1 + k] += w >> (32 - sh)
        o += bits
    return total, out


def _stored_sub(dados: np.ndarray, final: bool, pad: int) -> tuple[int, torch.Tensor]:
    """Um bloco stored: BFINAL + BTYPE=00 + pad + LEN/NLEN + bytes crus."""
    n = int(dados.size)
    total_bits = 3 + pad + 32 + 8 * n
    bits = np.zeros(total_bits, dtype=np.uint8)
    bits[0] = 1 if final else 0
    pos = 3 + pad
    nlen = n ^ 0xFFFF
    for i in range(16):
        bits[pos + i] = (n >> i) & 1
        bits[pos + 16 + i] = (nlen >> i) & 1
    if n:
        bits[pos + 32 : pos + 32 + 8 * n] = np.unpackbits(dados, bitorder="little")
    nb = (total_bits + 7) // 8
    nb4 = (nb + 3) // 4 * 4
    buf = np.zeros(nb4, dtype=np.uint8)
    buf[:nb] = np.packbits(bits, bitorder="little")[:nb]
    words = buf.view("<u4").astype(np.int64)
    return total_bits, torch.from_numpy(words.copy())


def _bits_dos_tokens(counts_ll: list[int], counts_d: list[int], extra_len: int,
                     extra_dist: int, ll_len, d_len) -> int:
    """Bits de tokens + EOB + extras a partir dos histogramas de símbolos."""
    total = extra_len + extra_dist
    for i, c in enumerate(counts_ll):
        if c:
            total += c * ll_len[i]
    for i, c in enumerate(counts_d):
        if c:
            total += c * d_len[i]
    return total


def _finalizar_bloco_nativo(dados: bytes, final: bool, off_mod8: int,
                            s, l, d) -> tuple[int, torch.Tensor]:
    """Tokens nativos + escolha de bloco + empacotamento, dados os matches."""
    n = len(dados)
    counts_ll, counts_d, extra_len, extra_dist, _T = pack.tokens_begin(dados, s, l, d)
    # dinâmico
    hdr_d, lens_ll, lens_d, ll_len_d, ll_rev_d, d_rev_d = _montar_dinamico(
        counts_ll, counts_d, final)
    bits_d = sum(b for _, b in hdr_d) + _bits_dos_tokens(
        counts_ll, counts_d, extra_len, extra_dist, ll_len_d, lens_d)
    # fixo
    hdr_f = [((1 if final else 0) | (1 << 1), 3)]
    bits_f = 3 + _bits_dos_tokens(
        counts_ll, counts_d, extra_len, extra_dist, _LL_LEN, _DIST_LEN)
    # stored
    bits_s = _bits_stored(n, off_mod8) if n <= 0xFFFFFF else 1 << 62
    if bits_d <= bits_f and bits_d <= bits_s:
        hdr_w, alvo = hdr_d, bits_d
        ll_len_w, ll_rev_w, d_len_w, d_rev_w = ll_len_d, ll_rev_d, lens_d, d_rev_d
    elif bits_f <= bits_s:
        hdr_w, alvo = hdr_f, bits_f
        ll_len_w, ll_rev_w, d_len_w, d_rev_w = _LL_LEN, _LL_REV, _DIST_LEN, _DIST_REV
    else:
        x_cpu = torch.frombuffer(bytearray(dados), dtype=torch.uint8)
        return _stored_words(x_cpu, final, off_mod8)
    hv = np.array([v for v, _ in hdr_w], dtype=np.int32)
    hb = np.array([b for _, b in hdr_w], dtype=np.int32)
    cap = (alvo + 31) // 32 + 8
    total, words = pack.pack_block(hv, hb, ll_len_w, ll_rev_w, d_len_w, d_rev_w, cap)
    w = torch.from_numpy(words.astype(np.int64))
    return total, w


def _bloco_nativo_dados(dados: bytes, final: bool, min_len: int, max_len: int,
                        janela: int, off_mod8: int, cadeia: int,
                        preguicoso: bool, max_lazy: int = 0,
                        too_far: int = 0, parsing: str = "guloso",
                        iteracoes: int = 3,
                        podar: int = 3, matches=None) -> tuple[int, torch.Tensor]:
    """Caminho CUDA nativo a partir dos bytes do chunk (sem tensor GPU)."""
    if matches is not None:
        s, l, d = matches[:3]
        return _finalizar_bloco_nativo(dados, final, off_mod8, s, l, d)
    n = len(dados)
    j = min(janela, TAMANHO_MAX_JANELA)
    if parsing == "otimo":
        if not lz77_cpu.disponivel():
            raise RuntimeError("parsing ótimo requer o LZ77 nativo de CPU: "
                               + str(lz77_cpu.motivo_indisponivel()))
        if lz77.disponivel():
            off, pairs, mm = lz77.pareto_cuda(
                dados, min_len, max_len, j, cadeia, too_far)
            s, l, d, _ = lz77_cpu.dp_pareto_cpu(
                dados, off, pairs, min_len, max_len, iteracoes, podar)
        else:
            s, l, d, _ = lz77_cpu.lz77_opt_cpu(
                dados, min_len, max_len, j, cadeia, too_far, iteracoes, podar)
    else:
        s, l, d = lz77.lz77_greedy_cuda(
            dados, min_len, max_len, j, cadeia, preguicoso, max_lazy=max_lazy,
            too_far=too_far)
    return _finalizar_bloco_nativo(dados, final, off_mod8, s, l, d)


def _bloco_nativo(x: torch.Tensor, final: bool, min_len: int, max_len: int,
                  janela: int, off_mod8: int, cadeia: int,
                  preguicoso: bool, max_lazy: int = 0,
                  too_far: int = 0, parsing: str = "guloso",
                  iteracoes: int = 3, podar: int = 3,
                  matches=None) -> tuple[int, torch.Tensor]:
    """Caminho CUDA nativo: LZ77 + tokens + escolha de bloco + bit-packing."""
    dados = x.detach().contiguous().cpu().numpy().tobytes()
    return _bloco_nativo_dados(dados, final, min_len, max_len, janela, off_mod8,
                               cadeia, preguicoso, max_lazy, too_far, parsing,
                               iteracoes, podar, matches)


def _bloco(x: torch.Tensor, final: bool, min_len: int, max_len: int,
           janela: int, off_mod8: int, cadeia: int = 1,
           preguicoso: bool = False, motor: str = "torch",
           max_lazy: int = 0, too_far: int = 0, parsing: str = "guloso",
           iteracoes: int = 3, podar: int = 3,
           matches=None) -> tuple[int, torch.Tensor]:
    """Escolhe o menor bloco (dynamic x fixed x stored) e empacota só o vencedor."""
    dev = x.device
    n = x.numel()
    if motor == "cuda":
        if not (x.is_cuda and lz77.disponivel() and pack.disponivel()):
            raise RuntimeError(
                "motor cuda indisponível: " + str(
                    lz77.motivo_indisponivel() or pack.motivo_indisponivel() or "sem CUDA"))
        if n > 0:
            return _bloco_nativo(x, final, min_len, max_len, janela, off_mod8,
                                 cadeia, preguicoso, max_lazy, too_far, parsing,
                                 iteracoes, podar, matches)
    tk = _tokens(x, min_len, max_len, janela, cadeia, preguicoso, motor,
                 max_lazy, too_far, parsing, iteracoes, podar, matches)
    # fixed: calcula bits sem empacotar
    ll_len_f = torch.tensor(_LL_LEN, dtype=torch.int64, device=dev)
    dl_f = torch.tensor(_DIST_LEN, dtype=torch.int64, device=dev)
    bits_f = 3 + _nbits_tokens(tk, ll_len_f, dl_f)
    # dynamic
    dyn = _preparar_dinamico(tk, final) if n > 0 else None
    bits_d = dyn[0] if dyn else 1 << 62
    # stored
    bits_s = _bits_stored(n, off_mod8) if n <= 0xFFFFFF else 1 << 62
    if bits_d <= bits_f and bits_d <= bits_s:
        _, hdr, ll_len_t, ll_rev_t, dl_t, dr_t = dyn
        return _empacotar(tk, hdr, ll_len_t, ll_rev_t, dl_t, dr_t)
    if bits_f <= bits_s:
        ll_rev_f = torch.tensor(_LL_REV, dtype=torch.int64, device=dev)
        dr_f = torch.tensor(_DIST_REV, dtype=torch.int64, device=dev)
        hdr_f = [((1 if final else 0) | (1 << 1), 3)]
        return _empacotar(tk, hdr_f, ll_len_f, ll_rev_f, dl_f, dr_f)
    return _stored_words(x, final, off_mod8)


def _juntar_blocos(blocos: list[tuple[int, torch.Tensor]]) -> bytes:
    """Concatena blocos Deflate de forma contígua em bits (sem padding por bloco)."""
    total = sum(b[0] for b in blocos)
    nw = 0
    off = 0
    for bits, w in blocos:
        k = w.numel()
        if k:
            fim = (off >> 5) + k + (1 if (off & 31) else 0)
            if fim > nw:
                nw = fim
        off += bits
    out = torch.zeros(max(1, nw), dtype=torch.int64)
    off = 0
    for bits, w in blocos:
        g = off >> 5
        sh = off & 31
        k = w.numel()
        out[g : g + k] += (w << sh) & 0xFFFFFFFF
        if sh:
            out[g + 1 : g + 1 + k] += w >> (32 - sh)
        off += bits
    nb = (total + 7) // 8
    return out.numpy().astype("<u4").tobytes()[:nb]


def comprimir_deflate(
    dados: bytes,
    device: str | torch.device = "cpu",
    chunk_size: int = 1 << 20,
    min_len: int = 3,
    max_len: int = 258,
    janela: int = 32768,
    cadeia: int = 128,
    preguicoso: bool = False,
    motor: str = "auto",
    max_lazy: int = 0,
    too_far: int = 0,
    parsing: str = "guloso",
    iteracoes: int = 3,
    podar: int = 3,
    workers: int = 0,
    progresso=None,
) -> bytes:
    """Comprime ``dados`` em Deflate cru (RFC 1951), escolhendo o bloco por chunk.

    ``cadeia`` = nº de ocorrências anteriores (mesmo hash) testadas por
    posição no LZ77 guloso (default 128); ``preguicoso`` = lazy matching de
    1 byte (default False; com ``max_lazy`` > 0 só compara quando o match é
    menor que max_lazy); ``too_far`` > 0 descarta match de comprimento mínimo
    a distância > too_far. ``motor``: "auto" usa o pipeline nativo CUDA
    (LZ77 + tokens + bit-packing) na GPU, o LZ77 nativo de CPU na CPU, e cai
    para as primitivas torch se o nativo não estiver compilado; "torch" força
    as primitivas vetorizadas; "cuda" exige o pipeline CUDA; "cpu" exige o
    LZ77 nativo de CPU (tokens/pack em torch). ``parsing``: "guloso" (rápido)
    ou "otimo" (DP com custos de Huffman em CPU nativa, ``iteracoes`` passes;
    a mesma seleção de matches vale para CPU e GPU). ``podar``: no DP, 0
    considera todos os comprimentos 3..Lmax (exato); k > 0 considera apenas
    os k maiores comprimentos de cada segmento da fronteira de Pareto
    (default 3, ~2x mais rápido em json/logs com perda < 1% de razão).
    ``workers``: threads para o parsing ótimo e para o LZ77 nativo de CPU no
    modo guloso quando há mais de um chunk (0 = automático até 8; 1 =
    sequencial); no caminho ótimo com GPU o Pareto e a montagem dos blocos
    ficam na thread principal e o DP roda em paralelo entre chunks.
    ``progresso`` (opcional): callback ``(feito_bytes, total_bytes)`` chamado
    a cada bloco finalizado (na thread principal, em ordem).
    """
    if parsing not in ("guloso", "otimo"):
        raise ValueError('parsing deve ser "guloso" ou "otimo"')
    dev = torch.device(device)
    if motor == "auto":
        if dev.type == "cuda" and lz77.disponivel() and pack.disponivel():
            motor = "cuda"
        elif dev.type == "cpu" and lz77_cpu.disponivel():
            motor = "cpu"
        else:
            motor = "torch"
    uso_cuda = motor == "cuda"
    if uso_cuda and not (dev.type == "cuda" and lz77.disponivel()
                         and pack.disponivel()):
        raise RuntimeError(
            "motor cuda indisponível: " + str(
                "sem CUDA" if dev.type != "cuda" else
                (lz77.motivo_indisponivel() or pack.motivo_indisponivel())))
    chunk_size = max(1, min(int(chunk_size), 1 << 20))
    blocos: list[tuple[int, torch.Tensor]] = []
    if len(dados) == 0:
        x = torch.empty(0, dtype=torch.uint8, device=dev)
        bits, w = _bloco(x, True, min_len, max_len, janela, 0, cadeia, preguicoso,
                         motor, max_lazy, too_far, parsing, iteracoes, podar)
        blocos.append((bits, w.cpu()))
        return _juntar_blocos(blocos)
    n_chunks = (len(dados) + chunk_size - 1) // chunk_size
    off_bits = 0
    feito = 0
    if n_chunks > 1 and (
            parsing == "otimo" or (not uso_cuda and motor == "cpu")):
        n_threads = int(workers) if workers and workers > 0 else min(os.cpu_count() or 1, 8)
        if n_threads > 1:
            jw = min(janela, TAMANHO_MAX_JANELA)
            pedacos = [dados[i * chunk_size : (i + 1) * chunk_size]
                       for i in range(n_chunks)]
            limite = max(2, min(n_threads + 1, 8))
            pend: dict[int, tuple] = {}
            head = 0

            def concluir_head():
                nonlocal off_bits, head, feito
                fut, ch_h = pend.pop(head)
                res = fut.result()
                s, l, d = res[0], res[1], res[2]
                ultimo = head == n_chunks - 1
                if uso_cuda:
                    bits, w = _finalizar_bloco_nativo(ch_h, ultimo, off_bits & 7,
                                                      s, l, d)
                else:
                    x = torch.frombuffer(bytearray(ch_h), dtype=torch.uint8).to(dev)
                    bits, w = _bloco(x, ultimo, min_len, max_len, janela,
                                     off_bits & 7, cadeia, preguicoso, motor,
                                     max_lazy, too_far, parsing, iteracoes, podar,
                                     matches=(s, l, d))
                blocos.append((bits, w.cpu()))
                off_bits += bits
                head += 1
                feito += len(ch_h)
                if progresso is not None:
                    progresso(feito, len(dados))

            if not lz77_cpu.disponivel():
                raise RuntimeError(
                    "parsing ótimo requer o LZ77 nativo de CPU: "
                    + str(lz77_cpu.motivo_indisponivel()))
            with ThreadPoolExecutor(max_workers=n_threads) as ex:
                for k, ch in enumerate(pedacos):
                    while len(pend) >= limite:
                        concluir_head()
                    if uso_cuda:
                        off, pairs, _m = lz77.pareto_cuda(
                            ch, min_len, max_len, jw, cadeia, too_far)
                        fut = ex.submit(lz77_cpu.dp_pareto_cpu, ch, off, pairs,
                                        min_len, max_len, iteracoes, podar)
                    elif parsing == "otimo":
                        fut = ex.submit(lz77_cpu.lz77_opt_cpu, ch, min_len,
                                        max_len, jw, cadeia, too_far, iteracoes,
                                        podar)
                    else:
                        fut = ex.submit(lz77_cpu.lz77_greedy_cpu, ch, min_len,
                                        max_len, jw, cadeia, preguicoso, max_lazy,
                                        too_far)
                    pend[k] = (fut, ch)
                    while head in pend and pend[head][0].done():
                        concluir_head()
                while pend:
                    concluir_head()
            return _juntar_blocos(blocos)
    for ci in range(n_chunks):
        ch = dados[ci * chunk_size : (ci + 1) * chunk_size]
        final = ci == n_chunks - 1
        if uso_cuda:
            bits, w = _bloco_nativo_dados(
                ch, final, min_len, max_len, janela, off_bits & 7, cadeia,
                preguicoso, max_lazy, too_far, parsing, iteracoes, podar)
        else:
            x = torch.frombuffer(bytearray(ch), dtype=torch.uint8).to(dev)
            bits, w = _bloco(x, final, min_len, max_len, janela,
                             off_bits & 7, cadeia, preguicoso, motor,
                             max_lazy, too_far, parsing, iteracoes, podar)
        blocos.append((bits, w.cpu()))
        off_bits += bits
        feito += len(ch)
        if progresso is not None:
            progresso(feito, len(dados))
    return _juntar_blocos(blocos)
