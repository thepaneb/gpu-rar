"""Etapas de compressão implementadas com primitivas tensorizadas.

O mesmo código roda em CPU e GPU (CUDA): cada função opera sobre
``torch.Tensor`` e respeita o dispositivo do tensor de entrada.  Assim a
comparação CPU x GPU no benchmark usa exatamente o mesmo algoritmo, sem
diferenças de implementação que contaminem o resultado.
"""

from __future__ import annotations

import heapq
import math

import torch

__all__ = [
    "rle_encode",
    "rle_decode",
    "bitpack_encode",
    "bitpack_decode",
    "delta_encode",
    "delta_decode",
    "zigzag_encode",
    "zigzag_decode",
    "shuffle_encode",
    "shuffle_decode",
    "bwt_encode",
    "bwt_decode",
    "mtf_encode",
    "mtf_decode",
    "mtf_decode_serial",
    "huffman_encode",
    "huffman_decode",
    "rans_encode",
    "rans_decode",
    "lz77_greedy",
    "lz77_encode",
    "lz77_decode",
]


# ---------------------------------------------------------------------------
# RLE - Run-Length Encoding
# ---------------------------------------------------------------------------
def rle_encode(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Codifica sequências de valores iguais: retorna (valores, comprimentos)."""
    n = x.numel()
    if n == 0:
        return x.clone(), torch.empty(0, dtype=torch.int64, device=x.device)
    change = torch.empty(n, dtype=torch.bool, device=x.device)
    change[0] = True
    change[1:] = x[1:] != x[:-1]
    starts = torch.nonzero(change, as_tuple=True)[0]
    values = x[starts]
    ends = torch.cat([starts[1:], starts.new_tensor([n])])
    lengths = ends - starts
    return values, lengths


def rle_decode(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reconstrói a sequência original a partir de (valores, comprimentos)."""
    lengths = lengths.to(torch.int64)
    if values.is_cuda and values.dtype == torch.uint8:
        # o backend CUDA do PyTorch não tem repeat_interleave para Byte
        return values.to(torch.int64).repeat_interleave(lengths).to(torch.uint8)
    return values.repeat_interleave(lengths)


# ---------------------------------------------------------------------------
# Bit-packing
# ---------------------------------------------------------------------------
_BITPACK_WIDTHS = (1, 2, 4, 8, 16)


def bitpack_encode(v: torch.Tensor, width: int) -> torch.Tensor:
    """Empacota ``32 // width`` valores de ``width`` bits em palavras de 32 bits."""
    if width not in _BITPACK_WIDTHS:
        raise ValueError(f"width deve ser um de {_BITPACK_WIDTHS}")
    k = 32 // width
    n = v.numel()
    pad = (-n) % k
    if pad:
        v = torch.cat([v, v.new_zeros(pad)])
    groups = v.to(torch.int64).view(-1, k)
    mask = (1 << width) - 1
    words = torch.zeros(groups.shape[0], dtype=torch.int64, device=v.device)
    for j in range(k):
        words |= (groups[:, j] & mask) << (j * width)
    return words.to(torch.int32)


def bitpack_decode(words: torch.Tensor, width: int, n: int) -> torch.Tensor:
    """Extrai ``n`` valores de ``width`` bits de palavras de 32 bits."""
    if width not in _BITPACK_WIDTHS:
        raise ValueError(f"width deve ser um de {_BITPACK_WIDTHS}")
    k = 32 // width
    w = words.to(torch.int64) & 0xFFFFFFFF
    mask = (1 << width) - 1
    out = torch.empty(w.numel() * k, dtype=torch.int64, device=words.device)
    for j in range(k):
        out[j::k] = (w >> (j * width)) & mask
    return out[:n]


# ---------------------------------------------------------------------------
# Delta + zigzag
# ---------------------------------------------------------------------------
def delta_encode(x: torch.Tensor) -> torch.Tensor:
    """Primeira diferença: d[0] = x[0], d[i] = x[i] - x[i-1]."""
    if x.numel() == 0:
        return x.clone()
    d = torch.empty_like(x)
    d[0] = x[0]
    d[1:] = x[1:] - x[:-1]
    return d


def delta_decode(d: torch.Tensor) -> torch.Tensor:
    """Inversa da diferença: soma cumulativa."""
    return torch.cumsum(d, 0)


def zigzag_encode(d: torch.Tensor) -> torch.Tensor:
    """Mapeia inteiros com sinal para não-negativos (0, -1, 1, -2, ... -> 0, 1, 2, 3)."""
    return torch.where(d >= 0, d << 1, ((-d) << 1) - 1)


def zigzag_decode(z: torch.Tensor) -> torch.Tensor:
    """Inversa do zigzag."""
    return torch.where((z & 1) == 0, z >> 1, -((z + 1) >> 1))


# ---------------------------------------------------------------------------
# Byte-shuffle (transpose de bytes por elemento)
# ---------------------------------------------------------------------------
def shuffle_encode(x: torch.Tensor, elem_size: int) -> torch.Tensor:
    """Agrupa o i-ésimo byte de cada elemento: [a0 b0 a1 b1 ...] -> [a0 a1 .. b0 b1 ..]."""
    return x.view(-1, elem_size).t().contiguous().view(-1)


def shuffle_decode(x: torch.Tensor, elem_size: int) -> torch.Tensor:
    """Inversa do byte-shuffle."""
    n = x.numel() // elem_size
    return x.view(elem_size, n).t().contiguous().view(-1)


# ---------------------------------------------------------------------------
# BWT - Burrows-Wheeler Transform
# ---------------------------------------------------------------------------
def _cyclic_order(s: torch.Tensor) -> torch.Tensor:
    """Ordem lexicográfica das rotações de ``s`` (prefix-doubling circular)."""
    n = s.numel()
    if n == 0:
        return s.new_empty(0)
    _, rank = torch.unique(s, return_inverse=True)
    rank = rank.to(torch.int64)
    idx = torch.arange(n, device=s.device)
    k = 1
    while k < n and int(rank.max()) < n - 1:
        second = rank[(idx + k) % n]
        # par (rank[i], rank[i+k mod n]) codificado como um único inteiro
        key = rank * (n + 1) + second
        order = torch.argsort(key, stable=True)
        sorted_key = key[order]
        diff = torch.ones(n, dtype=torch.bool, device=s.device)
        diff[1:] = sorted_key[1:] != sorted_key[:-1]
        new_rank = torch.empty(n, dtype=torch.int64, device=s.device)
        new_rank[order] = torch.cumsum(diff.to(torch.int64), 0) - 1
        rank = new_rank
        k *= 2
    return torch.argsort(rank, stable=True)


def bwt_encode(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """BWT com sentinela final único.

    Ordena as rotações da string terminada em sentinela (0, menor que todos
    os símbolos): isso garante que o mapeamento LF da inversa tenha um único
    ciclo.  Retorna (transformada, índice primário, offset) - o offset desfaz
    o deslocamento de alfabeto.
    """
    n = x.numel()
    if n == 0:
        return x.clone(), 0, 0
    v = x.to(torch.int64)
    offset = int(v.min()) - 1
    t = torch.cat([v - offset, v.new_tensor([0])])
    m = n + 1
    sa = _cyclic_order(t)
    bwt = t[(sa - 1) % m]
    primary = int(torch.nonzero(sa == 0, as_tuple=True)[0][0])
    return bwt, primary, offset


def bwt_decode(bwt: torch.Tensor, primary: int, offset: int = 0) -> torch.Tensor:
    """Inversa da BWT por list-ranking (pointer doubling), O(n log n) trabalho."""
    m = bwt.numel()
    if m == 0:
        return bwt.clone()
    # LF mapping: LF[i] = C[L[i]] + ocorrências de L[i] antes de i
    _, inv = torch.unique(bwt, return_inverse=True)
    inv = inv.to(torch.int64)
    counts = torch.bincount(inv)
    starts = torch.cumsum(counts, 0) - counts
    order = torch.argsort(inv, stable=True)
    occ_sorted = torch.arange(m, device=bwt.device) - starts[inv[order]]
    occ = torch.empty(m, dtype=torch.int64, device=bwt.device)
    occ[order] = occ_sorted
    lf = starts[inv] + occ

    # List ranking no ciclo do LF, quebrado no índice primário.
    nxt = torch.empty(m + 1, dtype=torch.int64, device=bwt.device)
    nxt[:m] = lf
    nxt[primary] = m  # sentinela
    nxt[m] = m
    dist = torch.ones(m + 1, dtype=torch.int64, device=bwt.device)
    dist[primary] = 0
    dist[m] = 0
    for _ in range(m.bit_length()):
        nxt2 = nxt[nxt]
        dist2 = dist + dist[nxt]
        nxt, dist = nxt2, dist2

    out = torch.empty(m, dtype=bwt.dtype, device=bwt.device)
    pos = (dist[:m] - 1) % m
    out[pos] = bwt
    return out[:-1] + offset  # remove o sentinela (sempre na última posição)


# ---------------------------------------------------------------------------
# rANS - Asymmetric Numeral Systems intercalado por blocos (lanes)
# ---------------------------------------------------------------------------
_RANS_L = 1 << 23  # limite inferior do estado


def _rans_modelo(counts: torch.Tensor, M: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normaliza frequências para somarem M; retorna (f, C, tabela de slots)."""
    cf = counts.to(torch.float64)
    total = cf.sum()
    f = torch.floor(cf * M / total).to(torch.int64)
    f = torch.where(counts > 0, f.clamp(min=1), torch.zeros_like(f))
    resto = torch.where(counts > 0, cf * M / total - f.to(torch.float64),
                       torch.full_like(cf, -1.0))
    dif = M - int(f.sum())
    if dif > 0:
        ordem = torch.argsort(resto, descending=True)
        f[ordem[:dif]] += 1
    while dif < 0:
        ordem = torch.argsort(torch.where(f > 1, resto, torch.full_like(resto, 2.0)))
        alvo = ordem[: -dif]
        f[alvo] -= torch.clamp(f[alvo] - 1, max=1)
        dif = M - int(f.sum())
    C = torch.cumsum(f, 0) - f
    tab_slot = torch.repeat_interleave(torch.arange(f.numel(), device=f.device), f)
    return f, C, tab_slot


def rans_encode(x: torch.Tensor, lanes: int = 4096):
    """Codifica com rANS intercalado: uma lane rANS por bloco contíguo.

    Retorna (stream, offs, cnt, estados, f, k, n): bytes compactados por lane,
    offsets, contagem por lane, estado final de cada lane, frequências
    normalizadas, bits do modelo e tamanho original.
    """
    device = x.device
    n = x.numel()
    xi = x.to(torch.int64)
    A = int(xi.max()) + 1 if n else 1
    k = max(10, (A - 1).bit_length() + 1)
    M = 1 << k
    if n == 0:
        f = torch.ones(1, dtype=torch.int64, device=device)
        est = torch.full((1,), _RANS_L, dtype=torch.int64, device=device)
        vaz = torch.empty(0, dtype=torch.uint8, device=device)
        zeros = torch.zeros(1, dtype=torch.int64, device=device)
        return vaz, zeros, zeros.clone(), est, f, k, 0
    counts = torch.bincount(xi, minlength=A)
    f, C, _ = _rans_modelo(counts, M)
    N = min(lanes, n)
    B = (n + N - 1) // N

    est = torch.full((N,), _RANS_L, dtype=torch.int64, device=device)
    emit = torch.zeros((B, N, 2), dtype=torch.int64, device=device)
    mask = torch.zeros((B, N, 2), dtype=torch.bool, device=device)
    idx_lanes = torch.arange(N, device=device)
    xmax_factor = (_RANS_L >> k) << 8
    for r in range(B):
        pos = idx_lanes * B + (B - 1 - r)
        val = pos < n
        s = xi[pos.clamp(max=n - 1)]
        fs = f[s]
        cs = C[s]
        xmax = xmax_factor * fs
        x = est
        for j in range(2):
            ativo = val & (x >= xmax)
            emit[r, :, j] = torch.where(ativo, x & 0xFF, torch.zeros_like(x))
            mask[r, :, j] = ativo
            x = torch.where(ativo, x >> 8, x)
        est = torch.where(val, ((x // fs) << k) + (x % fs) + cs, x)

    # compacta os bytes emitidos por lane (ordem de emissão preservada)
    ordem = emit.permute(1, 0, 2).reshape(N, -1)
    mordem = mask.permute(1, 0, 2).reshape(N, -1)
    cnt = mordem.sum(1)
    offs = torch.cumsum(cnt, 0) - cnt
    m64 = mordem.to(torch.int64)
    pos_local = torch.cumsum(m64, 1) - m64
    total = int(cnt.sum())
    stream = torch.zeros(total, dtype=torch.uint8, device=device)
    dest = (offs.unsqueeze(1) + pos_local)[mordem]
    stream[dest] = ordem[mordem].to(torch.uint8)
    return stream, offs, cnt, est, f, k, n


def rans_decode(
    stream: torch.Tensor,
    offs: torch.Tensor,
    cnt: torch.Tensor,
    estados: torch.Tensor,
    f: torch.Tensor,
    k: int,
    n: int,
) -> torch.Tensor:
    """Decodifica o rANS intercalado produzido por ``rans_encode``."""
    device = stream.device
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    M = 1 << k
    C = torch.cumsum(f, 0) - f
    tab_slot = torch.repeat_interleave(torch.arange(f.numel(), device=device), f)
    N = estados.numel()
    B = (n + N - 1) // N
    x = estados.clone()
    pos = offs + cnt  # um após o fim do segmento de cada lane
    seg = stream if stream.numel() else torch.zeros(1, dtype=torch.uint8, device=device)
    out = torch.empty(n, dtype=torch.int64, device=device)
    idx_lanes = torch.arange(N, device=device)
    for r in range(B):
        slot = x & (M - 1)
        s = tab_slot[slot]
        x = f[s] * (x >> k) + slot - C[s]
        for _ in range(2):
            ativo = x < _RANS_L
            b = torch.where(ativo, seg[(pos - 1).clamp(min=0, max=seg.numel() - 1)],
                            torch.zeros_like(x))
            x = torch.where(ativo, (x << 8) | b, x)
            pos = pos - ativo.to(torch.int64)
        p = idx_lanes * B + r
        val = p < n
        out[p[val]] = s[val]
    return out


# ---------------------------------------------------------------------------
# MTF - Move-to-Front (por blocos independentes)
# ---------------------------------------------------------------------------
def mtf_encode(x: torch.Tensor, block: int = 8192) -> torch.Tensor:
    """Move-to-front em blocos independentes de ``block`` símbolos.

    O rank de x[i] é o número de símbolos distintos cuja última ocorrência
    antes de i é mais recente que a última ocorrência de x[i] antes de i
    (ordem da lista = recência da última ocorrência). O estado por símbolo
    vem de um ``cummax`` sobre um one-hot [alfabeto, B] (layout [A, B] deixa
    o scan na dimensão contígua: ~6x mais rápido que [B, A] na GPU).
    """
    n = x.numel()
    if n == 0:
        return x.new_empty(0)
    alfabeto = int(x.max()) + 1
    out = torch.empty(n, dtype=torch.int64, device=x.device)
    simb = torch.arange(alfabeto, device=x.device).unsqueeze(1)
    for b0 in range(0, n, block):
        xb = x[b0 : b0 + block].to(torch.int64)
        B = xb.numel()
        idx = torch.arange(B, device=x.device)
        onehot = torch.zeros(alfabeto, B, dtype=torch.int64, device=x.device)
        onehot[xb, idx] = idx + 1  # posição + 1 da ocorrência
        ultima = torch.cummax(onehot, 1).values
        anterior = torch.zeros_like(ultima)
        anterior[:, 1:] = ultima[:, :-1]  # última ocorrência de cada símbolo antes de i
        meu = anterior[xb, idx]  # anterior do próprio x[i]
        # símbolos mais recentes que x[i]; para nunca vistos (empate em 0), a
        # ordem é a original (símbolo crescente)
        mais_recentes = (anterior > meu).sum(dim=0)
        desempate = ((anterior == meu) & (simb < xb)).sum(dim=0)
        out[b0 : b0 + B] = mais_recentes + desempate
    return out


def mtf_decode_serial(mtf: torch.Tensor, block: int = 8192) -> torch.Tensor:
    """Inversa sequencial do MTF (referência em blocos; a lista reinicia a cada bloco)."""
    n = mtf.numel()
    if n == 0:
        return mtf.new_empty(0)
    alfabeto = int(mtf.max()) + 1
    out = torch.empty(n, dtype=torch.int64, device=mtf.device)
    for b0 in range(0, n, block):
        mb = mtf[b0 : b0 + block]
        out[b0 : b0 + mb.numel()] = _mtf_decode_bloco(mb, alfabeto)
    return out


def _mtf_decode_bloco(mb: torch.Tensor, alfabeto: int) -> torch.Tensor:
    """Decodifica um bloco MTF (serial dentro do bloco, símbolos em Python)."""
    lista = list(range(alfabeto))
    saida = []
    for r in mb.tolist():
        s = lista[r]
        saida.append(s)
        if r:
            lista.pop(r)
            lista.insert(0, s)
    return torch.tensor(saida, dtype=torch.int64, device=mb.device)


def mtf_decode(mtf: torch.Tensor, block: int = 8192, chunk: int = 32) -> torch.Tensor:
    """Inversa paralela do MTF (Weißenberger & Schmidt, ICPP'24, adaptada).

    A lista reinicia a cada ``block`` símbolos (igual ao ``mtf_encode``). Cada
    ``chunk`` de ranks define uma permutação de posições (o efeito acumulado
    dos move-to-front do chunk, calculado em paralelo por chunk); um scan de
    permutações (Hillis-Steele) propaga o estado entre os chunks do bloco; os
    símbolos de saída saem de um gather. Só o prefixo da lista que pode ser
    acessado (``A = max(rank) + 1``) é simulado.
    """
    n = mtf.numel()
    device = mtf.device
    if n == 0:
        return mtf.new_empty(0)
    A = int(mtf.max()) + 1
    if block % chunk != 0:
        chunk = block  # caso patológico: um chunk por bloco (sem scan)
    n_sup = (n + block - 1) // block
    G = block // chunk
    T = n_sup * G
    total = T * chunk
    r = torch.zeros(total, dtype=torch.int64, device=device)
    r[:n] = mtf.to(torch.int64)
    r = r.view(T, chunk)
    dt = torch.int16 if A <= 256 else torch.int32

    # Pcur[t, p] = item (posição na lista de entrada do chunk) que está na posição p
    Pcur = torch.arange(A, dtype=dt, device=device).unsqueeze(0).expand(T, A).clone()
    pos_idx = torch.arange(A, dtype=dt, device=device).unsqueeze(0)  # [1, A]
    V = torch.empty((T, chunk), dtype=torch.int64, device=device)
    for j in range(chunk):
        rj = r[:, j]  # [T]
        v = Pcur.gather(1, rj.unsqueeze(1)).squeeze(1)  # [T] item na posição r
        V[:, j] = v
        shifted = torch.cat([Pcur[:, :1], Pcur[:, :-1]], dim=1)
        rj_dt = rj.to(dt).unsqueeze(1)
        Pcur = torch.where(pos_idx <= rj_dt,
                           torch.where(pos_idx == 0, v.unsqueeze(1), shifted), Pcur)

    # scan inclusivo de permutações por superbloco: compose(X, Y) = X[Y]
    C = Pcur.to(torch.int64).view(n_sup, G, A)
    step = 1
    while step < G:
        left = C[:, :-step]
        right = C[:, step:]
        C = torch.cat([C[:, :step], left.gather(2, right)], dim=1)
        step *= 2
    X = C.view(T, A)
    # X_b = identidade no início do superbloco; C[b-1] nos demais chunks
    ident = torch.arange(A, dtype=torch.int64, device=device).view(1, A).expand(T, A)
    Xs = torch.empty((T, A), dtype=torch.int64, device=device)
    Xs[0] = ident[0]
    Xs[1:] = X[:-1]
    reset = (torch.arange(T, device=device) % G == 0).unsqueeze(1)
    Xs = torch.where(reset, ident, Xs)
    out = Xs.gather(1, V)  # [T, chunk]
    return out.reshape(-1)[:n]


# ---------------------------------------------------------------------------
# Huffman (códigos canônicos; encode e decode paralelos com gap array)
# ---------------------------------------------------------------------------
_L_MAX = 16


def _huffman_lengths(counts: list[int], l_max: int = _L_MAX) -> list[int]:
    """Comprimentos de código de Huffman; reescala frequências se passar de l_max."""
    A = len(counts)
    freqs = list(counts)
    while True:
        heap = [(f, s) for s, f in enumerate(freqs) if f > 0]
        if not heap:
            return [0] * A
        if len(heap) == 1:
            lens = [0] * A
            lens[heap[0][1]] = 1
            return lens
        heapq.heapify(heap)
        parents: dict[int, int] = {}
        node = A
        while len(heap) > 1:
            f1, n1 = heapq.heappop(heap)
            f2, n2 = heapq.heappop(heap)
            parents[n1] = node
            parents[n2] = node
            heapq.heappush(heap, (f1 + f2, node))
            node += 1
        lens = [0] * A
        for s in range(A):
            if freqs[s] == 0:
                continue
            d, cur = 0, s
            while cur in parents:
                cur = parents[cur]
                d += 1
            lens[s] = d
        if max(lens) <= l_max:
            return lens
        if max(freqs) <= 1:
            # distribuição patológica (tipo Fibonacci): usa comprimento fixo
            k = (A - 1).bit_length()
            return [k if freqs[s] > 0 else 0 for s in range(A)]
        freqs = [max(1, f >> 1) if f else 0 for f in freqs]


def _canonical_codes(lengths: list[int]) -> list[int]:
    A = len(lengths)
    codes = [0] * A
    cur, prev = 0, 0
    for s in sorted(range(A), key=lambda s: (lengths[s], s)):
        l = lengths[s]
        if l == 0:
            continue
        cur <<= l - prev
        codes[s] = cur
        cur += 1
        prev = l
    return codes


def _rev_bits(c: int, l: int) -> int:
    """Inverte os ``l`` bits menos significativos de ``c``."""
    r = 0
    for _ in range(l):
        r = (r << 1) | (c & 1)
        c >>= 1
    return r


def _decode_table(lengths: list[int], codes: list[int], L: int) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    n = 1 << L
    tab_sym = np.zeros(n, dtype=np.int64)
    tab_len = np.zeros(n, dtype=np.int64)
    for s, l in enumerate(lengths):
        if l == 0:
            continue
        # o bitstream carrega o código MSB-first, mas a leitura é LSB-first:
        # o índice lido é o código com os bits invertidos + sufixo nos bits altos
        c = _rev_bits(codes[s], l)
        passo = 1 << l
        # preenche as 2^(L-l) posições c + k*passo de uma vez (vetorizado)
        tab_sym[c::passo] = s
        tab_len[c::passo] = l
    return torch.from_numpy(tab_sym), torch.from_numpy(tab_len)


def huffman_encode(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Codifica ``x`` com Huffman canônico.

    Retorna (words, gap, tab_sym, tab_len, n_bits): palavras de 32 bits,
    gap array (posição da primeira codeword que começa em cada palavra),
    tabela de decodificação e o total de bits.
    """
    device = x.device
    n = x.numel()
    if n == 0:
        vazio = torch.empty(0, dtype=torch.int64, device=device)
        return (
            vazio,
            vazio.clone(),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.ones(1, dtype=torch.int64, device=device),
            0,
        )
    A = int(x.max()) + 1
    counts = torch.bincount(x.to(torch.int64), minlength=A).tolist()
    lengths = _huffman_lengths(counts)
    codes = _canonical_codes(lengths)
    L = max(1, max(lengths))
    tab_sym, tab_len = _decode_table(lengths, codes, L)
    tab_sym = tab_sym.to(device)
    tab_len = tab_len.to(device)

    lens_t = torch.tensor(lengths, dtype=torch.int64, device=device)
    codes_t = torch.tensor(codes, dtype=torch.int64, device=device)
    xi = x.to(torch.int64)
    l = lens_t[xi]
    c = codes_t[xi]
    # o bitstream transmite cada código MSB-first: como a escrita em palavras é
    # LSB-first, escrevemos o código com os bits invertidos
    cr = torch.zeros_like(c)
    for k in range(_L_MAX):
        bit = (c >> k) & 1
        shift = (l - 1 - k).clamp(min=0)
        cr |= torch.where(k < l, bit << shift, torch.zeros_like(bit))
    c = cr
    bit_off = torch.cumsum(l, 0) - l
    n_bits = int(bit_off[-1] + l[-1])
    n_words = (n_bits + 31) // 32 + 2
    words = torch.zeros(n_words, dtype=torch.int64, device=device)
    w = bit_off >> 5
    sh = bit_off & 31
    words.index_add_(0, w, (c << sh) & 0xFFFFFFFF)
    words.index_add_(0, w + 1, c >> (32 - sh))
    # gap array: menor offset de codeword que começa em cada palavra
    raw = torch.full((n_words,), n_bits + 64, dtype=torch.int64, device=device)
    raw.scatter_reduce_(0, w, sh, reduce="amin")
    base = torch.arange(n_words, device=device) * 32
    abspos = base + raw
    filled = torch.cummin(abspos.flip(0), 0).values.flip(0)
    gap = torch.clamp(filled - base, max=32)
    return words, gap, tab_sym, tab_len, n_bits


def huffman_decode(
    words: torch.Tensor,
    gap: torch.Tensor,
    tab_sym: torch.Tensor,
    tab_len: torch.Tensor,
    n_bits: int,
) -> torch.Tensor:
    """Decodifica em paralelo: cada palavra de 32 bits é uma tarefa independente."""
    device = words.device
    if n_bits == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    L = int(math.log2(tab_sym.numel()))
    mask = (1 << L) - 1
    num_words = words.numel()
    idx = torch.arange(num_words, device=device)
    limite = idx * 32 + 32
    ini = idx * 32 + gap
    tem_inicio = ini < n_bits
    tem_inicio = tem_inicio & (gap < 32)  # gap == 32: nenhuma codeword começa aqui
    min_len = max(1, int(tab_len[tab_len > 0].min()))
    K = 32 // min_len + 2

    def ler(pp: torch.Tensor) -> torch.Tensor:
        w = (pp >> 5).clamp(max=num_words - 2)
        sh = pp & 31
        v = (words[w] >> sh) | (words[w + 1] << (32 - sh))
        return v & mask

    # passo 1: quantas codewords começam em cada palavra
    cont = torch.zeros(num_words, dtype=torch.int64, device=device)
    pp = ini.clone()
    ativo = tem_inicio.clone()
    for _ in range(K):
        l = tab_len[ler(pp)]
        cont += ativo.to(torch.int64)
        pp = pp + torch.where(ativo, l, torch.zeros_like(l))
        ativo = ativo & (pp < limite) & (pp < n_bits)
    starts = torch.cumsum(cont, 0) - cont
    total = int(cont.sum())

    # passo 2: decodifica e escreve na posição de saída
    out = torch.empty(total + 1, dtype=torch.int64, device=device)
    pp = ini.clone()
    pos = starts.clone()
    ativo = tem_inicio.clone()
    for _ in range(K):
        v = ler(pp)
        l = tab_len[v]
        out[torch.where(ativo, pos, total)] = tab_sym[v]
        pos = pos + ativo.to(torch.int64)
        pp = pp + torch.where(ativo, l, torch.zeros_like(l))
        ativo = ativo & (pp < limite) & (pp < n_bits)
    return out[:total]


# ---------------------------------------------------------------------------
# LZ77 (matching paralelo + seleção disjunta por cummax)
# ---------------------------------------------------------------------------
def _lz77_candidatos(
    x: torch.Tensor, min_len: int, max_len: int, janela: int, cadeia: int = 1,
    too_far: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hash de k-gramas -> até ``cadeia`` candidatos anteriores -> melhor match.

    Para cada posição testa as ``cadeia`` ocorrências anteriores mais próximas
    do mesmo hash (com k=3 o hash base-257 é injetivo: mesmo trigrama) e
    escolhe o match mais longo (empate: o mais próximo).  Retorna
    (pos, cand, leng) para as ``n - min_len + 1`` posições.
    """
    n = x.numel()
    xi = x.to(torch.int64)
    k = min_len
    m = n - k + 1
    dev = x.device
    pos = torch.arange(m, device=dev)
    h = torch.zeros(m, dtype=torch.int64, device=dev)
    for j in range(k):
        h = (h * 257 + xi[j : j + m]) & 0xFFFFFFFF
    ordem = torch.argsort(h, stable=True)
    hs = h[ordem]
    C = min(max(1, int(cadeia)), max(1, m - 1))
    cands = torch.full((C, m), -1, dtype=torch.int64, device=dev)
    for c in range(1, C + 1):
        vizinho = torch.full((m,), -1, dtype=torch.int64, device=dev)
        igual = hs[c:] == hs[: m - c]
        vizinho[c:] = torch.where(igual, ordem[: m - c],
                                  torch.full((m - c,), -1, dtype=torch.int64, device=dev))
        cand = torch.empty(m, dtype=torch.int64, device=dev)
        cand[ordem] = vizinho
        cands[c - 1] = cand
    # cands[c-1, i] = posição da c-ésima ocorrência anterior (mesmo hash) de i
    pos_b = pos.unsqueeze(0)
    valido = (cands >= 0) & (pos_b - cands <= janela)
    leng = torch.zeros((C, m), dtype=torch.int64, device=dev)
    ativo = valido
    cand_s = cands.clamp(min=0)
    for d in range(max_len):
        idx = pos_b + d
        dentro = idx < n
        ok_d = ativo & dentro & (xi[idx.clamp(max=n - 1)] == xi[(cand_s + d).clamp(max=n - 1)])
        leng += ok_d.to(torch.int64)
        ativo = ok_d
        if (d & 7) == 7 and not bool(ativo.any()):
            break
    # melhor por posição: maior comprimento; empate -> menor c (mais próximo)
    leng_best = leng.max(dim=0).values
    melhor_c = (leng == leng_best.unsqueeze(0)).to(torch.int32).argmax(dim=0)
    cand_best = cands.gather(0, melhor_c.unsqueeze(0)).squeeze(0)
    tem = leng_best > 0
    cand_best = torch.where(tem, cand_best, torch.full_like(cand_best, -1))
    leng_best = torch.where(tem, leng_best, torch.zeros_like(leng_best))
    if too_far > 0:
        # descarta match de comprimento minimo a distancia grande (como o zlib)
        curto = (leng_best == min_len) & ((pos - cand_best) > too_far)
        leng_best = torch.where(curto, torch.zeros_like(leng_best), leng_best)
        cand_best = torch.where(curto, torch.full_like(cand_best, -1), cand_best)
    return pos, cand_best, leng_best


def lz77_greedy(
    x: torch.Tensor, min_len: int = 3, max_len: int = 258, janela: int = 32768,
    cadeia: int = 1, preguicoso: bool = False, max_lazy: int = 0,
    too_far: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """LZ77 guloso (do início ao fim) selecionado em PARALELO por pointer jumping.

    Para cada posição candidata i, ``nxt[i]`` = primeiro candidato que começa
    em/depois do fim do match i. O conjunto aceito é a cadeia que parte do
    início: (1) expansão de alcance ``vis <- vis ∪ nxt(vis)`` dobra a cada
    rodada -> O(log n) rodadas marcam exatamente os nós da cadeia;
    (2) ranking por duplicação de ponteiros (como o BWT inverso) dá a posição
    de cada nó na cadeia. Retorna (starts, lengths, dists) em ordem.

    ``preguicoso`` (lazy matching, 1 byte, como o zlib): descarta o candidato
    em i se o match em i+1 for mais longo (lazy: emite literal em i e fica o
    de i+1) - é só um filtro de elegibilidade vetorizado, sem passo serial.
    ``max_lazy`` > 0 mantém o candidato sem comparar com i+1 quando seu
    comprimento já é >= max_lazy; ``too_far`` > 0 descarta matches de
    comprimento mínimo (min_len) com distância > too_far.
    """
    n = x.numel()
    k = min_len
    dev = x.device
    vazio = torch.empty(0, dtype=torch.int64, device=dev)
    if n < k + 1:
        return vazio, vazio.clone(), vazio.clone()
    pos, cand, leng = _lz77_candidatos(
        x, min_len, max_len, janela, cadeia, too_far=too_far)
    m = pos.numel()
    candi = leng >= min_len
    if preguicoso and m > 1:
        prox = torch.zeros_like(leng)
        prox[:-1] = leng[1:]
        if max_lazy > 0:
            candi = candi & ((leng >= max_lazy) | (leng >= prox))
        else:
            candi = candi & (leng >= prox)
    ends = torch.where(candi, pos + leng, torch.zeros_like(pos))
    INF = m
    # suf[p] = menor posição candidata >= p (sentinela INF = m)
    sc = torch.where(candi, pos, torch.full_like(pos, INF))
    suf = torch.flip(torch.cummin(torch.flip(sc, [0]), 0).values, [0])

    def nc(p: torch.Tensor) -> torch.Tensor:
        idx = p.clamp(max=m - 1)
        return torch.where(p < m, suf[idx], torch.full_like(p, INF))

    nxt = torch.full((m + 1,), INF, dtype=torch.int64, device=dev)
    nxt[:m] = nc(ends)
    nxt[INF] = INF
    head = int(nc(torch.zeros(1, dtype=torch.int64, device=dev))[0])
    if head >= m:
        return vazio, vazio.clone(), vazio.clone()
    rounds = m.bit_length() + 1
    # (1) alcance a partir do head: pow = f^(2^k); S_{k+1} = S_k ∪ pow(S_k)
    #     cobre distâncias [0..2^(k+1)-1] -> O(log n) rodadas
    vis = torch.zeros(m + 1, dtype=torch.bool, device=dev)
    vis[head] = True
    pow_ = nxt
    for _ in range(rounds):
        alvo = pow_[vis]
        alvo = alvo[alvo < m]
        if alvo.numel():
            vis[alvo] = True
        pow_ = pow_[pow_]
    vis = vis[:m]
    # (2) ranking da cadeia: dist[v] = nº de nós visitados de v até o fim
    jump = torch.empty(m + 1, dtype=torch.int64, device=dev)
    jump[:m] = torch.where(vis, nxt[:m], torch.full_like(nxt[:m], INF))
    jump[INF] = INF
    dist = torch.zeros(m + 1, dtype=torch.int64, device=dev)
    dist[:m] = vis.to(torch.int64)
    for _ in range(rounds):
        dist, jump = dist + dist[jump], jump[jump]
    chain_len = int(dist[head])
    vis_nodes = torch.nonzero(vis, as_tuple=True)[0]
    rank = chain_len - dist[vis_nodes]
    starts = torch.empty(chain_len, dtype=torch.int64, device=dev)
    starts[rank] = vis_nodes
    return starts, leng[starts], starts - cand[starts]


def lz77_encode(
    x: torch.Tensor, min_len: int = 4, max_len: int = 64, janela: int = 65535,
    cadeia: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Codifica LZ77 de forma paralela.

    1. Hash de k-gramas (``min_len``) e ordenação para achar até ``cadeia``
       candidatos anteriores (o melhor match é escolhido).
    2. Comprimento do match por rodadas vetorizadas de comparação.
    3. Seleção disjunta por ponto fixo: aceita matches que começam depois do
       fim máximo dos aceitos anteriores (iterado até estabilizar) - garante
       tokens sem sobreposição sem nenhum scan serial.

    Retorna (aceitos, offsets, comprimentos, literais): ``aceitos`` marca as
    posições que iniciaram um match e ``literais`` são os bytes não cobertos,
    em ordem.
    """
    n = x.numel()
    k = min_len
    if n < k + 1:
        vazio = torch.empty(0, dtype=torch.int64, device=x.device)
        return vazio, vazio.clone(), vazio.clone(), x.to(torch.int64).clone()
    pos, cand, leng = _lz77_candidatos(x, min_len, max_len, janela, cadeia)
    m = pos.numel()
    xi = x.to(torch.int64)

    candidato = leng >= min_len
    ends = torch.where(candidato, pos + leng, torch.zeros_like(pos))

    # Seleção disjunta por ponto fixo: aceitos = candidatos que começam após o
    # fim máximo dos aceitos anteriores. No ponto fixo o conjunto é disjunto
    # por construção (start[j] >= max end[i] para todo i < j aceito).
    zeros = torch.zeros_like(ends)
    aceitos = torch.zeros(m, dtype=torch.bool, device=x.device)
    for _ in range(48):
        cmax = torch.cummax(torch.where(aceitos, ends, zeros), 0).values
        desloc = torch.zeros_like(cmax)
        desloc[1:] = cmax[:-1]
        novos = candidato & (pos >= desloc)
        if torch.equal(novos, aceitos):
            break
        aceitos = novos
    # garante disjunção mesmo se o ponto fixo não tiver sido alcançado
    cmax = torch.cummax(torch.where(aceitos, ends, zeros), 0).values
    desloc = torch.zeros_like(cmax)
    desloc[1:] = cmax[:-1]
    aceitos &= pos >= desloc

    lens = torch.where(aceitos, leng, torch.ones_like(leng))
    offs = torch.where(aceitos, pos - cand, torch.zeros_like(pos))

    # bytes não cobertos por matches aceitos = literais
    cobertura = torch.zeros(n + 1, dtype=torch.int64, device=x.device)
    inicios = pos[aceitos]
    fins = inicios + lens[aceitos]
    cobertura.index_add_(0, inicios, torch.ones_like(inicios))
    cobertura.index_add_(0, fins, -torch.ones_like(fins))
    coberto = torch.cumsum(cobertura, 0)[:n] > 0
    literais = xi[~coberto]
    return aceitos, offs, lens, literais


def lz77_decode(
    aceito: torch.Tensor,
    offs: torch.Tensor,
    lens: torch.Tensor,
    literais: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Decodifica LZ77 (referência sequencial; aceita matches com overlap)."""
    device = aceito.device
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    inicios = torch.nonzero(aceito, as_tuple=True)[0].tolist()
    offs_l = offs[aceito].tolist()
    lens_l = lens[aceito].tolist()
    lit_l = literais.tolist()
    out = [0] * n
    it_m = it_l = 0
    i = 0
    while i < n:
        if it_m < len(inicios) and inicios[it_m] == i:
            off, l = offs_l[it_m], lens_l[it_m]
            for j in range(l):
                out[i + j] = out[i - off + j]
            i += l
            it_m += 1
        else:
            out[i] = lit_l[it_l]
            it_l += 1
            i += 1
    return torch.tensor(out, dtype=torch.int64, device=device)
