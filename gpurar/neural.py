"""Experimento: compressão sem perda com preditor neural + codificador aritmético.

Ideia:
- Um modelo pequeno prevê P(byte | contexto) para cada posição.
- Um codificador aritmético (range coding) codifica o byte real usando essa
  distribuição.
- A descompressão roda o MESMO modelo, na MESMA ordem, com os MESMOS pesos
  iniciais e atualizações, recuperando os bytes bit a bit.

Modos:
- "static": pesos fixos por seed (demonstra o pipeline; compressão limitada).
- "adaptive": atualiza pesos online após cada byte (aprende o arquivo; lento,
  mas é o modelo neural de compressão sem perda de verdade).

Formato do stream (NEUR1):
  magic(5) ver(1) modo(1) flags(1) ctx(1) hidden(1) seed(u32) nbytes(u64) payload
"""
from __future__ import annotations

import math
import os
import struct
from pathlib import Path
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC = b"NEUR1"
VER = 6
VER_COMPAT = {5, 6}
MAGIC_C = b"NEU1C\0"
VER_C = 1
MODE_STATIC = 0
MODE_ADAPTIVE = 1

# Variantes de modelo por necessidade (medidas no benchmark de 2 KB / 1 KB, mix=True).
# "equilibrado" é o default; as demais são opt-in.
VARIANTES = {
    "equilibrado": {"ctx": 16, "hidden": 64},
    "texto": {"ctx": 64, "hidden": 128},
    "log": {"ctx": 32, "hidden": 64},
    "rapido": {"ctx": 8, "hidden": 32},
}


def resolver_variante(nome: str) -> dict:
    chave = str(nome).lower()
    if chave not in VARIANTES:
        raise ValueError(f"variante neural desconhecida: {nome} (opções: {', '.join(VARIANTES)})")
    return dict(VARIANTES[chave])


class _ByteMLP(nn.Module):
    def __init__(self, ctx: int, hidden: int, vocab: int = 256):
        super().__init__()
        self.ctx = ctx
        self.vocab = vocab
        emb_dim = 24
        self.emb = nn.Parameter(torch.empty(vocab, emb_dim))
        self.w1 = nn.Parameter(torch.empty(hidden, ctx * emb_dim))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.w2 = nn.Parameter(torch.empty(hidden, hidden))
        self.b2 = nn.Parameter(torch.zeros(hidden))
        self.w3 = nn.Parameter(torch.empty(vocab, hidden))
        self.b3 = nn.Parameter(torch.zeros(vocab))
        nn.init.normal_(self.emb, std=0.02)
        nn.init.xavier_uniform_(self.w1)
        nn.init.xavier_uniform_(self.w2)
        nn.init.zeros_(self.w3)

    def forward_with_cache(self, context: torch.Tensor):
        # context: [ctx] long
        emb = self.emb[context]              # [ctx, D]
        x0 = emb.reshape(-1)                 # [ctx*D]
        z1 = self.w1 @ x0 + self.b1          # [H]
        h1 = torch.tanh(z1)
        z2 = self.w2 @ h1 + self.b2          # [H]
        h2 = torch.tanh(z2)
        x1 = h1 + h2
        logits = self.w3 @ x1 + self.b3      # [V]
        return logits, (context, x0, z1, h1, z2, h2, x1)

    def logits_only(self, context: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_cache(context)
        return logits


def _init_model(ctx: int, hidden: int, seed: int, device: torch.device) -> _ByteMLP:
    torch.manual_seed(seed)
    model = _ByteMLP(ctx=ctx, hidden=hidden).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class _AdamManual:
    def __init__(self, params, lr=0.01, betas=(0.9, 0.99), eps=1e-5):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def step(self, grads):
        self.t += 1
        b1t = 1.0 - (self.b1 ** self.t)
        b2t = 1.0 - (self.b2 ** self.t)
        lr = self.lr
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if g is None:
                continue
            self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
            self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            mhat = self.m[i] / b1t
            vhat = self.v[i] / b2t
            p.addcdiv_(mhat, vhat.sqrt().add_(self.eps), value=-lr)


def _norm_probs(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(min=1e-6)
    return x / x.sum()


def _probs_from_logits(logits: torch.Tensor) -> list[int]:
    SCALE = 1 << 12
    with torch.no_grad():
        p = _norm_probs(F.softmax((logits.float() / 0.9), dim=-1))
        freq = torch.floor(p * (SCALE - 256)).to(torch.int64) + 1
        s = int(freq.sum().item())
        diff = SCALE - s
        if diff != 0:
            idx = int(torch.argmax(freq).item())
            freq[idx] += diff
        if int(freq.min().item()) <= 0:
            freq = torch.clamp(freq, min=1)
            s = int(freq.sum().item())
            freq[int(torch.argmax(freq).item())] += (SCALE - s)
        return [int(x) for x in freq.tolist()]


def _apm_aplicar(p: torch.Tensor, val: float, imax: int) -> torch.Tensor:
    # Redistribui a massa: topo = val, restante proporcional ao resto.
    resto = p.clone()
    resto[imax] = 0.0
    soma_resto = float(resto.sum().item())
    if soma_resto > 0:
        q = resto * ((1.0 - val) / soma_resto)
    else:
        q = torch.full((256,), (1.0 - val) / 255.0)
    q[imax] = val
    return _norm_probs(q)


def _probs_mix(neural_logits: torch.Tensor, tables, prev1: int, prev2: int, mw_table: torch.Tensor,
               t_table: torch.Tensor, t2_table: torch.Tensor) -> tuple[list[int], list[torch.Tensor], int, bool, int, int, int, int]:
    # Mixer contextual seguro: neural base; match só entra quando há hit.
    SCALE = 1 << 12
    with torch.no_grad():
        p_nn = _norm_probs(F.softmax((neural_logits.float() / 0.9), dim=-1))
        o0, o1, o2, o3, prev3, match_tbl = tables
        p0 = _norm_probs(torch.tensor(o0, dtype=torch.float32))
        p1 = _norm_probs(torch.tensor(o1[prev1], dtype=torch.float32))
        h2 = ((prev2 * 131542391) ^ (prev1 * 2654435761)) & 1023
        p2 = _norm_probs(torch.tensor(o2[h2], dtype=torch.float32))
        h3 = ((prev3 * 2246822519) ^ (prev2 * 3266489917) ^ (prev1 * 668265263)) & 4095
        p3 = _norm_probs(torch.tensor(o3[h3], dtype=torch.float32))
        key = (prev3, prev2, prev1)
        entry = match_tbl.get(key)
        match_hit = entry is not None
        if match_hit:
            pred, run = entry
            conf4 = min(0.95, 0.62 + 0.08 * run)  # mais confiante quando o match vem acertando
            p4 = torch.full((256,), 1.0 / 4096.0)
            p4[pred] = conf4
            p4 = _norm_probs(p4)
        else:
            p4 = torch.full((256,), 1.0 / 256.0)
        experts = [p_nn, p0, p1, p2, p3, p4]
        ctx_id = ((prev1 * 131) ^ (prev2 * 137) ^ (h3 & 255)) & 15
        if match_hit:
            ctx_id |= 16  # pesos separados quando o match acerta o contexto
        if float(p_nn.max().item()) > 0.5:
            ctx_id |= 32  # separa quando o neural já está confiante
        mw = mw_table[ctx_id].clone()
        conf = float(p_nn.max().item())
        mw[0] = mw[0] + 1.0 + 4.0 * conf
        if not match_hit:
            mw[5] = -20.0
        w = torch.softmax(mw, dim=0)
        p = torch.zeros(256)
        for i, ex in enumerate(experts):
            p += w[i] * ex
        p = _norm_probs(p)
        # SSE/APM (2 estagios): calibra a prob do simbolo mais provavel
        pmax, imax = torch.max(p, dim=0)
        imax_i = int(imax.item())
        sse_b = min(15, int(float(pmax.item()) * 16))
        sse_c = 1 if match_hit else 0
        val = float(t_table[sse_c, sse_b].clamp(1e-4, 1.0 - 1e-4).item())
        q = _apm_aplicar(p, val, imax_i)
        sse_b2 = min(15, int(float(q[imax_i].item()) * 16))
        val2 = float(t2_table[h2 & 15, sse_b2].clamp(1e-4, 1.0 - 1e-4).item())
        q = _apm_aplicar(q, val2, imax_i)
        freq = torch.floor(q * (SCALE - 256)).to(torch.int64) + 1
        s = int(freq.sum().item())
        diff = SCALE - s
        if diff != 0:
            idx = int(torch.argmax(freq).item())
            freq[idx] += diff
        if int(freq.min().item()) <= 0:
            freq = torch.clamp(freq, min=1)
            s = int(freq.sum().item())
            freq[int(torch.argmax(freq).item())] += (SCALE - s)
        return [int(x) for x in freq.tolist()], experts, ctx_id, match_hit, sse_c, sse_b, sse_b2, imax_i


def _update_mixer(mw_table: torch.Tensor, ctx_id: int, experts: list[torch.Tensor], sym: int, match_hit: bool,
                  sse_c: int, sse_b: int, sse_b2: int, imax: int, t_table: torch.Tensor,
                  t2_table: torch.Tensor, prev1: int, prev2: int, lr: float = 0.02) -> None:
    # gradiente de -log(sum w_i p_i(sym)) usando os mesmos pesos mascarados.
    with torch.no_grad():
        ps = torch.tensor([float(e[sym].item()) for e in experts], dtype=torch.float32)
        mw = mw_table[ctx_id].clone()
        conf = float(ps[0].item())
        mw[0] = mw[0] + 1.0 + 4.0 * conf
        if not match_hit:
            mw[5] = -20.0
        w = torch.softmax(mw, dim=0)
        mixv = float((w * ps).sum().item())
        grad = w - (w * ps) / max(mixv, 1e-12)
        if not match_hit:
            grad[5] = 0.0
        mw_table[ctx_id].sub_(grad, alpha=lr)
        # SSE/APM: media movel da acuracia do simbolo mais provavel (2 estagios)
        acerto = 1.0 if sym == imax else 0.0
        atual = float(t_table[sse_c, sse_b].item())
        t_table[sse_c, sse_b] = min(1.0 - 1e-4, max(1e-4, atual + 0.05 * (acerto - atual)))
        ctx2 = ((prev2 * 131542391) ^ (prev1 * 2654435761)) & 15
        atual2 = float(t2_table[ctx2, sse_b2].item())
        t2_table[ctx2, sse_b2] = min(1.0 - 1e-4, max(1e-4, atual2 + 0.05 * (acerto - atual2)))


class _RangeEncoder:
    # Arithmetic/range coder 32-bit (E1/E2/E3), deterministico.
    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.pending_bits = 0
        self.out = bytearray()

    def _output_bit(self, bit: int) -> None:
        self.out.append(bit)
        pb = 1 - bit
        for _ in range(self.pending_bits):
            self.out.append(pb)
        self.pending_bits = 0

    def encode_symbol(self, freq: list[int], sym: int) -> None:
        total = sum(freq)
        cum_lo = 0
        for i in range(sym):
            cum_lo += freq[i]
        cum_hi = cum_lo + freq[sym]
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cum_hi // total) - 1
        self.low = self.low + (rng * cum_lo // total)
        while True:
            if self.high < 0x80000000:
                self._output_bit(0)
            elif self.low >= 0x80000000:
                self._output_bit(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.pending_bits += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF

    def finish(self) -> bytes:
        self.pending_bits += 1
        if self.low < 0x40000000:
            self._output_bit(0)
        else:
            self._output_bit(1)
        out = bytearray()
        byte = 0
        nbits = 0
        for bit in self.out:
            byte = (byte << 1) | (bit & 1)
            nbits += 1
            if nbits == 8:
                out.append(byte)
                byte = 0
                nbits = 0
        if nbits:
            out.append(byte << (8 - nbits))
        return bytes(out)


class _RangeDecoder:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.low = 0
        self.high = 0xFFFFFFFF
        self.code = 0
        self._bitbuf = 0
        self._bitcount = 0
        for _ in range(32):
            self.code = ((self.code << 1) | self._read_bit()) & 0xFFFFFFFF

    def _read_bit(self) -> int:
        if self._bitcount == 0:
            if self.pos < len(self.data):
                self._bitbuf = self.data[self.pos]
                self.pos += 1
            else:
                self._bitbuf = 0
            self._bitcount = 8
        self._bitcount -= 1
        return (self._bitbuf >> self._bitcount) & 1

    def decode_symbol(self, freq: list[int]) -> int:
        total = sum(freq)
        rng = self.high - self.low + 1
        offset = ((self.code - self.low + 1) * total - 1) // rng
        cum = 0
        sym = len(freq) - 1
        for i, f in enumerate(freq):
            if cum + f > offset:
                sym = i
                break
            cum += f
        cum_lo = cum
        cum_hi = cum_lo + freq[sym]
        self.high = self.low + (rng * cum_hi // total) - 1
        self.low = self.low + (rng * cum_lo // total)
        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.code -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.code -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.code = ((self.code << 1) | self._read_bit()) & 0xFFFFFFFF
        return sym


@dataclass
class NeuralResult:
    data: bytes
    mode: str
    nbytes: int
    payload_bytes: int
    ctx: int
    hidden: int
    seed: int
    mix: bool = True


def _mode_id(mode: str) -> int:
    if mode == "static":
        return MODE_STATIC
    if mode == "adaptive":
        return MODE_ADAPTIVE
    raise ValueError("modo deve ser 'static' ou 'adaptive'")


def _mode_name(mode_id: int) -> str:
    if mode_id == MODE_STATIC:
        return "static"
    if mode_id == MODE_ADAPTIVE:
        return "adaptive"
    raise ValueError(f"modo desconhecido: {mode_id}")


def _train_step(model: _ByteMLP, opt: _AdamManual, logits: torch.Tensor, cache, target: int) -> None:
    ctx_ids, x0, _z1, h1, _z2, h2, x1 = cache
    # grad logits (cross entropy)
    g = torch.softmax(logits.detach(), dim=0)
    g[target] -= 1.0
    # fc3
    g_w3 = g.unsqueeze(1) * x1.unsqueeze(0)
    g_b3 = g
    g_x1 = model.w3.t() @ g
    # residual
    g_h1 = g_x1.clone()
    g_h2 = g_x1
    # fc2
    g_z2 = g_h2 * (1.0 - h2 * h2)
    g_w2 = g_z2.unsqueeze(1) * h1.unsqueeze(0)
    g_b2 = g_z2
    g_h1 = g_h1 + (model.w2.t() @ g_z2)
    # fc1
    g_z1 = g_h1 * (1.0 - h1 * h1)
    g_w1 = g_z1.unsqueeze(1) * x0.unsqueeze(0)
    g_b1 = g_z1
    g_x0 = model.w1.t() @ g_z1
    # emb
    g_emb = torch.zeros_like(model.emb)
    g_rows = g_x0.reshape(ctx_ids.shape[0], -1)
    g_emb.index_add_(0, ctx_ids, g_rows)
    grads = [g_emb, g_w1, g_b1, g_w2, g_b2, g_w3, g_b3]
    # clip global norm
    total = torch.sqrt(sum((x * x).sum() for x in grads))
    if total > 1.0:
        s = 1.0 / total
        grads = [x * s for x in grads]
    opt.step(grads)


def compress_neural(data: bytes, mode: str = "adaptive", ctx: int = 16,
                    hidden: int = 64, seed: int = 1337,
                    lr: float = 0.01, mix: bool = True, steps: int = 1,
                    progresso=None) -> bytes:
    mode = str(mode).lower()
    mode_id = _mode_id(mode)
    if not (1 <= ctx <= 64):
        raise ValueError("ctx deve estar entre 1 e 64")
    if not (8 <= hidden <= 512):
        raise ValueError("hidden deve estar entre 8 e 512")
    if not (1 <= steps <= 4):
        raise ValueError("steps deve estar entre 1 e 4")
    device = torch.device("cpu")
    model = _init_model(ctx, hidden, seed, device)
    opt = _AdamManual(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-5) if mode == "adaptive" else None
    enc = _RangeEncoder()
    ctx_buf = [0] * ctx
    o0 = [1] * 256
    o1 = [[1] * 256 for _ in range(256)]
    o2 = [[1] * 256 for _ in range(1024)]
    o3 = [[1] * 256 for _ in range(4096)]
    match_tbl = {}
    prev1 = 0; prev2 = 0; prev3 = 0
    mw_table = torch.zeros((64, 6), dtype=torch.float32)  # [ctx_bucket, experts]
    t_table = torch.zeros((2, 16), dtype=torch.float32)  # SSE/APM 1: match x bucket
    t2_table = torch.zeros((16, 16), dtype=torch.float32)  # SSE/APM 2: contexto ordem-2 (hash)
    for _b in range(16):
        t_table[:, _b] = (_b + 0.5) / 16.0
        t2_table[:, _b] = (_b + 0.5) / 16.0
    n = len(data)
    for i, byte in enumerate(data):
        ctx_t = torch.tensor(ctx_buf, dtype=torch.long, device=device)
        tables = (o0, o1, o2, o3, prev3, match_tbl)
        if mode == "adaptive":
            logits, _cache = model.forward_with_cache(ctx_t)
            if mix:
                freq, experts, ctx_id, match_hit, sse_c, sse_b, sse_b2, imax = _probs_mix(
                    logits, tables, prev1, prev2, mw_table, t_table, t2_table)
                enc.encode_symbol(freq, byte)
                _update_mixer(mw_table, ctx_id, experts, byte, match_hit, sse_c, sse_b, sse_b2, imax,
                              t_table, t2_table, prev1, prev2)
            else:
                freq = _probs_from_logits(logits)
                enc.encode_symbol(freq, byte)
            opt.lr = lr * (0.7 + 0.3 * max(0.0, 1.0 - i / max(1, len(data) - 1)))
            _train_step(model, opt, logits, _cache, byte)
            for _extra in range(steps - 1):
                logits_x, _cache_x = model.forward_with_cache(ctx_t)
                _train_step(model, opt, logits_x, _cache_x, byte)
        else:
            with torch.inference_mode():
                logits = model.logits_only(ctx_t)
            if mix:
                freq, experts, ctx_id, match_hit, sse_c, sse_b, sse_b2, imax = _probs_mix(
                    logits, tables, prev1, prev2, mw_table, t_table, t2_table)
                enc.encode_symbol(freq, byte)
                _update_mixer(mw_table, ctx_id, experts, byte, match_hit, sse_c, sse_b, sse_b2, imax,
                              t_table, t2_table, prev1, prev2)
            else:
                freq = _probs_from_logits(logits)
                enc.encode_symbol(freq, byte)
        if mix:
            o0[byte] += 1
            o1[prev1][byte] += 1
            h2 = ((prev2 * 131542391) ^ (prev1 * 2654435761)) & 1023
            o2[h2][byte] += 1
            h3 = ((prev3 * 2246822519) ^ (prev2 * 3266489917) ^ (prev1 * 668265263)) & 4095
            o3[h3][byte] += 1
            _mkey = (prev3, prev2, prev1)
            _ment = match_tbl.get(_mkey)
            if _ment is not None:
                _pred, _run = _ment
                match_tbl[_mkey] = (_pred, _run + 1 if _pred == byte else 0)
            else:
                match_tbl[_mkey] = (byte, 0)
            prev3, prev2, prev1 = prev2, prev1, byte
        ctx_buf = ctx_buf[1:] + [byte]
        if progresso is not None and (i % 1024 == 0 or i == n - 1):
            progresso(i + 1, n)
    payload = enc.finish()
    flags = (1 if mix else 0) | ((steps - 1) << 4)  # bits 0 = mix; bits 4-5 = steps-1
    header = struct.pack("<5sBBBBBIQ", MAGIC, VER, mode_id, flags, ctx, hidden, seed & 0xFFFFFFFF, n)
    return header + payload


def decompress_neural(blob: bytes, limite: int = 64 * 1024 * 1024,
                      lr: float = 0.01, progresso=None) -> NeuralResult:
    hdr_size = struct.calcsize("<5sBBBBBIQ")
    if len(blob) < hdr_size:
        raise ValueError("NEUR1: stream truncado")
    magic, ver, mode_id, flags, ctx, hidden, seed, nbytes = struct.unpack("<5sBBBBBIQ", blob[:hdr_size])
    mix = bool(flags & 1)
    steps = ((flags >> 4) & 3) + 1
    if magic != MAGIC:
        raise ValueError("NEUR1: magic inválido")
    if ver not in VER_COMPAT:
        raise ValueError(f"NEUR1: versão não suportada ({ver})")
    mode = _mode_name(mode_id)
    if nbytes > limite:
        raise ValueError(f"NEUR1: saída declarada excede limite ({nbytes} > {limite})")
    device = torch.device("cpu")
    model = _init_model(ctx, hidden, seed, device)
    opt = _AdamManual(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-5) if mode == "adaptive" else None
    dec = _RangeDecoder(blob[hdr_size:])
    ctx_buf = [0] * ctx
    o0 = [1] * 256
    o1 = [[1] * 256 for _ in range(256)]
    o2 = [[1] * 256 for _ in range(1024)]
    o3 = [[1] * 256 for _ in range(4096)]
    match_tbl = {}
    prev1 = 0; prev2 = 0; prev3 = 0
    mw_table = torch.zeros((64, 6), dtype=torch.float32)
    t_table = torch.zeros((2, 16), dtype=torch.float32)  # SSE/APM 1: match x bucket
    t2_table = torch.zeros((256, 16), dtype=torch.float32)  # SSE/APM 2: contexto ordem-1
    for _b in range(16):
        t_table[:, _b] = (_b + 0.5) / 16.0
        t2_table[:, _b] = (_b + 0.5) / 16.0
    out = bytearray()
    for i in range(nbytes):
        ctx_t = torch.tensor(ctx_buf, dtype=torch.long, device=device)
        tables = (o0, o1, o2, o3, prev3, match_tbl)
        if mode == "adaptive":
            logits, _cache = model.forward_with_cache(ctx_t)
            if mix:
                freq, experts, ctx_id, match_hit, sse_c, sse_b, sse_b2, imax = _probs_mix(
                    logits, tables, prev1, prev2, mw_table, t_table, t2_table)
                sym = dec.decode_symbol(freq)
                out.append(sym)
                _update_mixer(mw_table, ctx_id, experts, sym, match_hit, sse_c, sse_b, sse_b2, imax,
                              t_table, t2_table, prev1, prev2)
            else:
                freq = _probs_from_logits(logits)
                sym = dec.decode_symbol(freq)
                out.append(sym)
            opt.lr = lr * (0.7 + 0.3 * max(0.0, 1.0 - i / max(1, nbytes - 1)))
            _train_step(model, opt, logits, _cache, sym)
            for _extra in range(steps - 1):
                logits_x, _cache_x = model.forward_with_cache(ctx_t)
                _train_step(model, opt, logits_x, _cache_x, sym)
        else:
            with torch.inference_mode():
                logits = model.logits_only(ctx_t)
            if mix:
                freq, experts, ctx_id, match_hit, sse_c, sse_b, sse_b2, imax = _probs_mix(
                    logits, tables, prev1, prev2, mw_table, t_table, t2_table)
                sym = dec.decode_symbol(freq)
                out.append(sym)
                _update_mixer(mw_table, ctx_id, experts, sym, match_hit, sse_c, sse_b, sse_b2, imax,
                              t_table, t2_table, prev1, prev2)
            else:
                freq = _probs_from_logits(logits)
                sym = dec.decode_symbol(freq)
                out.append(sym)
        if mix:
            o0[sym] += 1
            o1[prev1][sym] += 1
            h2 = ((prev2 * 131542391) ^ (prev1 * 2654435761)) & 1023
            o2[h2][sym] += 1
            h3 = ((prev3 * 2246822519) ^ (prev2 * 3266489917) ^ (prev1 * 668265263)) & 4095
            o3[h3][sym] += 1
            _mkey = (prev3, prev2, prev1)
            _ment = match_tbl.get(_mkey)
            if _ment is not None:
                _pred, _run = _ment
                match_tbl[_mkey] = (_pred, _run + 1 if _pred == sym else 0)
            else:
                match_tbl[_mkey] = (sym, 0)
            prev3, prev2, prev1 = prev2, prev1, sym
        ctx_buf = ctx_buf[1:] + [sym]
        if progresso is not None and (i % 1024 == 0 or i == nbytes - 1):
            progresso(i + 1, nbytes)
    return NeuralResult(data=bytes(out), mode=mode, nbytes=nbytes,
                        payload_bytes=len(blob) - hdr_size, ctx=ctx, hidden=hidden, seed=seed, mix=mix)


def _neural1c_exe() -> Path:
    raiz = Path(__file__).resolve().parents[1]
    exe = raiz / 'native' / ('neural1c.exe' if os.name == 'nt' else 'neural1c')
    if not exe.exists():
        raise FileNotFoundError(f'binário NEU1C não encontrado: {exe}')
    return exe


def compress_neural_c(data: bytes, mode: str = 'adaptive', ctx: int = 16, hidden: int = 64,
                      seed: int = 1337) -> bytes:
    import subprocess, tempfile
    exe = _neural1c_exe()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / 'in.bin'
        outp = td / 'out.neu1c'
        inp.write_bytes(data)
        r = subprocess.run([str(exe), 'compress', str(inp), str(outp), mode, str(ctx), str(hidden), str(seed)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'neural1c compress falhou: {r.stderr.strip() or r.stdout.strip()}')
        return outp.read_bytes()


def decompress_neural_c(blob: bytes) -> bytes:
    import subprocess, tempfile
    exe = _neural1c_exe()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / 'in.neu1c'
        outp = td / 'out.bin'
        inp.write_bytes(blob)
        r = subprocess.run([str(exe), 'decompress', str(inp), str(outp)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f'neural1c decompress falhou: {r.stderr.strip() or r.stdout.strip()}')
        return outp.read_bytes()


def is_neural_c_blob(blob: bytes) -> bool:
    return len(blob) >= len(MAGIC_C) and blob[:len(MAGIC_C)] == MAGIC_C

