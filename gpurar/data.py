"""Geradores determinísticos de datasets sintéticos para o benchmark."""

from __future__ import annotations

import random

import torch

__all__ = ["DATASETS", "texto", "logs", "json_records", "dna", "floats_f32", "aleatorio"]


def _to_bytes(s: str, n: int) -> torch.Tensor:
    b = s.encode("latin-1", errors="ignore")[:n]
    return torch.tensor(list(b), dtype=torch.uint8)


def texto(n: int, seed: int = 0) -> torch.Tensor:
    """Texto em inglês sintético (vocabulário pequeno, pontuação, quebras)."""
    rng = random.Random(seed)
    vocab = (
        "the quick brown fox jumps over lazy dog compression gpu parallel data "
        "algorithm kernel memory throughput benchmark tensor cuda block stream "
        "lossless entropy huffman burrows wheeler transform pipeline buffer "
        "cache latency bandwidth efficient fast slow random repeat pattern"
    ).split()
    parts: list[str] = []
    total = 0
    linha = 0
    while total < n:
        w = rng.choice(vocab)
        if rng.random() < 0.08:
            w = w.capitalize() + "."
        parts.append(w)
        total += len(w) + 1
        linha += len(w) + 1
        if linha > 76:
            parts.append("\n")
            total += 1
            linha = 0
    return _to_bytes(" ".join(parts), n)


def logs(n: int, seed: int = 0) -> torch.Tensor:
    """Linhas de log com timestamp, nível e worker variando."""
    rng = random.Random(seed)
    msgs = [
        "request completed status=200 path=/api/v1/items",
        "cache miss key=user:{} fallback=database",
        "database query took {}ms rows={}",
        "worker heartbeat queue_depth={}",
        "connection reset by peer, retrying in {}ms",
        "compression ratio={:.2f} bytes_in={} bytes_out={}",
    ]
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR", "DEBUG"]
    parts: list[str] = []
    total = 0
    ts = 1_700_000_000
    while total < n:
        ts += rng.randint(1, 5)
        msg = rng.choice(msgs).format(rng.randint(1, 999), rng.randint(1, 50), rng.random())
        line = (
            f"2026-12-19T{ts % 86400 // 3600:02d}:{ts % 3600 // 60:02d}:{ts % 60:02d}Z "
            f"{rng.choice(levels)} [worker-{rng.randint(0, 15)}] {msg}\n"
        )
        parts.append(line)
        total += len(line)
    return _to_bytes("".join(parts), n)


def json_records(n: int, seed: int = 0) -> torch.Tensor:
    """Registros JSON repetitivos (típico de APIs / data lakes)."""
    rng = random.Random(seed)
    acoes = ["view", "click", "purchase", "login", "logout", "share"]
    parts: list[str] = []
    total = 0
    i = 0
    while total < n:
        rec = (
            '{"id": %d, "user": "user_%03d", "action": "%s", "ok": %s, "ms": %d}\n'
            % (i, rng.randint(0, 499), rng.choice(acoes), rng.random() < 0.9, rng.randint(1, 300))
        )
        parts.append(rec)
        total += len(rec)
        i += 1
    return _to_bytes("".join(parts), n)


def dna(n: int, seed: int = 0) -> torch.Tensor:
    """Sequência de DNA (alfabeto de 4 símbolos)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 4, (n,), generator=g)
    table = torch.tensor(list(b"ACGT"), dtype=torch.uint8)
    return table[idx]


def floats_f32(n: int, seed: int = 0) -> torch.Tensor:
    """Float32 científicos-ish: rampa suave + ruído (bytes crus)."""
    n = n - (n % 4)
    g = torch.Generator().manual_seed(seed)
    base = (torch.arange(n // 4, dtype=torch.float32) % 1000) * 0.25
    noise = torch.randn(n // 4, generator=g) * 0.01
    return (base + noise).view(torch.uint8)


def aleatorio(n: int, seed: int = 0) -> torch.Tensor:
    """Bytes uniformemente aleatórios (limite inferior de compressibilidade)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n,), generator=g, dtype=torch.uint8)


DATASETS = {
    "texto": texto,
    "logs": logs,
    "json": json_records,
    "dna": dna,
    "f32": floats_f32,
    "aleatorio": aleatorio,
}
