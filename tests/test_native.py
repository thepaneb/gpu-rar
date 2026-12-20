"""Testes do rANS nativo em CUDA (ctypes). Pula se a DLL não foi compilada."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, native  # noqa: E402


def main() -> int:
    if not native.disponivel():
        print(f"PULADO: {native.motivo_indisponivel()}")
        return 0
    falhas = 0
    casos = {
        "vazio": b"",
        "1byte": b"\x05",
        "curto": b"abcabcabc",
        "texto_100k": data.texto(100_000).numpy().tobytes(),
        "dna_64k": data.dna(65_536).numpy().tobytes(),
        "aleatorio_50k": data.aleatorio(50_000).numpy().tobytes(),
        "texto_1m": data.texto(1 << 20).numpy().tobytes(),
        "todos_bytes": bytes(range(256)) * 300,
    }
    for nome, dados in casos.items():
        blob = native.rans_compress(dados)
        volta = native.rans_decompress(blob)
        ok = volta == dados
        razao = len(dados) / len(blob) if blob else 0.0
        if not ok:
            falhas += 1
        print(f"  {'OK ' if ok else 'FALHOU'} {nome:<14} {len(dados):>8} -> {len(blob):>8} bytes "
              f"(razao {razao:5.2f})")
    # B fixo diferente (varredura de lanes) no mesmo dado
    dados = data.texto(300_000).numpy().tobytes()
    for B in (64, 128, 256, 1024, 4096):
        blob = native.rans_compress(dados, block_bytes=B)
        if native.rans_decompress(blob) != dados:
            falhas += 1
            print(f"  FALHOU B={B}")
    # K estados intercalados por lane (ILP) de 1 a 8
    for K in (1, 2, 3, 4, 8):
        blob = native.rans_compress(dados, ilp=K)
        if native.rans_decompress(blob) != dados:
            falhas += 1
            print(f"  FALHOU K={K}")
    print("  OK  B variavel (64..4096) e K variavel (1..8)") if falhas == 0 else None
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
