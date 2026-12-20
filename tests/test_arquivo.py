"""Testes do formato de arquivo .gpurar (round-trip, chunks, corrupção).

Sem pytest: basta ``python tests/test_arquivo.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import arquivo, data  # noqa: E402


def main() -> int:
    falhas = 0
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    casos = {
        "vazio": b"",
        "curto": b"abc",
        "texto": data.texto(200_000).numpy().tobytes(),
        "dna": data.dna(100_000).numpy().tobytes(),
        "multichunk": data.logs(300_000).numpy().tobytes(),
        "incompressivel": data.aleatorio(50_000).numpy().tobytes(),
    }
    for dev in devices:
        print(f"[{dev}]")
        for nome, dados in casos.items():
            blob = arquivo.comprimir(dados, device=dev, chunk_size=64 * 1024)
            volta = arquivo.descomprimir(blob, device=dev)
            ok = volta == dados
            if nome == "incompressivel":
                # fallback cru: o arquivo nao pode expandir (so o cabecalho/chunk)
                ok = ok and len(blob) <= len(dados) + 64
            if not ok:
                falhas += 1
            print(f"  {'OK ' if ok else 'FALHOU'} {nome} ({len(dados)} -> {len(blob)} bytes)")

        # corrupção detectada pelo CRC
        dados = casos["texto"]
        blob = bytearray(arquivo.comprimir(dados, device=dev, chunk_size=1 << 20))
        blob[len(blob) // 2] ^= 0xFF
        try:
            arquivo.descomprimir(bytes(blob), device=dev)
            print("  FALHOU corrupcao (não detectada)")
            falhas += 1
        except ValueError:
            print("  OK  corrupcao detectada")

        # formato legado (algoritmo 1: bwt -> rle -> huffman) continua legível
        legado = arquivo.comprimir(casos["multichunk"], device=dev, chunk_size=64 * 1024,
                                   algoritmo=arquivo.ALG_BWT_RLE_HUF)
        if arquivo.descomprimir(legado, device=dev) != casos["multichunk"]:
            print("  FALHOU legado alg1")
            falhas += 1
        else:
            print("  OK  legado alg1 legivel")

        # magic inválido
        try:
            arquivo.descomprimir(b"NAO-E-GPURAR" * 4, device=dev)
            print("  FALHOU magic")
            falhas += 1
        except ValueError:
            print("  OK  magic invalido rejeitado")

        # chunks em CUDA streams concorrentes: saida identica e decode cruzado
        if dev == "cuda":
            dados = casos["multichunk"]
            b1 = arquivo.comprimir(dados, device=dev, chunk_size=64 * 1024, streams=1)
            b4 = arquivo.comprimir(dados, device=dev, chunk_size=64 * 1024, streams=4)
            ok = (b1 == b4
                  and arquivo.descomprimir(b4, device=dev, streams=4) == dados
                  and arquivo.descomprimir(b4, device="cpu") == dados
                  and arquivo.descomprimir(b1, device=dev, streams=3) == dados)
            if not ok:
                falhas += 1
            print(f"  {'OK ' if ok else 'FALHOU'} streams (k=4 identico ao k=1, decode cruzado)")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
