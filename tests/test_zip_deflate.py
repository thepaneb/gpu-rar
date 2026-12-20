"""Testes do módulo ZIP/Deflate: encoder vetorizado, ZIP e inflate CUDA."""

from __future__ import annotations

import io
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import data, deflate, inflate, kernels, lz77, lz77_cpu, pack, zipmod  # noqa: E402


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    casos = {
        "vazio": b"",
        "curto": b"abc",
        "zeros": bytes(5000),
        "repeticoes": b"abc" * 1000,
        "texto": data.texto(120_000).numpy().tobytes(),
        "json": data.json_records(80_000).numpy().tobytes(),
        "aleatorio": data.aleatorio(40_000).numpy().tobytes(),
    }

    print("[deflate: encoder vetorizado x zlib]")
    for nome, s in casos.items():
        r = deflate.comprimir_deflate(s, device="cpu", chunk_size=1 << 16)
        ok = zlib.decompress(r, -15) == s
        checa(ok, f"{nome}: zlib decodifica nosso Deflate ({len(s)} -> {len(r)})")
        if torch.cuda.is_available():
            rg = deflate.comprimir_deflate(s, device="cuda", chunk_size=1 << 16)
            checa(zlib.decompress(rg, -15) == s, f"{nome}: GPU (saida identica: {rg == r})")

    print("[zip: escrever com nosso Deflate -> zipfile/zlib le]")
    entradas = {
        "texto.txt": casos["texto"],
        "dir/zeros.bin": casos["zeros"],
        "aleatorio.bin": casos["aleatorio"],
        "vazio.dat": b"",
    }
    z_cpu = zipmod.escrever_zip(entradas, device="cpu")
    checa(zipmod.ler_zip(z_cpu) == entradas, f"ler_zip le nosso ZIP ({len(z_cpu)} bytes)")
    checa(zipmod._entradas_zip(z_cpu) == zipmod._entradas_zip_zipfile(z_cpu),
          "parse direto do diretorio central == zipfile (nosso ZIP)")
    if torch.cuda.is_available():
        z_gpu = zipmod.escrever_zip(entradas, device="cuda")
        checa(z_gpu == z_cpu and zipmod.ler_zip(z_gpu) == entradas,
              "ZIP escrito na GPU identico ao da CPU e legivel pelo zipfile")

    print("[inflate CUDA nativo]")
    if not inflate.disponivel():
        print(f"  PULADO: {inflate.motivo_indisponivel()}")
    else:
        checa(zipmod.ler_zip_gpu(z_cpu) == entradas, "inflate CUDA le o nosso ZIP")
        for lvl in (1, 6, 9):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=lvl) as zf:
                for nome, dados in entradas.items():
                    zf.writestr(nome, dados)
                zf.writestr("json.dat", data.json_records(60_000).numpy().tobytes())
                zf.writestr("grande_zeros.dat", bytes(300_000))
            zb = buf.getvalue()
            esperado = zipmod.ler_zip(zb)
            checa(zipmod._entradas_zip(zb) == zipmod._entradas_zip_zipfile(zb),
                  f"parse direto == zipfile (ZIP do zipfile nivel {lvl})")
            checa(zipmod.ler_zip_gpu(zb) == esperado,
                  f"inflate CUDA le ZIP do zipfile (nivel {lvl}, dynamic/fixed/stored)")
        # stream corrompido? (nao obrigatorio detectar; so nao pode travar)

    print("[lz77 nativo CUDA e CPU]")
    combos = ((1, False, 0, 0), (4, False, 0, 0), (4, True, 0, 0),
              (8, True, 4, 4096), (12, False, 0, 8192))
    for nome in ("texto", "json", "aleatorio"):
        s = data.DATASETS[nome](70_000).numpy().tobytes()[:65535]
        x = torch.frombuffer(bytearray(s), dtype=torch.uint8)
        xg = x.cuda()
        for C, preg, ml, tf in combos:
            a = kernels.lz77_greedy(xg, 3, 258, 32768, C, preg,
                                    max_lazy=ml, too_far=tf)
            if lz77_cpu.disponivel():
                ac = tuple(torch.from_numpy(v).to(torch.int64) for v in
                           lz77_cpu.lz77_greedy_cpu(s, 3, 258, 32768, C, preg,
                                                    ml, tf))
                checa(all(torch.equal(u.cpu(), v) for u, v in zip(a, ac)),
                      f"{nome} C={C} lazy={int(preg)} ml={ml} tf={tf}: CPU nativo == torch")
            if lz77.disponivel():
                b = tuple(torch.from_numpy(v).to(torch.int64) for v in
                          lz77.lz77_greedy_cuda(s, 3, 258, 32768, C, preg, ml, tf))
                checa(all(torch.equal(u.cpu(), v) for u, v in zip(a, b)),
                      f"{nome} C={C} lazy={int(preg)} ml={ml} tf={tf}: CUDA == torch")
    if not lz77_cpu.disponivel():
        print("  PULADO (CPU nativo): " + str(lz77_cpu.motivo_indisponivel()))
    if not (lz77.disponivel() and pack.disponivel()):
        print("  PULADO (CUDA nativo): " + str(
            lz77.motivo_indisponivel() or pack.motivo_indisponivel()))
    else:
        if lz77_cpu.disponivel():
            for nome in ("texto", "json", "logs", "dna", "aleatorio"):
                s = data.DATASETS[nome](300_000).numpy().tobytes()
                rc = deflate.comprimir_deflate(s, device="cuda", motor="cuda")
                rp = deflate.comprimir_deflate(s, device="cpu", motor="cpu")
                checa(rc == rp and zlib.decompress(rc, -15) == s,
                      f"{nome}: deflate CUDA == CPU nativo (default C=128) e zlib valida")
        params = dict(cadeia=8, preguicoso=True, max_lazy=4, too_far=4096,
                      chunk_size=1 << 16)
        s = data.texto(150_000).numpy().tobytes()
        rc = deflate.comprimir_deflate(s, device="cuda", motor="cuda", **params)
        rt = deflate.comprimir_deflate(s, device="cuda", motor="torch", **params)
        checa(rc == rt and zlib.decompress(rc, -15) == s,
              "deflate motor=cuda identico ao motor=torch (C=8, lazy) e zlib valida")
        for nome, s2 in (
            ("zeros", bytes(70_000)),
            ("curto", b"abc"),
            ("texto-263k", data.texto(263_000).numpy().tobytes()),
            ("aleatorio-70k", data.aleatorio(70_000).numpy().tobytes()),
        ):
            rc2 = deflate.comprimir_deflate(s2, device="cuda", motor="cuda", **params)
            rt2 = deflate.comprimir_deflate(s2, device="cuda", motor="torch", **params)
            checa(rc2 == rt2 and zlib.decompress(rc2, -15) == s2,
                  f"{nome}: bloco nativo (dynamic/fixed/stored) identico ao torch")

    print("[parsing otimo (DP)]")
    if not lz77_cpu.disponivel():
        print("  PULADO: " + str(lz77_cpu.motivo_indisponivel()))
    else:
        s = data.texto(70_000).numpy().tobytes()
        ag = lz77_cpu.lz77_greedy_cpu(s, 3, 258, 32768, 128, False)
        ao = lz77_cpu.lz77_opt_cpu(s, 3, 258, 32768, 128, 0, 0)
        checa(all(np.array_equal(ag[i], ao[i]) for i in range(3)),
              "opt it=0 == guloso (lazy off, too_far=0)")
        for podar in (0, 3):
            ac = lz77_cpu.lz77_opt_cpu(s, 3, 258, 32768, 128, 0, 2, podar)
            if lz77.disponivel():
                off, pairs, _m = lz77.pareto_cuda(s, 3, 258, 32768, 128, 0)
                ad = lz77_cpu.dp_pareto_cpu(s, off, pairs, 3, 258, 2, podar)
                checa(all(np.array_equal(ac[i], ad[i]) for i in range(3)),
                      f"DP sobre Pareto da GPU == parsing otimo da CPU (podar={podar})")
        s2 = data.texto(120_000).numpy().tobytes()
        rc = deflate.comprimir_deflate(s2, device="cpu", parsing="otimo", iteracoes=2)
        rg = deflate.comprimir_deflate(s2, device="cpu")
        rex = deflate.comprimir_deflate(s2, device="cpu", parsing="otimo",
                                        iteracoes=2, podar=0)
        checa(zlib.decompress(rc, -15) == s2 and len(rc) < len(rg),
              f"deflate CPU otimo valido e melhor que guloso ({len(rc)} < {len(rg)})")
        checa(zlib.decompress(rex, -15) == s2 and len(rex) <= len(rc),
              f"otimo exato (podar=0) <= podado ({len(rex)} <= {len(rc)})")
        if torch.cuda.is_available() and lz77.disponivel() and pack.disponivel():
            rcg = deflate.comprimir_deflate(s2, device="cuda", parsing="otimo", iteracoes=2)
            checa(rcg == rc and zlib.decompress(rcg, -15) == s2,
                  "deflate otimo CUDA == CPU (bytes identicos) e zlib valida")
        s3 = data.texto(450_000).numpy().tobytes()
        if lz77_cpu.disponivel():
            g1 = deflate.comprimir_deflate(s3, device="cpu", chunk_size=1 << 18,
                                           workers=1)
            g4 = deflate.comprimir_deflate(s3, device="cpu", chunk_size=1 << 18,
                                           workers=4)
            checa(g4 == g1 and zlib.decompress(g4, -15) == s3,
                  "guloso CPU nativo paralelo (2 chunks, 4 workers) == sequencial")
        seq = deflate.comprimir_deflate(s3, device="cpu", parsing="otimo",
                                        chunk_size=1 << 18, workers=1)
        par = deflate.comprimir_deflate(s3, device="cpu", parsing="otimo",
                                        chunk_size=1 << 18, workers=4)
        checa(par == seq and zlib.decompress(par, -15) == s3,
              "otimo CPU paralelo (2 chunks, 4 workers) == sequencial")
        if torch.cuda.is_available() and lz77.disponivel() and pack.disponivel():
            parg = deflate.comprimir_deflate(s3, device="cuda", parsing="otimo",
                                             chunk_size=1 << 18, workers=4)
            checa(parg == seq and zlib.decompress(parg, -15) == s3,
                  "otimo CUDA paralelo == CPU sequencial")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
