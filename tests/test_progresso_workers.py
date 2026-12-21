"""Testes da Fase 4D: --progresso (CLI/eventos JSON) e workers>1 (paralelismo).

Verifica que:
  - eventos JSON de progresso no stderr seguem o formato do CLI Python
    (evento/comando/feito/total/pct), são monotônicos e terminam em 100%;
  - workers>1 (e workers=0 automático) produzem bytes IDÊNTICOS ao serial no
    Deflate CPU (guloso e ótimo) e no caminho CUDA ótimo;
  - nenhuma saída JSON do stdout é poluída por eventos de progresso.
"""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def texto(n: int) -> bytes:
    bloco = (b"o rato roeu a roupa do rei de roma; 0123456789 abcdefghijklmnopqrstuvwxyz\n" * 16)
    return (bloco * (n // len(bloco) + 1))[:n]


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    core_path = RAIZ / "native" / ("gpurar_core" + suf)
    cuda_path = RAIZ / "native" / ("gpurar_cuda" + suf)
    cli = RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")

    # ------------------------------------------------------- workers via DLL
    print("[workers>1 — núcleo deflate CPU/CUDA]")
    if not core_path.exists():
        print(f"  PULADO: {core_path} ausente")
    else:
        core = ctypes.CDLL(str(core_path))
        ptr_p = ctypes.POINTER(ctypes.c_void_p)
        u64_p = ctypes.POINTER(ctypes.c_uint64)
        core.gpurar_core_deflate_compress_ex.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ptr_p, u64_p,
        ]
        core.gpurar_core_free.argtypes = [ctypes.c_void_p]
        core.gpurar_core_ultimo_erro.restype = ctypes.c_char_p

        def comp_cpu(dados: bytes, chunk: int, parsing: int, workers: int) -> tuple[bytes, float]:
            p = ctypes.c_void_p()
            n = ctypes.c_uint64(0)
            t0 = time.perf_counter()
            rc = core.gpurar_core_deflate_compress_ex(
                dados, len(dados), chunk, parsing, 3, 2, workers, ctypes.byref(p), ctypes.byref(n))
            dt = (time.perf_counter() - t0) * 1e3
            if rc != 0:
                raise RuntimeError(core.gpurar_core_ultimo_erro().decode("utf-8", "replace"))
            out = ctypes.string_at(p, n.value)
            core.gpurar_core_free(p)
            return out, dt

        amostra = texto(600 * 1024)
        for parsing in (0, 1):
            base, t1 = comp_cpu(amostra, 64 * 1024, parsing, 1)
            ok_all = zlib.decompress(base, -15) == amostra
            tempos = {}
            for w in (0, 4, 8):
                out, dt = comp_cpu(amostra, 64 * 1024, parsing, w)
                tempos[w] = dt
                if out != base:
                    ok_all = False
            checa(ok_all, f"CPU parsing={parsing}: workers 0/4/8 byte-idênticos ao serial "
                          f"(w1 {t1:.0f} ms, w4 {tempos[4]:.0f} ms, w8 {tempos[8]:.0f} ms)")

        if cuda_path.exists():
            cuda = ctypes.CDLL(str(cuda_path))
            cuda.gpurar_cuda_deflate_compress_gpu.argtypes = core.gpurar_core_deflate_compress_ex.argtypes
            cuda.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
            cuda.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
            cuda.gpurar_cuda_disponivel.restype = ctypes.c_int
            if cuda.gpurar_cuda_disponivel() == 1:
                def comp_gpu(dados: bytes, chunk: int, parsing: int, workers: int) -> tuple[bytes, float]:
                    p = ctypes.c_void_p()
                    n = ctypes.c_uint64(0)
                    t0 = time.perf_counter()
                    rc = cuda.gpurar_cuda_deflate_compress_gpu(
                        dados, len(dados), chunk, parsing, 3, 2, workers, ctypes.byref(p), ctypes.byref(n))
                    dt = (time.perf_counter() - t0) * 1e3
                    if rc != 0:
                        raise RuntimeError(cuda.gpurar_cuda_ultimo_erro().decode("utf-8", "replace"))
                    out = ctypes.string_at(p, n.value)
                    cuda.gpurar_cuda_free(p)
                    return out, dt
                for parsing in (0, 1):
                    base, t1 = comp_gpu(amostra, 64 * 1024, parsing, 1)
                    ok_all = zlib.decompress(base, -15) == amostra
                    tempos = {}
                    for w in (0, 4):
                        out, dt = comp_gpu(amostra, 64 * 1024, parsing, w)
                        tempos[w] = dt
                        if out != base:
                            ok_all = False
                    checa(ok_all, f"CUDA parsing={parsing}: workers 0/4 byte-idênticos ao serial "
                                  f"(w1 {t1:.0f} ms, w4 {tempos[4]:.0f} ms)")
            else:
                print("  PULADO: CUDA sem device")
        else:
            print("  PULADO: gpurar_cuda ausente")

    # ------------------------------------------------------------- CLI
    print("[CLI Rust — --progresso e workers]")
    if not cli.exists():
        print(f"  PULADO: {cli} ausente")
        print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
        return 1 if falhas else 0

    with tempfile.TemporaryDirectory(prefix="gpurar_prog_") as tmp:
        d = Path(tmp)
        f1 = d / "a.txt"
        f2 = d / "b.json"
        s1 = texto(160_000)
        s2 = (b'{"id": 1, "msg": "progresso", "ok": true}\n' * 3000)
        f1.write_bytes(s1)
        f2.write_bytes(s2)

        def run(*args: object) -> subprocess.CompletedProcess:
            return subprocess.run([str(cli), *map(str, args)], capture_output=True, text=True, timeout=120)

        def eventos(r: subprocess.CompletedProcess, comando: str) -> tuple[list[dict], bool]:
            evs = []
            ok = True
            for linha in r.stderr.splitlines():
                linha = linha.strip()
                if not linha:
                    continue
                try:
                    o = json.loads(linha)
                except json.JSONDecodeError:
                    ok = False
                    continue
                if o.get("evento") != "progresso" or o.get("comando") != comando:
                    ok = False
                    continue
                if not all(k in o for k in ("evento", "comando", "feito", "total", "pct")):
                    ok = False
                evs.append(o)
            for a, b in zip(evs, evs[1:]):
                if b["feito"] < a["feito"]:
                    ok = False
            return evs, ok

        def stdout_json(r: subprocess.CompletedProcess) -> dict:
            linhas = [l for l in r.stdout.strip().splitlines() if l.strip()]
            return json.loads(linhas[-1]) if linhas else {}

        # .gpurar compress/decompress com múltiplos chunks + progresso
        g = d / "a.gpurar"
        r = run("compress", f1, "-o", g, "--chunk-mib", "0.05", "--motor", "cpu", "--progresso", "--json")
        o = stdout_json(r)
        evs, ok = eventos(r, "compress")
        checa(r.returncode == 0 and o.get("ok") is True and ok and len(evs) >= 3
              and evs[-1]["feito"] == len(s1) and evs[-1]["total"] == len(s1) and evs[-1]["pct"] == 100,
              f"CLI compress --progresso: {len(evs)} eventos, monotônicos até 100%")
        out_dec = d / "a.out"
        r = run("decompress", g, "-o", out_dec, "--motor", "cpu", "--progresso", "--json")
        evs, ok = eventos(r, "decompress")
        checa(r.returncode == 0 and ok and len(evs) >= 3 and out_dec.read_bytes() == s1
              and evs[-1]["feito"] == len(s1) and evs[-1]["total"] == len(s1) and evs[-1]["pct"] == 100,
              f"CLI decompress --progresso: {len(evs)} eventos, 100% no fim")

        # Deflate CPU workers 1 x 4 (guloso e ótimo), bytes idênticos + progresso
        for p in ("guloso", "otimo"):
            o1 = d / f"w1_{p}.deflate"
            o4 = d / f"w4_{p}.deflate"
            r1 = run("deflate", f1, "-o", o1, "--motor", "cpu", "--parsing", p, "--workers", "1",
                     "--chunk-mib", "0.04", "--iteracoes", "2", "--progresso", "--json")
            r4 = run("deflate", f1, "-o", o4, "--motor", "cpu", "--parsing", p, "--workers", "4",
                     "--chunk-mib", "0.04", "--iteracoes", "2", "--json")
            evs, okp = eventos(r1, "deflate")
            o_ok = stdout_json(r4)
            checa(r1.returncode == 0 and r4.returncode == 0 and okp and o_ok.get("ok") is True
                  and o4.read_bytes() == o1.read_bytes()
                  and zlib.decompress(o4.read_bytes(), -15) == s1
                  and evs[-1]["pct"] == 100 and evs[-1]["feito"] == len(s1),
                  f"CLI deflate CPU --parsing {p}: workers 1 x 4 byte-idênticos + progresso")

        # inflate stream única: eventos por bloco, total desconhecido (total=0, pct=0)
        inf_out = d / "a.inf"
        r = run("inflate", d / "w4_guloso.deflate", "-o", inf_out, "--progresso", "--json")
        evs, ok = eventos(r, "inflate")
        checa(r.returncode == 0 and ok and len(evs) >= 2 and inf_out.read_bytes() == s1
              and all(e["total"] == 0 and e["pct"] == 0 for e in evs)
              and evs[-1]["feito"] == len(s1),
              f"CLI inflate --progresso: {len(evs)} eventos por bloco (total desconhecido)")

        # opção inválida workers negativo
        r = run("deflate", f1, "-o", d / "x.deflate", "--workers", "-1", "--json")
        checa(r.returncode == 1 and '"ok": false' in r.stdout, "CLI rejeita --workers negativo")

        # zip/unzip progresso
        z = d / "p.zip"
        r = run("zip", f1, f2, "-o", z, "--motor", "cpu", "--progresso", "--json")
        evs, ok = eventos(r, "zip")
        checa(r.returncode == 0 and ok and len(evs) == 2
              and evs[-1]["feito"] == len(s1) + len(s2)
              and evs[-1]["total"] == len(s1) + len(s2) and evs[-1]["pct"] == 100,
              f"CLI zip --progresso: {len(evs)} eventos (por entrada), 100%")
        ext = d / "ext"
        r = run("unzip", z, "-o", ext, "--progresso", "--json")
        evs, ok = eventos(r, "unzip")
        checa(r.returncode == 0 and ok and len(evs) == 2
              and evs[-1]["feito"] == len(s1) + len(s2)
              and evs[-1]["total"] == len(s1) + len(s2) and evs[-1]["pct"] == 100,
              f"CLI unzip --progresso: {len(evs)} eventos, 100%")
        with zipfile.ZipFile(z) as zf:
            checa(zf.read("a.txt") == s1 and zf.read("b.json") == s2, "ZIP do teste de progresso íntegro")

        # CUDA com progresso/workers (se disponível)
        if cuda_path.exists():
            cuda = ctypes.CDLL(str(cuda_path))
            cuda.gpurar_cuda_disponivel.restype = ctypes.c_int
            if cuda.gpurar_cuda_disponivel() == 1:
                og = d / "gpu_ot.deflate"
                r = run("deflate", f1, "-o", og, "--motor", "cuda", "--parsing", "otimo",
                        "--workers", "4", "--chunk-mib", "0.05", "--iteracoes", "2",
                        "--progresso", "--json")
                o = stdout_json(r)
                evs, ok = eventos(r, "deflate")
                checa(r.returncode == 0 and o.get("ok") is True and "nativo_cuda" in str(o.get("motor", ""))
                      and ok and evs[-1]["pct"] == 100 and zlib.decompress(og.read_bytes(), -15) == s1,
                      f"CLI deflate CUDA ótimo workers=4 + progresso: {len(evs)} eventos")

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
