"""Testes do núcleo nativo .gpurar em C++ (sem torch) e da CLI nativa Rust."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import arquivo, data, deflate  # noqa: E402


def caminho_core() -> Path:
    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    return RAIZ / "native" / ("gpurar_core" + suf)


def caminho_cli() -> Path:
    return RAIZ / "native" / ("gpurar-native.exe" if sys.platform == "win32" else "gpurar-native")


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    core = caminho_core()
    if not core.exists():
        print(f"PULADO: {core} ausente (rode tools/build_gpurar_core.ps1)")
        return 0
    lib = ctypes.CDLL(str(core))
    lib.gpurar_core_gpurar_compress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_gpurar_decompress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    lib.gpurar_core_versao.restype = ctypes.c_char_p

    def comp_nat(dados: bytes, chunk: int = 1 << 18, alg: int = 2) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_gpurar_compress(dados, len(dados), chunk, alg,
                                             ctypes.byref(p), ctypes.byref(n))
        if rc != 0:
            raise RuntimeError(lib.gpurar_core_ultimo_erro().decode("utf-8", "replace"))
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    def decomp_nat(blob: bytes) -> bytes:
        p = ctypes.c_void_p()
        n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_gpurar_decompress(blob, len(blob), ctypes.byref(p), ctypes.byref(n))
        if rc != 0:
            raise RuntimeError(lib.gpurar_core_ultimo_erro().decode("utf-8", "replace"))
        out = ctypes.string_at(p, n.value)
        lib.gpurar_core_free(p)
        return out

    print("[núcleo .gpurar nativo C++ (sem torch)]")
    checa(lib.gpurar_core_versao() == b"0.2.0", "versão do core")
    s_texto = data.texto(70_000).numpy().tobytes()
    s_rand = data.aleatorio(50_000).numpy().tobytes()
    for nome, s in (("texto", s_texto), ("aleatorio", s_rand), ("vazio", b"")):
        for alg in (2, 1):
            nat = comp_nat(s, 1 << 15, alg)
            py = arquivo.comprimir(s, device="cpu", chunk_size=1 << 15, algoritmo=alg)
            checa(nat == py, f"{nome} alg={alg}: bytes nativos == Python ({len(nat)})")
            checa(decomp_nat(nat) == s and arquivo.descomprimir(nat, device="cpu") == s,
                  f"{nome} alg={alg}: descompressao nativa e Python")
            checa(decomp_nat(py) == s, f"{nome} alg={alg}: nativo le .gpurar do Python")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    rc = lib.gpurar_core_gpurar_decompress(b"ZZZZZZ", 6, ctypes.byref(p), ctypes.byref(n))
    checa(rc == 1 and b"magic" in lib.gpurar_core_ultimo_erro(), "magic invalido retorna erro")

    print("[deflate nativo no core (RFC 1951)]")
    import zlib

    lib.gpurar_core_deflate_compress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_deflate_decompress.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_crc32.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.gpurar_core_crc32.restype = ctypes.c_uint32

    def def_comp_nat(dados: bytes, chunk: int = 1 << 18) -> bytes:
        ptr = ctypes.c_void_p()
        ln = ctypes.c_uint64(0)
        rc = lib.gpurar_core_deflate_compress(dados, len(dados), chunk,
                                              ctypes.byref(ptr), ctypes.byref(ln))
        if rc != 0:
            raise RuntimeError(lib.gpurar_core_ultimo_erro().decode("utf-8", "replace"))
        out = ctypes.string_at(ptr, ln.value)
        lib.gpurar_core_free(ptr)
        return out

    def def_decomp_nat(blob: bytes) -> bytes:
        ptr = ctypes.c_void_p()
        ln = ctypes.c_uint64(0)
        rc = lib.gpurar_core_deflate_decompress(blob, len(blob), ctypes.byref(ptr), ctypes.byref(ln))
        if rc != 0:
            raise RuntimeError(lib.gpurar_core_ultimo_erro().decode("utf-8", "replace"))
        out = ctypes.string_at(ptr, ln.value)
        lib.gpurar_core_free(ptr)
        return out

    checa(lib.gpurar_core_crc32(b"123456789", 9) == (zlib.crc32(b"123456789") & 0xFFFFFFFF),
          "crc32 nativo == zlib")
    for nome, s in (("texto", s_texto), ("json", data.json_records(80_000).numpy().tobytes()),
                    ("aleatorio", s_rand), ("vazio", b""), ("zeros", bytes(70_000))):
        nat_d = def_comp_nat(s)
        checa(zlib.decompress(nat_d, -15) == s and def_decomp_nat(nat_d) == s,
              f"{nome}: deflate nativo valido para zlib e roundtrip ({len(s)} -> {len(nat_d)})")
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        zraw = co.compress(s) + co.flush()
        checa(def_decomp_nat(zraw) == s, f"{nome}: inflate nativo le stream zlib")
        if len(s) >= 16:
            amostra = s[:100_000]
            pyraw = deflate.comprimir_deflate(amostra, device="cpu")
            checa(def_decomp_nat(pyraw) == amostra, f"{nome}: inflate nativo le stream do modulo Python")
    # truncado/corrompido deve falhar (sem loop/alloc gigante)
    trunc = def_comp_nat(s_texto)[:40]
    ptr = ctypes.c_void_p()
    ln = ctypes.c_uint64(0)
    rc = lib.gpurar_core_deflate_decompress(trunc, len(trunc), ctypes.byref(ptr), ctypes.byref(ln))
    checa(rc == 1, "stream Deflate truncado retorna erro")

    print("[núcleo CUDA .gpurar alg1/alg2 (sem torch)]")
    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    cuda_path = RAIZ / "native" / ("gpurar_cuda" + suf)
    usa_cuda = False
    if not cuda_path.exists():
        print(f"  PULADO: {cuda_path} ausente (rode tools/build_gpurar_cuda.ps1)")
    else:
        gpu = ctypes.CDLL(str(cuda_path))
        gpu.gpurar_cuda_gpurar_compress.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
        gpu.gpurar_cuda_gpurar_decompress.argtypes = [
            ctypes.c_char_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
        ]
        gpu.gpurar_cuda_free.argtypes = [ctypes.c_void_p]
        gpu.gpurar_cuda_ultimo_erro.restype = ctypes.c_char_p
        gpu.gpurar_cuda_versao.restype = ctypes.c_char_p
        gpu.gpurar_cuda_disponivel.restype = ctypes.c_int
        gpu.gpurar_cuda_ultimo_motor.restype = ctypes.c_char_p
        if gpu.gpurar_cuda_disponivel() != 1:
            print("  PULADO: nenhum device CUDA disponível")
        else:
            usa_cuda = True

            def comp_gpu(dados: bytes, chunk: int, alg: int) -> bytes:
                ptr = ctypes.c_void_p()
                nn = ctypes.c_uint64(0)
                rc = gpu.gpurar_cuda_gpurar_compress(dados, len(dados), chunk, alg,
                                                     ctypes.byref(ptr), ctypes.byref(nn))
                if rc != 0:
                    raise RuntimeError(gpu.gpurar_cuda_ultimo_erro().decode("utf-8", "replace"))
                out = ctypes.string_at(ptr, nn.value)
                gpu.gpurar_cuda_free(ptr)
                return out

            def decomp_gpu(blob: bytes) -> bytes:
                ptr = ctypes.c_void_p()
                nn = ctypes.c_uint64(0)
                rc = gpu.gpurar_cuda_gpurar_decompress(blob, len(blob), ctypes.byref(ptr),
                                                       ctypes.byref(nn))
                if rc != 0:
                    raise RuntimeError(gpu.gpurar_cuda_ultimo_erro().decode("utf-8", "replace"))
                out = ctypes.string_at(ptr, nn.value)
                gpu.gpurar_cuda_free(ptr)
                return out

            checa(gpu.gpurar_cuda_versao() == b"0.2.0", "versão do core CUDA")
            amostras = [
                ("texto", data.texto(60_000).numpy().tobytes()),
                ("json", data.json_records(50_000).numpy().tobytes()),
                ("logs", data.logs(50_000).numpy().tobytes()),
                ("dna", data.dna(50_000).numpy().tobytes()),
                ("zeros", bytes(20_000)),
                ("aleatorio", os.urandom(30_000)),
                ("vazio", b""),
                ("1byte", b"x"),
                ("ab", b"ab"),
            ]
            for nome, s in amostras:
                for alg in (2, 1):
                    g = comp_gpu(s, 1 << 17, alg)
                    c = comp_nat(s, 1 << 17, alg)
                    motor_c = gpu.gpurar_cuda_ultimo_motor().decode()
                    checa(g == c, f"{nome} alg={alg}: CUDA byte-idêntico ao CPU ({len(g)})")
                    if len(s) > 0:
                        checa(motor_c == "gpu", f"{nome} alg={alg}: compressão usou GPU ({motor_c})")
                    d_g = decomp_gpu(c)
                    motor_d = gpu.gpurar_cuda_ultimo_motor().decode()
                    checa(d_g == s and decomp_nat(g) == s and arquivo.descomprimir(g, device="cpu") == s,
                          f"{nome} alg={alg}: descompressão CUDA/CPU/Python")
                    if len(s) > 0:
                        checa(motor_d == "gpu", f"{nome} alg={alg}: descompressão usou GPU ({motor_d})")
            # múltiplos chunks (4 x 256 KiB) e chunk maior (1 MiB)
            s_multi = data.texto(1 << 20).numpy().tobytes()
            for chunk in (1 << 18, 1 << 20):
                g = comp_gpu(s_multi, chunk, 2)
                c = comp_nat(s_multi, chunk, 2)
                checa(g == c and decomp_gpu(c) == s_multi and decomp_nat(g) == s_multi,
                      f"multi-chunk texto 1 MiB chunk={chunk >> 10} KiB CUDA==CPU")

    print("[CLI nativa Rust]")
    cli = caminho_cli()
    if not cli.exists():
        print(f"  PULADO: {cli} ausente (rode tools/build_cli_rust.ps1)")
    else:
        r = subprocess.run([str(cli), "--version"], capture_output=True, text=True)
        checa(r.returncode == 0 and "gpurar-native" in r.stdout, "--version da CLI Rust")
        with tempfile.TemporaryDirectory(prefix="gpurar_rustcli_") as tmp:
            d = Path(tmp)
            f = d / "in.txt"
            f.write_bytes(data.texto(150_000).numpy().tobytes())
            g = d / "in.gpurar"
            out = d / "out.txt"
            r1 = subprocess.run([str(cli), "compress", str(f), "-o", str(g), "--json"],
                                capture_output=True, text=True)
            obj1 = json.loads(r1.stdout.strip().splitlines()[-1]) if r1.stdout.strip() else {}
            r2 = subprocess.run([str(cli), "decompress", str(g), "-o", str(out), "--json"],
                                capture_output=True, text=True)
            obj2 = json.loads(r2.stdout.strip().splitlines()[-1]) if r2.stdout.strip() else {}
            checa(r1.returncode == 0 and obj1.get("ok") is True and g.exists(),
                  "CLI Rust compress --json")
            checa(r2.returncode == 0 and obj2.get("ok") is True and out.read_bytes() == f.read_bytes(),
                  "CLI Rust decompress roundtrip identico")
            checa(arquivo.descomprimir(g.read_bytes(), device="cpu") == f.read_bytes(),
                  "Python le .gpurar gerado pela CLI Rust")
            pyblob = d / "py.gpurar"
            pyblob.write_bytes(arquivo.comprimir(f.read_bytes(), device="cpu"))
            out2 = d / "py_out.txt"
            r3 = subprocess.run([str(cli), "decompress", str(pyblob), "-o", str(out2)],
                                capture_output=True, text=True)
            checa(r3.returncode == 0 and out2.read_bytes() == f.read_bytes(),
                  "CLI Rust le .gpurar gerado pelo Python")

            # deflate/inflate na CLI Rust
            import zipfile

            orig = f.read_bytes()
            df = d / "in.deflate"
            r4 = subprocess.run([str(cli), "deflate", str(f), "-o", str(df), "--json"],
                                capture_output=True, text=True)
            checa(r4.returncode == 0 and zlib.decompress(df.read_bytes(), -15) == orig,
                  "CLI Rust deflate valido para zlib")
            co = zlib.compressobj(6, zlib.DEFLATED, -15)
            zf_path = d / "zlib.deflate"
            zf_path.write_bytes(co.compress(orig) + co.flush())
            zout = d / "zlib.out"
            r5 = subprocess.run([str(cli), "inflate", str(zf_path), "-o", str(zout)],
                                capture_output=True, text=True)
            checa(r5.returncode == 0 and zout.read_bytes() == orig,
                  "CLI Rust inflate le stream zlib")

            # zip/unzip na CLI Rust
            f2 = d / "b.json"
            f2.write_bytes(data.json_records(80_000).numpy().tobytes())
            zout_zip = d / "r.zip"
            r6 = subprocess.run([str(cli), "zip", str(f), str(f2), "-o", str(zout_zip), "--json"],
                                capture_output=True, text=True)
            ok_zip = False
            if r6.returncode == 0 and zout_zip.exists():
                with zipfile.ZipFile(zout_zip) as zf:
                    ok_zip = (zf.testzip() is None and zf.read("in.txt") == orig
                              and zf.read("b.json") == f2.read_bytes())
            checa(ok_zip, "CLI Rust zip valido no zipfile")
            ext = d / "ext"
            r7 = subprocess.run([str(cli), "unzip", str(zout_zip), "-o", str(ext)],
                                capture_output=True, text=True)
            checa(r7.returncode == 0 and (ext / "in.txt").read_bytes() == orig
                  and (ext / "b.json").read_bytes() == f2.read_bytes(),
                  "CLI Rust unzip roundtrip")
            pyzip = d / "py.zip"
            with zipfile.ZipFile(pyzip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                zf.writestr("sub/in.txt", orig)
                zf.writestr("b.json", f2.read_bytes())
            ext2 = d / "ext_py"
            r8 = subprocess.run([str(cli), "unzip", str(pyzip), "-o", str(ext2)],
                                capture_output=True, text=True)
            checa(r8.returncode == 0 and (ext2 / "sub" / "in.txt").read_bytes() == orig,
                  "CLI Rust unzip le ZIP do zipfile")
            mal = d / "mal.zip"
            with zipfile.ZipFile(mal, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("../escapou.txt", b"x")
            ext3 = d / "ext_mal"
            r9 = subprocess.run([str(cli), "unzip", str(mal), "-o", str(ext3), "--json"],
                                capture_output=True, text=True)
            checa(r9.returncode == 1 and not (d / "escapou.txt").exists(),
                  "CLI Rust unzip recusa path traversal")

            # motor CUDA na CLI Rust (--motor cuda / auto em arquivo >= 1 MiB)
            if not usa_cuda:
                print("  PULADO: motor CUDA na CLI Rust (sem device/DLL)")
            else:
                gc = d / "gpu.gpurar"
                r10 = subprocess.run([str(cli), "compress", str(f), "-o", str(gc), "--motor", "cuda", "--json"],
                                     capture_output=True, text=True)
                o10 = json.loads(r10.stdout.strip().splitlines()[-1]) if r10.stdout.strip() else {}
                r11 = subprocess.run([str(cli), "decompress", str(gc), "-o", str(d / "gpu.out"), "--motor", "cuda", "--json"],
                                     capture_output=True, text=True)
                o11 = json.loads(r11.stdout.strip().splitlines()[-1]) if r11.stdout.strip() else {}
                checa(r10.returncode == 0 and o10.get("ok") is True
                      and "nativo_cuda" in str(o10.get("motor", "")) and gc.read_bytes() == g.read_bytes(),
                      "CLI Rust compress --motor cuda (byte-idêntico, motor cuda)")
                checa(r11.returncode == 0 and o11.get("ok") is True
                      and "nativo_cuda" in str(o11.get("motor", ""))
                      and (d / "gpu.out").read_bytes() == orig,
                      "CLI Rust decompress --motor cuda")
                grande = d / "grande.bin"
                grande.write_bytes(data.texto(2_200_000).numpy().tobytes())
                gz = d / "grande.gpurar"
                r12 = subprocess.run([str(cli), "compress", str(grande), "-o", str(gz), "--json"],
                                     capture_output=True, text=True)
                o12 = json.loads(r12.stdout.strip().splitlines()[-1]) if r12.stdout.strip() else {}
                r13 = subprocess.run([str(cli), "decompress", str(gz), "-o", str(d / "grande.out"), "--json"],
                                     capture_output=True, text=True)
                o13 = json.loads(r13.stdout.strip().splitlines()[-1]) if r13.stdout.strip() else {}
                checa(r12.returncode == 0 and "nativo_cuda" in str(o12.get("motor", ""))
                      and r13.returncode == 0 and "nativo_cuda" in str(o13.get("motor", ""))
                      and (d / "grande.out").read_bytes() == grande.read_bytes(),
                      "CLI Rust --motor auto usa CUDA em arquivo >= 1 MiB")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
