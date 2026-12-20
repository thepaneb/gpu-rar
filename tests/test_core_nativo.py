"""Testes do núcleo nativo .gpurar em C++ (sem torch) e da CLI nativa Rust."""

from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import arquivo, data  # noqa: E402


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
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
