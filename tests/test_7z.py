# Teste do leitor 7z faseado (LZMA SDK via binario un7z).
# Roda: python tests/test_7z.py
from __future__ import annotations

import base64
import os
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from gpurar.sevenzip import listar_7z, extrair_7z

# Fixture 7z (criado com 7z -t7z -mx=5), contem:
#   hello.txt = "Ola 7z\n"
#   sub/nome.txt = "conteudo interno\n"
FIXTURE_B64 = (
    "N3q8ryccAARzMxZ9nAAAAAAAAAAhAAAAAAAAAGCUfukBAB3vu79PbGEgN3oK"
    "77u/Y29udGV1ZG8gaW50ZXJubwoAAACBMweuD9As9LyfP0dBBwq+u4ROvmfU"
    "m++ekLjKv1YE4F3hAlqBIz/6iMMzahtzKOQF0Dnwzr9Jyfiey4PCIAbhEMOP"
    "SxpxQ3eVgwRYncvJ17K53EKjp0gh8+FR/OCQoATVvOqNiCk1bCS2P9mT1oqB"
    "rz4+dCQAAAAXBiIBCXoABwsBAAEjAwEBBV0AEAAADICaCgGvMWmIAAA="
)

# 7z criptografado (AES) - deve ser rejeitado
ENCRYPTED_B64 = (
    "N3q8ryccAASPEGqSkAAAAAAAAAAvAAAAAAAAAIrt1WJlgvMrS/f7JVDoLhbX"
    "nrwiw62lndcalwhMiz0NlLfPDh5U5BK+ppGwFU8/iXMmk63o0DHjvjbxOzt6"
    "AoQe4TQ/xe84rhQ1wbhw6WsICuYnb9N0vljx/IIenWkRCWb/I/m91zow+KBh"
    "tlbwEVH/pcIEpRU1frmZAv3mjwAPopVyJ7i3Lrtj84Rj0gdtHn2dHmAXBhAB"
    "CYCAAAcLAQABJAbxBwESUw+LAUHqwhMqHmwcP07eq3xADHIKAZx154IAAA=="
)


def checa(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)
    print(f"  OK  {msg}")


def main() -> int:
    exe = RAIZ / "native" / ("un7z.exe" if os.name == "nt" else "un7z")
    if not exe.exists():
        print("  PULADO test_7z (binario un7z ausente)")
        return 0

    blob = base64.b64decode(FIXTURE_B64)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        arq = td / "test.7z"
        arq.write_bytes(blob)

        # listagem
        ents = listar_7z(arq)
        nomes = sorted(e.nome for e in ents if not e.eh_dir)
        checa(nomes == ["hello.txt", "sub/nome.txt"], f"listagem: {nomes}")

        # extração
        out = td / "out"
        extraidos = extrair_7z(arq, out)
        checa(sorted(extraidos) == ["hello.txt", "sub/nome.txt"], f"extraidos: {extraidos}")
        checa((out / "hello.txt").read_bytes() == b"\xef\xbb\xbfOla 7z\n", "conteudo hello.txt")
        checa((out / "sub" / "nome.txt").read_bytes() == b"\xef\xbb\xbfconteudo interno\n", "conteudo sub/nome.txt")

        # limite
        try:
            extrair_7z(arq, td / "out2", limite_mib=0)
            checa(False, "deveria ter falhado por limite")
        except Exception:
            checa(True, "rejeita limite invalido")

        # criptografado/nao suportado
        enc = td / "enc.7z"
        enc.write_bytes(base64.b64decode(ENCRYPTED_B64))
        try:
            listar_7z(enc)
            checa(False, "deveria ter rejeitado 7z criptografado")
        except Exception as e:
            checa(True, f"rejeita 7z criptografado ({str(e)[:60]})")

        # Core DLL direto (quando disponível)
        dll = RAIZ / "native" / ("gpurar_core.dll" if os.name == "nt" else "libgpurar_core.so")
        if dll.exists():
            import ctypes
            lib = ctypes.CDLL(str(dll))
            lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
            lib.gpurar_core_free.restype = None
            lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
            lib.gpurar_core_7z_listar.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
            lib.gpurar_core_7z_listar.restype = ctypes.c_int
            lib.gpurar_core_7z_extrair.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
            lib.gpurar_core_7z_extrair.restype = ctypes.c_int
            pp = ctypes.c_void_p(); nn = ctypes.c_uint64(0)
            rc = lib.gpurar_core_7z_listar(str(arq).encode("utf-8"), ctypes.byref(pp), ctypes.byref(nn))
            checa(rc == 0, "core 7z_listar rc=0")
            txt = ctypes.string_at(pp, nn.value).decode("utf-8", "replace")
            lib.gpurar_core_free(pp)
            checa("hello.txt" in txt and "sub/nome.txt" in txt, "core 7z_listar conteudo")
            outc = td / "out_core"
            outc.mkdir()
            rc = lib.gpurar_core_7z_extrair(str(arq).encode("utf-8"), str(outc).encode("utf-8"), 2048)
            checa(rc == 0, "core 7z_extrair rc=0")
            checa((outc / "hello.txt").exists(), "core 7z_extrair extraiu")
        else:
            print("  PULADO core 7z direto (DLL ausente)")

        # CLI Rust (se disponível)
        native = RAIZ / "native" / ("gpurar-native.exe" if os.name == "nt" else "gpurar-native")
        if native.exists():
            out_r = td / "out_rust"
            p2 = subprocess.run([str(native), "un7z", str(arq), "-o", str(out_r), "--json"],
                                capture_output=True, text=True)
            checa(p2.returncode == 0 and '"ok":true' in p2.stdout.replace(" ", "").lower()
                  and (out_r / "hello.txt").exists(),
                  f"CLI Rust un7z --json (rc={p2.returncode} err={p2.stderr.strip()[:120]})")
        else:
            print("  PULADO CLI Rust un7z (binário ausente)")

        # CLI
        out3 = td / "out3"
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        r = subprocess.run([sys.executable, "-m", "gpurar", "un7z", str(arq), "-o", str(out3), "--json"],
                           cwd=str(RAIZ), capture_output=True, text=True, env=env)
        checa(r.returncode == 0, f"CLI un7z rc={r.returncode} err={r.stderr.strip()[:200]}")
        checa((out3 / "hello.txt").exists(), "CLI extraiu hello.txt")

    print("test_7z: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
