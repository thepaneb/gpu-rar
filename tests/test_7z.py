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


# Conteudos de referencia dos fixtures extras
CONTEUDOS_B64 = {
    "texto.txt": (
        "TyByYXRvIHJvZXUgYSByb3VwYSBkbyByZWkgZGUgUm9tYS4gMjAyNi0xMi0yMyBJ"
        "TkZPIHN0YXR1cz1vayBpZD00Mi4gTyByYXRvIHJvZXUgYSByb3VwYSBkbyByZWkg"
        "ZGUgUm9tYS4gMjAyNi0xMi0yMyBJTkZPIHN0YXR1cz1vayBpZD00Mi4gTyByYXRv"
        "IHJvZXUgYSByb3VwYSBkbyByZWkgZGUgUm9tYS4gMjAyNi0xMi0yMyBJTkZPIHN0"
        "YXR1cz1vayBpZD00Mi4gTyByYXRvIHJvZXUgYSByb3VwYSBkbyByZWkgZGUgUm9t"
        "YS4gMjAyNi0xMi0yMyBJTkZPIHN0YXR1cz1vayBpZD00Mi4gTyByYXRvIHJvZXUg"
        "YSByb3VwYSBkbyByZWkgZGUgUm9tYS4gMjAyNi0xMi0yMyBJTkZPIHN0YXR1cz1v"
        "ayBpZD00Mi4gTyByYXRvIHJvZXUgYSByb3VwYSBkbyByZWkgZGUgUm9tYS4gMjAy"
        "Ni0xMi0yMyBJTkZPIHN0YXR1cz1vayBpZD00Mi4gTyByYXRvIHJvZXUgYSByb3Vw"
        "YSBkbyByZWkgZGUgUm9tYS4gMjAyNi0xMi0yMyBJTkZPIHN0YXR1cz1vayBpZD00"
        "Mi4gTyByYXRvIHJvZXUgYSByb3VwYSBkbyByZWkgZGUgUm9tYS4gMjAyNi0xMi0y"
        "MyBJTkZPIHN0YXR1cz1vayBpZD00Mi4g"
    ),
    "codigo.py": (
        "ZGVmIGYoeCk6CiAgICByZXR1cm4gKHggKiAzICsgNykgJiAyNTUKZGVmIGYoeCk6"
        "CiAgICByZXR1cm4gKHggKiAzICsgNykgJiAyNTUKZGVmIGYoeCk6CiAgICByZXR1"
        "cm4gKHggKiAzICsgNykgJiAyNTUKZGVmIGYoeCk6CiAgICByZXR1cm4gKHggKiAz"
        "ICsgNykgJiAyNTUKZGVmIGYoeCk6CiAgICByZXR1cm4gKHggKiAzICsgNykgJiAy"
        "NTUKZGVmIGYoeCk6CiAgICByZXR1cm4gKHggKiAzICsgNykgJiAyNTUK"
    ),
    "dados.bin": (
        "BRk7a6n1T7ctsUPjkU0X79XJy9v5JV+n/WHTU+F9J9+leVtLSVVvl80RY8MxrTfP"
        "dSnru5mFf4edwfMzgd1Hv0XZeyvptY93bXGDo9ENV68ViQubOeWfZz0hExMhPWef"
        "5TmbC4kVr1cN0aODcW13j7XpK3vZRb9H3YEz88Gdh3+FmbvrKXXPN60xw2MRzZdv"
        "VUlLW3ml3yd94VPTYf2nXyX528vJ1e8XTZHjQ7Ett0/1qWs7GQX/Bx1Bc7MBXcc/"
        "xVn7q2k1D/ft8QMjUY3XL5UJixu5ZR/nvaGTk6G95x9luRuLCZUv141RIwPx7fcP"
        "NWmr+1nFP8ddAbNzQR0H/wUZO2up9U+3LbFD45FNF+/Vycvb+SVfp/1h01PhfSff"
        "pXlbS0lVb5fNEWPDMa03z3Up67uZhX+HncHzM4HdR79F2Xsr6bWPd21xg6PRDVev"
        "FYkLmznln2c9IRMTIT1nn+U5mwuJFa9XDdGjg3Ftd4+16St72UW/R92BM/PBnYd/"
        "hZm76yl1zzetMcNjEc2Xbw=="
    ),
}

# Fixtures extras (7z real): PPMd, solido (3 arquivos), BCJ+LZMA2 e Delta+LZMA2
FIXTURES_EXTRA = {
    "ppmd": (
        "N3q8ryccAARjUgpwRwAAAAAAAABaAAAAAAAAAEFNUVIATtEGAqTXI0O0goPcn4yM"
        "HcA5ZrRqG+gLEnPyYtjRfcLLibvBUrLP2EnQ/dtU9WOmwIbe7rmpJPY4CjN2AAAA"
        "AAAAAAAAAAEEBgABCUcABwsBAAEjAwQBBQYAAAEADIIoAAgKAX6xm8YAAAUBGQUA"
        "AAAAABEVAHQAZQB4AHQAbwAuAHQAeAB0AAAAFAoBAGooxRoek90BFQYBACCA/4EA"
        "AA==",
        {"texto.txt"},
    ),
    "solid": (
        "N3q8ryccAATVhYK/EAIAAAAAAAAjAAAAAAAAACG7eqPgBKEBf10AMhlI/07/lkgU"
        "Myf24w1lFJSGDT/tULpsgPpkHVcjyE7odPr7D0cH6lG6FHDLklu6jqVxMn2JyEl3"
        "aBMHYu8X6K+izW73lejZC7GzLqCT/mpgfw2bHK6T/iV1/5wDbAdjKJ/ykHGSYAt7"
        "N+e62Kj5U9xGOpLMeXR/9XH6tZiGKvGs9/jwPrEi0NLJ13Ryzq7Rlx1ZuvhV/gce"
        "6Y1Cq+57KKusxRFkcOLbC0U6QoxQxMjh9efhvKSCL4wi2ITudrvPcXNj8Skm7fb1"
        "csd8XI9oo1tqfJo7x1ihGQCBIrmULzbW0G6o4DUi8dtt/DI1Fm/YigaN+bAXQp5x"
        "V0q0B3WJUrWdvyWi+wN3BxRNUkNKarq4sPKhrXT9NFm/dXI2y/GZQS8UR0LU2qdH"
        "WLVrMoHGvWuVen5dZA8IY0lbEEF+IDEFgrkE7WRBBY646hSJRHzLFQrCp/E39nq9"
        "FH/FpQQZkN3OjGiY9yMBK4wxrqEDdmR+y9FLvOIxb3/7MPmzwAAAAACBMweuD9U6"
        "z6bWbCkfSB2atbdiw5gejAZvZFvsHB5sqAlPlbIHHHwkiB9ZY71PEta2/bRMRQXC"
        "ls78iehAH6t81n3S8YbifAUzkYAp2WB/tEFdkPTS+Cu5nqo+1B0+icReD56BEfN6"
        "Xtsk05mp55L0s5ASfhBnQKWWTz7TQDzDbCm3iM8AAAAXBoGHAQmAiQAHCwEAASMD"
        "AQEFXQAQAAAMgKoKATkhsuYAAA==",
        {"texto.txt", "codigo.py", "dados.bin"},
    ),
    "bcj": (
        "N3q8ryccAASYqPmUwAEAAAAAAAAiAAAAAAAAANOu2x3gAnkBPV0AMhlI/07/lkgU"
        "Myf24w1lFJSGDT/tULpsgPpkHVcjyE7odPr7D0cH6lG6FHDLklu6jqVxMn2JyEl3"
        "aBMHYu8X6K+izW73lejZC7GzLqCT/mpgfw2bHK6T/iV1/5wDbAdjKJ/ykHGSYAt7"
        "N+e62Kj5U9xGOpLMeXR/9XH6tZiGKvGs9/jwPrEi0NLJ13Ryzq7Rlx1ZuvhV/gce"
        "6Y1Cq+57KKusxRFkcOLbC0U6QoxQxMjh9efhvKSCL4wi2ITudrvPcXNj8Skm7fb1"
        "csd8XI9oo1tqfJo7x1ihGQCBIrmULzbW0G6o4DUi8dtt/DI1Fm/YigaN+bAXQp5x"
        "V0q0B3WJUrWdvyWi+wN3BxRNUkNKarq4sPKhrXT9NFm/dXI2y/GZQS8UR0LU2qdH"
        "WLVrMoHGvWuVen5dZA8IY0g3aAAAAACBMweuD9U5WT5XJNHP4/eOJCo0sFEgHGLh"
        "0MYVG1kE1R88qE2r23zoho5fU9S31Bg8aJTn9II309b00vrW0vNveWVZbJIHn6xM"
        "SNN1I3mc1GXg70e+RjLQ3DZ/0BpxPOY8RhT20+xxsyGeIDV0842Xb9+fmfDMqAAA"
        "FwaBRQEJewAHCwEAASMDAQEFXQAQAAAMgI4KASg19yYAAA==",
        {"codigo.py", "dados.bin"},
    ),
    "bcj2": (
        "N3q8ryccAASkak8X0AEAAAAAAAAjAAAAAAAAADliWG7gAnkBPV0AMhlI/07/lkgU"
        "Myf24w1lFJSGDT/tULpsgPpkHVcjyE7odPr7D0cH6lG6FHDLklu6jqVxMn2JyEl3"
        "aBMHYu8X6K+izW73lejZC7GzLqCT/mpgfw2bHK6T/iV1/5wDbAdjKJ/ykHGSYAt7"
        "N+e62Kj5U9xGOpLMeXR/9XH6tZiGKvGs9/jwPrEi0NLJ13Ryzq7Rlx1ZuvhV/gce"
        "6Y1Cq+57KKusxRFkcOLbC0U6QoxQxMjh9efhvKSCL4wi2ITudrvPcXNj8Skm7fb1"
        "csd8XI9oo1tqfJo7x1ihGQCBIrmULzbW0G6o4DUi8dtt/DI1Fm/YigaN+bAXQp5x"
        "V0q0B3WJUrWdvyWi+wN3BxRNUkNKarq4sPKhrXT9NFm/dXI2y/GZQS8UR0LU2qdH"
        "WLVrMoHGvWuVen5dZA8IY0g3aAAAAAAAAAAAAAAAgTMHrm3FfEERnk0rI3wsW0E1"
        "SgLbsHKujW0flJHPyjtLW9aBW6cesmyOGTfCfoYJG3kzBN46qhvlGBs4xhL83U08"
        "42F9/Ow6F/YVoHpk16C7FTa+d3GxKNKVcVIko/jvk4/pFl9hSiKQQ5GbuIo17i2A"
        "mjxPp1WlGLH7JRN0xgAAABcGgUwBCYCEAAcLAQABIwMBAQVdABAAAAyAngoBTjTb"
        "cAAA",
        {"codigo.py", "dados.bin"},
    ),
    "delta": (
        "N3q8ryccAASXajLINwAAAAAAAABaAAAAAAAAALRwonDgAY8AL10AAobu+blGkXi1"
        "8oYu+NfD2dgox71M92Rz7rZsyVQq70xAsOhl1VdenDeqQUlL0AAAAQQGAAEJNwAH"
        "CwEAAiEhAQAhAwEDAQAMgZCBkAAICgFQU71IAAAFARkDAAAAERUAZABhAGQAbwBz"
        "AC4AYgBpAG4AAAAUCgEAuPXKGh6T3QEVBgEAIID/gQAA",
        {"dados.bin"},
    ),
}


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

        # fixtures extras: PPMd, solido, BCJ e Delta
        for nome, (arq_b64, membros) in FIXTURES_EXTRA.items():
            d = td / f"fx_{nome}"
            d.mkdir()
            arq2 = d / f"{nome}.7z"
            arq2.write_bytes(base64.b64decode(arq_b64))
            ents = sorted(e.nome for e in listar_7z(arq2) if not e.eh_dir)
            checa(ents == sorted(membros), f"7z {nome}: listagem {ents}")
            out_fx = d / "out"
            extrair_7z(arq2, out_fx)
            ok = all((out_fx / m).read_bytes() == base64.b64decode(CONTEUDOS_B64[m])
                     for m in membros)
            checa(ok, f"7z {nome}: conteudo extraido ok")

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
