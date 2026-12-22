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
