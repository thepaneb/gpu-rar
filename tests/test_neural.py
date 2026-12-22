"""Testes do experimento de compressão neural sem perda (preditor + range coding)."""
from __future__ import annotations
import random, subprocess, sys, tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar.neural import compress_neural, decompress_neural  # noqa: E402

falhas = 0


def checa(cond, nome):
    global falhas
    if cond:
        print(f"  OK  {nome}")
    else:
        falhas += 1
        print(f"  FALHOU {nome}")


def main() -> int:
    # roundtrip estático
    data = b"Hello neural compression! " * 20
    blob = compress_neural(data, mode="static", ctx=8, hidden=32, seed=42)
    res = decompress_neural(blob)
    checa(res.data == data and res.mode == "static" and res.nbytes == len(data),
          f"static roundtrip (in={len(data)} out={len(blob)})")

    # roundtrip adaptativo (aprende o padrão)
    blob2 = compress_neural(data, mode="adaptive", ctx=8, hidden=32, seed=42, lr=0.05)
    res2 = decompress_neural(blob2, lr=0.05)
    checa(res2.data == data and len(blob2) < len(data),
          f"adaptive roundtrip e comprime repetição (in={len(data)} out={len(blob2)})")

    # bytes aleatórios (não deve corromper; ratio pode piorar)
    random.seed(0)
    rnd = bytes(random.getrandbits(8) for _ in range(256))
    blob3 = compress_neural(rnd, mode="adaptive", ctx=4, hidden=16, seed=1, lr=0.05)
    res3 = decompress_neural(blob3, lr=0.05)
    checa(res3.data == rnd, f"adaptive roundtrip aleatório (in={len(rnd)} out={len(blob3)})")

    # limite
    try:
        decompress_neural(blob2, limite=10)
        checa(False, "rejeita limite excedido")
    except Exception as e:
        checa("limite" in str(e).lower(), f"rejeita limite excedido ({e})")

    # magic/versão inválidos
    try:
        decompress_neural(b"BAD!!" + blob2[5:])
        checa(False, "rejeita magic inválido")
    except Exception as e:
        checa("magic" in str(e).lower(), f"rejeita magic inválido ({e})")

    # smoke via módulo direto (arquivo pequeno)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "in.bin"
        inp.write_bytes(b"ABCabc123 " * 30)
        cmd = [sys.executable, "-c",
               "import sys; sys.path.insert(0,r'" + str(RAIZ).replace("\\", "\\\\") + "'); "
               "from gpurar.neural import compress_neural,decompress_neural; "
               "d=open(sys.argv[1],'rb').read(); "
               "b=compress_neural(d,mode='adaptive',ctx=4,hidden=16,seed=7,lr=0.05); "
               "open(sys.argv[2],'wb').write(b); "
               "r=decompress_neural(open(sys.argv[2],'rb').read(),lr=0.05); "
               "open(sys.argv[3],'wb').write(r.data); print(len(d),len(b))",
               str(inp), str(td / "out.neur1"), str(td / "out.bin")]
        p = subprocess.run(cmd, capture_output=True, text=True)
        checa(p.returncode == 0 and (td / "out.bin").read_bytes() == inp.read_bytes(),
              f"CLI smoke via python (rc={p.returncode} err={p.stderr.strip()[:120]})")

    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
