"""Testes do experimento de compressão neural sem perda (preditor + range coding)."""
from __future__ import annotations
import os, random, subprocess, sys, tempfile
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

    # interop C (NEU1C) via binario nativo + golden vector
    from gpurar.neural import compress_neural_c, decompress_neural_c, is_neural_c_blob
    exe = RAIZ / 'native' / ('neural1c.exe' if os.name == 'nt' else 'neural1c')
    if exe.exists():
        data_c = b'O rato roeu a roupa do rei de Roma. ' * 20
        blob_c = compress_neural_c(data_c, mode='adaptive', ctx=16, hidden=64, seed=42)
        dec_c = decompress_neural_c(blob_c)
        checa(is_neural_c_blob(blob_c) and dec_c == data_c,
              f'interop C NEU1C roundtrip (in={len(data_c)} out={len(blob_c)})')

        # Golden vector fixo (NEU1C VER1, adaptive, ctx=16, hidden=64, seed=42).
        # Garante paridade/determinismo do encoder C e compatibilidade do decoder.
        golden_hex = (
            "4E4555314300010110402A000000D0020000000000004F1E73901DC6D24C"
            "F40B493BE98C90CF2198F28E4A7A56BA09BDE4A2BB4C5F50ABAFF6707C5D8"
            "6058B6E32B9456D59C32E58F034BE5B04452DA877C6C5EE187934D3ED5A51"
            "1C396D739AFCB1794934427E99FDCE7D9F2019F5E3257F59685062AE2E14D"
            "F815BA8124464414F9D59181862F91320B0095B5497BBC111DBFA4135CDCE"
            "9846288E10D901B407094719C20ED05838CF293FAF90754D693040D3D33305"
            "CBD01F6D3FCEF4D783537F882E283B1D8B62D6093C19A622449A396DDCCF7"
            "E18E9D1AEEB8B3594C8CF89CC4EF92BE03D458979B7BF64360ED84531BA5E"
            "82F3CD014D0DD29F1E6E85199E2E273D4FC4811ABAAD576A1CCBC6ABBE15A"
            "46F743B2E0CFD7763B6A208DA44E4157E1A5B8153C93D90F012C4BAD785A9"
            "987688B186E44F8EA17C2DEBD1977957E263235AF0C5619F3B9D1A4015456"
            "BCD82EDD406C24E185BB39FED95D2867D82ADCF8D2F43AA3ACA682B6E00FB"
            "20FE637C2602B6C77FB7D7C4FE4A85B1EBF9088F5A99CEA570C2E80D6BF19"
            "2C44746AAF56B6E7D601AF6A2CE17F055C3825DD8D2A08EFC5FF83FF80ED9"
            "BC747D95F13A2D584F4483DC0AF9274F779CAF360BC5D30ADF9DB311B1492"
            "2B6772C1E2EC8D693F01C5160A46AB368568490B122659AADC9D8A9E17F4F"
            "DB32F641C14E71AF330B394FE247FFA8AD2D2D03A89993F2E2E0356545F55"
            "65DDA8839AE57B60E1E00874300"
        )
        golden = bytes.fromhex(golden_hex)
        checa(is_neural_c_blob(golden), "NEU1C golden: magic")
        checa(decompress_neural_c(golden) == data_c, "NEU1C golden: decode C ok")
        checa(blob_c == golden, f"NEU1C golden: encoder C determinístico (len={len(blob_c)})")
    else:
        print('  PULADO interop C NEU1C (binario ausente)')

    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
