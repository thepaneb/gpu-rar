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

    # variantes de modelo por necessidade
    from gpurar.neural import VARIANTES, resolver_variante
    checa(set(VARIANTES) == {"equilibrado", "texto", "log", "rapido"}, "variantes disponíveis")
    checa(resolver_variante("equilibrado") == {"ctx": 16, "hidden": 64}, "variante equilibrado = 16/64")
    checa(resolver_variante("texto") == {"ctx": 64, "hidden": 128}, "variante texto = 64/128")
    checa(resolver_variante("log") == {"ctx": 32, "hidden": 64}, "variante log = 32/64")
    checa(resolver_variante("rapido") == {"ctx": 8, "hidden": 32}, "variante rapido = 8/32")
    try:
        resolver_variante("nao_existe")
        checa(False, "rejeita variante desconhecida")
    except ValueError as e:
        checa("variante" in str(e).lower(), "rejeita variante desconhecida")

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

    # Golden vector NEUR1 (VER6): bitstream fixo para params fixos.
    # Pin do comportamento experimental; se o formato/modelo mudar, atualize o golden.
    golden_neur1 = bytes.fromhex(
        "4e455552310601010408070000003c00000000000000414e2a415627117d"
        "7a41acea93d9e7584245116fb5798dfeec50"
    )
    golden_data = b"ABCabc123 " * 6
    b1 = compress_neural(golden_data, mode="adaptive", ctx=4, hidden=8, seed=7, lr=0.05)
    checa(b1 == golden_neur1, f"NEUR1 golden: encoder determinístico (len={len(b1)})")
    checa(decompress_neural(golden_neur1, lr=0.05).data == golden_data, "NEUR1 golden: decode ok")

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
            "4E4555314300010110402A000000D0020000000000007B82246ED0FB6A0F"
            "E455CC705880BB74D9B9A36670D40CE0331DEA6A4CE253C2780161E3DB22"
            "24485FD65F5D448B3C4C4A33AAE718EB2D6F66B648B310EE76FA2FEBC14B"
            "9B440788D0C923FE2CF0EC88BD8BA2419941930679A74417EE3F9FAD7B41"
            "3FCE0FF1B963A4930F528BC9918F34AD00389A3EB81E0C1B5DCEAFBFE6D0"
            "3C22EC25C3CE1D44DA1A59E3AD63DBF4E176C867EA903C904DCA610BA31E"
            "7E701B3117175FAF3C3EDEC637EAF11771C7E816025ED775506A8F0C84DF"
            "31F116860252F148F22AED00C584173C633C66D7D4CF02FF539C82419299"
            "4BD37CF34BCED77CC621346736AEDEA44A527B0043EC512B493732274382"
            "E5BBBC73153C0229B5F99315705896A90D08E1F84B0AFFEA61DB72AACE87"
            "661CAEC2A8457A01C7FB85202CA44A2C94BD98884A0AFC5FF9369165F98B"
            "35426DFDB893BF3F0C18A83CA468FDEBF970BCB782EA076941603F167CD7"
            "087CE8B53F3A3F52BB0EC0"
        )
        golden = bytes.fromhex(golden_hex)
        checa(is_neural_c_blob(golden), "NEU1C golden: magic")
        checa(decompress_neural_c(golden) == data_c, "NEU1C golden: decode C ok")
        checa(blob_c == golden, f"NEU1C golden: encoder C determinístico (len={len(blob_c)})")

        # Paridade core codec 31: o blob do exe deve decodificar via DLL do core.
        dll = RAIZ / 'native' / 'gpurar_core.dll'
        if dll.exists():
            import ctypes, struct
            lib = ctypes.CDLL(str(dll))
            lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
            lib.gpurar_core_codec_descomprimir.restype = ctypes.c_int
            lib.gpurar_core_free.restype = None
            lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
            def _mini(codec, orig, filtro=0, nivel=0):
                return struct.pack("<8BQ", 1, codec, nivel, filtro, 0, 0, 0, 0, orig)
            def _decomp31(payload, max_out):
                pp = ctypes.c_void_p(); nn = ctypes.c_uint64(0)
                rc = lib.gpurar_core_codec_descomprimir(31, payload, len(payload), max_out, None, None, ctypes.byref(pp), ctypes.byref(nn))
                if rc != 0:
                    err = lib.gpurar_core_ultimo_erro(); err = err.decode('utf-8','replace') if err else '?'
                    raise RuntimeError(err)
                out = ctypes.string_at(pp, nn.value); lib.gpurar_core_free(pp); return out
            dec_core = _decomp31(_mini(31, len(data_c)) + golden, len(data_c))
            checa(dec_core == data_c, "NEU1C golden: decode via core codec 31 (DLL) ok")
        else:
            print('  PULADO paridade core codec 31 (DLL ausente)')
    else:
        print('  PULADO interop C NEU1C (binario ausente)')

    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
