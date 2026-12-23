"""Testes da Fase 6/Onda 5: produto (codecs/contêineres no Python, perfis,
progresso/cancelamento/limites, daemon, GUI e empacotamento de catálogo).

Valida:
- gpurar.codecs: catálogo (31 codecs, 11 contêineres), aliases, perfis
  rapido/equilibrado/maximo, validação de níveis/filtros, payload/frames,
  contêineres, .gpurar nativo, progresso cooperativo e cancelamento;
- CLI Python: `codecs`, `compress`/`decompress` com --algoritmo/--nivel/
  --filtro/--perfil/--motor, `codec`, `container`, `zip`/`unzip`, `inflate`,
  JSON, progresso e --limite-mib;
- daemon: comandos `codecs`/`codec`/`container`, perfis e cancelamento de
  compressão nativa;
- GUI Python: opções de perfil/algoritmo/nível/filtro/limite e linha de log
  reportando codec/nível;
- ZIP métodos 12/14/93 na CLI Python.

Uso: .venv\\Scripts\\python.exe tests\\test_produto.py
"""

from __future__ import annotations

import contextlib
import ctypes
import io
import json
import lzma
import sys
import tempfile
import threading
import time
import zipfile
import zlib
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpurar import cli, codecs, ops, zipmod  # noqa: E402
from test_formatos import zip_single_entry  # noqa: E402


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    if not codecs.disponivel():
        print(f"PULADO: {codecs.motivo_indisponivel()}")
        return 0

    rng_data = (b"gpu-rar Fase 6 Onda 5: produto, codecs, perfis e containers! " * 45 +
                b"0123456789abcdefghijklmnopqrstuvwxyz\n" * 15 + bytes(range(256)) * 4)
    pequeno = rng_data[:3000]

    print("[gpurar.codecs: catálogo, perfis e validação]")
    cs = codecs.listar_codecs()
    checa(len(cs) == 32 and all("nome" in c and "estado" in c for c in cs),
          f"catálogo com {len(cs)} codecs")
    implementados = {c["id"] for c in cs if c["implementado"]}
    checa(implementados == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18,
                            19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31},
          "implementados incluem Ondas 0..4 + neural1c (IDs 1..10,12..31)")
    conts = codecs.listar_containers()
    checa([c["nome"] for c in conts] == ["gzip", "bzip2", "xz", "lzma", "zstd", "brotli",
                                         "lz4", "lzfse", "z", "zpaq", "lzh"],
          "11 contêineres standalone listados")
    checa(codecs.resolver_algoritmo("lzh") == 28 and codecs.resolver_algoritmo("28") == 28 and
          codecs.resolver_algoritmo(17) == 17 and codecs.id_por_nome("zstd") == 17 and
          codecs.nome_por_id(20) == "lzma2",
          "resolução nome/ID")
    for nome, alg, nv in (("rapido", 3, 0), ("equilibrado", 17, 3), ("maximo", 20, 9)):
        p = codecs.resolver_perfil(nome)
        checa(p["algoritmo"] == alg and p["nivel"] == nv and p["filtro"] == 0,
              f"perfil {nome} -> algoritmo {alg} nível {nv}")
    checa(codecs.normalizar_filtro("delta") == 1 and codecs.normalizar_filtro("bcj") == 2 and
          codecs.normalizar_filtro("shuffle4") == 3 and codecs.nome_filtro(2) == "bcj",
          "filtros nomes/IDs")
    erros = 0
    for caso in (
        lambda: codecs.resolver_algoritmo("nao_existe"),
        lambda: codecs.resolver_perfil("turbo"),
        lambda: codecs.validar_opcoes(28, 1, 0),
        lambda: codecs.validar_opcoes(17, 20, 0),
        lambda: codecs.validar_opcoes(17, 3, 4),
        lambda: codecs.validar_opcoes(11, 0, 0),
        lambda: codecs.comprimir_frame(17, b"x"),
        lambda: codecs.container_comprimir("nao_existe", b"x"),
    ):
        try:
            caso()
        except Exception:  # noqa: BLE001
            erros += 1
    checa(erros == 8, "8 validações/erros esperados rejeitados")

    print("[gpurar.codecs: payload/frames/contêineres e .gpurar nativo]")
    for c in cs:
        cid = c["id"]
        if not c["implementado"] or cid < 3:
            continue
        try:
            pl = codecs.comprimir_payload(cid, pequeno)
            ok = codecs.descomprimir_payload(cid, pl, len(pequeno)) == pequeno
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"    erro codec {cid}: {e}")
        checa(ok, f"codec {cid} {c['nome']}: payload roundtrip")
    for fid, fnome in ((3, "lz4"), (4, "snappy")):
        fr = codecs.comprimir_frame(fid, pequeno)
        checa(codecs.descomprimir_frame(fid, fr, len(pequeno)) == pequeno and
              fr[:4] in (b"\x04\x22\x4d\x18", b"\xff\x06\x00\x00") or
              codecs.descomprimir_frame(fid, fr, len(pequeno)) == pequeno,
              f"frame {fnome}: roundtrip")
    for cont in conts:
        cid = cont["id"]
        try:
            blob = codecs.container_comprimir(cid, pequeno)
            ok = codecs.container_descomprimir(cid, blob, len(pequeno)) == pequeno
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"    erro container {cid}: {e}")
        checa(ok, f"container {cid} {cont['nome']}: roundtrip")
    # progresso cooperativo e cancelamento nativo
    evs: list[tuple[int, int]] = []
    blob = codecs.comprimir_gpurar(bytes(200_000), 40_000, algoritmo=3,
                                   progresso=lambda f, t: evs.append((f, t)))
    checa(len(evs) >= 4 and evs[-1][0] == 200_000 and
          codecs.descomprimir_gpurar(blob) == bytes(200_000),
          f"compress_gpurar com progresso ({len(evs)} eventos)")

    class Parar(Exception):
        pass

    chamou = [0]

    def cb_parar(f, t):
        chamou[0] += 1
        if chamou[0] >= 1:
            raise Parar("cancelado")

    try:
        codecs.comprimir_gpurar(bytes(400_000), 20_000, algoritmo=17, nivel=3,
                                progresso=cb_parar)
        cancelou = False
    except Parar:
        cancelou = True
    except Exception:  # noqa: BLE001
        cancelou = False
    checa(cancelou and chamou[0] >= 1, "cancelamento nativo interrompe a compressão")
    checa(codecs.comprimir_gpurar(b"abc" * 1000, 100_000, algoritmo=3) and
          codecs.descomprimir_gpurar(codecs.comprimir_gpurar(b"abc" * 1000, 100_000,
                                                             algoritmo=3)) == b"abc" * 1000,
          "operação nativa funciona após cancelamento (flag limpa)")
    # wrapper com a DLL CUDA (usar_cuda=True): alias de simbolos gpurar_cuda_*
    suf = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
    cuda_path = RAIZ / "native" / f"gpurar_cuda{suf}"
    disp_cuda = False
    if cuda_path.exists():
        try:
            probe = ctypes.CDLL(str(cuda_path))
            probe.gpurar_cuda_disponivel.restype = ctypes.c_int
            disp_cuda = probe.gpurar_cuda_disponivel() == 1
        except Exception:  # noqa: BLE001
            disp_cuda = False
    if disp_cuda:
        dados_cu = (b"gpu-rar wrapper CUDA LZVN em lote " * 7000 +
                    bytes(range(256)) * 100)
        try:
            b_cu = codecs.comprimir_gpurar(dados_cu, 32 * 1024, algoritmo=25,
                                           usar_cuda=True)
            ok_cu = (codecs.descomprimir_gpurar(b_cu, usar_cuda=True) == dados_cu and
                     codecs.descomprimir_gpurar(b_cu) == dados_cu)
        except Exception as e:  # noqa: BLE001
            ok_cu = False
            print(f"    wrapper usar_cuda=True: {e}")
        checa(ok_cu, "wrapper codecs usar_cuda=True (LZVN em lote) CPU/CUDA roundtrip")
        # filtros e CRC na GPU para codecs modernos (buffers >= 256 KiB)
        dados_f = (b"gpu-rar filtros e CRC na GPU: delta, BCJ x86, shuffle4; Zstd, LZMA2/xz; "
                   b"texto repetitivo e estruturado. " * 4000)
        dados_f = (dados_f + bytes(range(256)) * 800 +
                   b"\x90\xE8\x10\x00\x00\x00\xE9\xF0\xFF\xFF\xFF\x90" * 1200)[:320000]
        try:
            ok_filtros = True
            for f in (0, 1, 2, 3):
                p_cpu = codecs.comprimir_payload(17, dados_f, nivel=3, filtro=f,
                                                 usar_cuda=False)
                p_gpu = codecs.comprimir_payload(17, dados_f, nivel=3, filtro=f,
                                                 usar_cuda=True)
                d_gpu = codecs.descomprimir_payload(17, p_gpu, max_out=len(dados_f),
                                                    usar_cuda=True)
                if p_cpu != p_gpu or d_gpu != dados_f:
                    ok_filtros = False
                    break
            checa(ok_filtros, "wrapper CUDA: Zstd + filtros delta/BCJ/shuffle = CPU "
                              "(bytes identicos e roundtrip)")
            p20_cpu = codecs.comprimir_payload(20, dados_f, nivel=6, filtro=0,
                                               usar_cuda=False)
            p20_gpu = codecs.comprimir_payload(20, dados_f, nivel=6, filtro=0,
                                               usar_cuda=True)
            d20_gpu = codecs.descomprimir_payload(20, p20_gpu, max_out=len(dados_f),
                                                  usar_cuda=True)
            d20_cpu = codecs.descomprimir_payload(20, p20_cpu, max_out=len(dados_f),
                                                  usar_cuda=False)
            checa(p20_cpu == p20_gpu and d20_gpu == dados_f and d20_cpu == dados_f and
                  lzma.decompress(p20_gpu[16:]) == dados_f,
                  "wrapper CUDA: xz/LZMA2 CRC64 GPU == CPU e stdlib lzma decodifica")
            p20_f_cpu = codecs.comprimir_payload(20, dados_f, nivel=6, filtro=2,
                                                 usar_cuda=False)
            p20_f_gpu = codecs.comprimir_payload(20, dados_f, nivel=6, filtro=2,
                                                 usar_cuda=True)
            checa(p20_f_cpu == p20_f_gpu and
                  codecs.descomprimir_payload(20, p20_f_gpu, max_out=len(dados_f),
                                              usar_cuda=True) == dados_f,
                  "wrapper CUDA: xz/LZMA2 + filtro BCJ (GPU) == CPU")
            # .gpurar chunk 1 MiB: CRC32 de chunks >= 256 KiB via GPU
            b_g = codecs.comprimir_gpurar(dados_f, 1 << 20, algoritmo=25,
                                          usar_cuda=True)
            checa(codecs.descomprimir_gpurar(b_g, usar_cuda=True) == dados_f and
                  codecs.descomprimir_gpurar(b_g) == dados_f,
                  "wrapper CUDA: .gpurar LZVN chunk 1 MiB com CRC32 GPU roundtrip")
        except Exception as e:  # noqa: BLE001
            print(f"    wrapper CUDA filtros/CRC: {e}")
            checa(False, "wrapper CUDA: filtros e CRC32/CRC64 em codecs modernos")
    else:
        print("  OK  wrapper usar_cuda=True pulado (gpurar_cuda/device ausente)")

    print("[CLI Python: codecs, perfis, codec/container, progresso e limites]")

    def rodar(argv: list[str]):
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            rc = cli.main(list(argv))
        return rc, so.getvalue(), se.getvalue()

    def rodar_json(argv: list[str]):
        rc, out, err = rodar(argv + ["--json"])
        try:
            j = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except Exception:  # noqa: BLE001
            j = {"_raw": out}
        return rc, j, err

    rc, out, _ = rodar(["codecs", "--json"])
    jc = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    checa(rc == 0 and jc.get("ok") is True and jc.get("total") == 32 and
          len(jc.get("containers", [])) == 11 and
          set(jc.get("perfis", {})) == {"rapido", "equilibrado", "maximo"},
          "CLI codecs --json: 31 codecs, 11 contêineres e 3 perfis")
    rc, out, _ = rodar(["codecs"])
    checa(rc == 0 and "lzh" in out and "gzip" in out and "maximo" in out,
          "CLI codecs (texto) lista catálogo/perfis")

    with tempfile.TemporaryDirectory(prefix="gpurar_prod_") as td:
        d = Path(td)
        entrada = d / "entrada.bin"
        entrada.write_bytes(rng_data)
        for perfil, nome, alg in (("rapido", "lz4", 3), ("equilibrado", "zstd", 17),
                                  ("maximo", "lzma2", 20)):
            g = d / f"{perfil}.gpurar"
            o = d / f"{perfil}.out"
            rc, j1, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                                    "--perfil", perfil, "--device", "cpu"])
            inf = codecs.info_gpurar(g.read_bytes() if g.exists() else b"")
            rc2, j2, _ = rodar_json(["decompress", str(g), "-o", str(o),
                                     "--device", "cpu"])
            checa(rc == 0 and j1.get("ok") is True and j1.get("codec") == nome and
                  j1.get("algoritmo") == alg and inf.get("algoritmo") == alg and
                  rc2 == 0 and j2.get("ok") is True and j2.get("codec") == nome and
                  o.read_bytes() == rng_data,
                  f"CLI perfil {perfil}: {nome} (alg {alg}) roundtrip + JSON")
        # overlays explícitos sobre perfil e erro de nível/filtro
        g = d / "over.gpurar"
        rc, j, _ = rodar_json(["compress", str(entrada), "-o", str(g),
                               "--perfil", "maximo", "--algoritmo", "zstd",
                               "--nivel", "7", "--filtro", "delta", "--device", "cpu"])
        inf = codecs.info_gpurar(g.read_bytes() if g.exists() else b"")
        checa(rc == 0 and j.get("codec") == "zstd" and j.get("nivel") == 7 and
              j.get("filtro") == "delta" and inf.get("codec") == "zstd" and
              inf.get("nivel") == 7 and inf.get("filtro") == 1,
              "CLI compress: --algoritmo/--nivel/--filtro sobrepõem o perfil")
        for argv, trecho in (
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "nao_existe"], "desconhecido"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "zstd", "--nivel", "20"], "n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "rle", "--nivel", "1"], "n"),
            (["compress", str(entrada), "-o", str(d / "x"), "--algoritmo", "alg2", "--filtro", "delta"], "filtro"),
            (["decompress", str(d / "nao_existe.gpurar")], "no such file"),
        ):
            rc, j, _ = rodar_json(argv)
            e = j.get("erro", "").lower()
            checa(rc != 0 and j.get("ok") is False and
                  (trecho in e or (trecho == "filtro" and ("filtro" in e or "n" in e))),
                  f"CLI erro esperado ({trecho}): {j.get('erro', '')[:60]}")
        # progresso no compress nativo
        g = d / "prog.gpurar"
        rc, out, err = rodar(["compress", str(entrada), "-o", str(g),
                              "--perfil", "rapido", "--chunk-mib", "0.05",
                              "--progresso", "--device", "cpu", "--json"])
        evs_lin = []
        for linha in err.splitlines():
            if linha.strip():
                try:
                    evs_lin.append(json.loads(linha))
                except Exception:
                    pass
        checa(rc == 0 and len(evs_lin) >= 2 and
              all(e.get("evento") == "progresso" for e in evs_lin) and
              evs_lin[-1].get("feito") == len(rng_data),
              f"CLI compress --progresso nativo: {len(evs_lin)} eventos")
        # limite de expansão
        zeros = d / "zeros.bin"
        zeros.write_bytes(bytes(1_500_000))
        gz = d / "zeros.gpurar"
        rc, _, _ = rodar_json(["compress", str(zeros), "-o", str(gz),
                               "--perfil", "rapido", "--device", "cpu"])
        rc2, j2, _ = rodar_json(["decompress", str(gz), "-o", str(d / "zeros.out"),
                                 "--limite-mib", "1", "--device", "cpu"])
        checa(rc == 0 and rc2 != 0 and j2.get("ok") is False and
              "limite" in j2.get("erro", "").lower(),
              "CLI decompress --limite-mib 1 rejeita expansão de 1,5 MiB")
        # inflate --limite-mib
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        raw = co.compress(bytes(1_200_000)) + co.flush()
        raf = d / "x.deflate"
        raf.write_bytes(raw)
        rc, j, _ = rodar_json(["inflate", str(raf), "--limite-mib", "1",
                               "-o", str(d / "x.out")])
        checa(rc != 0 and j.get("ok") is False and "limite" in j.get("erro", "").lower(),
              "CLI inflate --limite-mib 1 rejeita expansão")

        print("[CLI Python: codec, container, zip/unzip e métodos ZIP extras]")
        # codec payload + filtro + frame (com --device/--motor)
        ent_peq = d / "peq.bin"
        ent_peq.write_bytes(pequeno)
        for alg, filtro, frame in (("lzh", "shuffle", False), ("lzma2", "delta", False),
                                   ("lz4", "none", True), ("snappy", "none", True)):
            p = d / f"c_{alg}.bin"
            o = d / f"c_{alg}.out"
            rc, j1, _ = rodar_json(["codec", "compress", str(ent_peq), "-o", str(p),
                                    "--algoritmo", alg, "--filtro", filtro,
                                    "--device", "cpu"] +
                                   (["--frame"] if frame else []))
            args = ["codec", "decompress", str(p), "-o", str(o), "--algoritmo", alg,
                    "--device", "cpu"] + \
                   (["--frame"] if frame else [])
            rc2, j2, _ = rodar_json(args)
            checa(rc == 0 and rc2 == 0 and j1.get("ok") is True and j2.get("ok") is True and
                  j1.get("formato") == ("frame" if frame else "payload") and
                  j1.get("device") == "cpu" and j1.get("motor") == "nativo_cpu" and
                  j2.get("device") == "cpu" and
                  o.read_bytes() == pequeno,
                  f"CLI codec {alg} {'frame' if frame else 'payload/filtro '+filtro} roundtrip + device cpu")
        if disp_cuda:
            p = d / "c_cuda.bin"
            o = d / "c_cuda.out"
            rc, j1, _ = rodar_json(["codec", "compress", str(ent_peq), "-o", str(p),
                                    "--algoritmo", "zstd", "--nivel", "3",
                                    "--device", "cuda"])
            rc2, j2, _ = rodar_json(["codec", "decompress", str(p), "-o", str(o),
                                     "--algoritmo", "zstd", "--motor", "cuda"])
            checa(rc == 0 and rc2 == 0 and j1.get("device") == "cuda" and
                  j1.get("motor") == "nativo_cuda" and j2.get("device") == "cuda" and
                  o.read_bytes() == pequeno,
                  "CLI codec --device/--motor cuda (wrapper CUDA) roundtrip")
        rc, j, _ = rodar_json(["codec", "compress", str(ent_peq), "-o", str(d / "x"),
                               "--algoritmo", "lz4", "--device", "invalido"])
        checa(rc != 0 and j.get("ok") is False and "device" in j.get("erro", "").lower(),
              "CLI codec --device inválido rejeitado")
        rc, j, _ = rodar_json(["codec", "decompress", str(d / "c_lzh.bin"),
                               "-o", str(d / "x"), "--algoritmo", "lzh",
                               "--limite-mib", "0.0001"])
        checa(rc != 0 and j.get("ok") is False, "CLI codec --limite-mib pequeno rejeita")
        rc, j, _ = rodar_json(["codec", "compress", str(ent_peq), "-o", str(d / "x"),
                               "--algoritmo", "lzh", "--frame"])
        checa(rc != 0 and j.get("ok") is False and "frame" in j.get("erro", "").lower(),
              "CLI codec: --frame rejeitado para lzh")
        # containers (todos os formatos)
        for cont in conts:
            nome = cont["nome"]
            ext = {"gzip": "gz", "bzip2": "bz2", "zstd": "zst", "brotli": "br",
                   "z": "Z"}.get(nome, nome)
            arq = d / f"cont_{nome}.{ext}"
            out = d / f"cont_{nome}.out"
            rc, j1, _ = rodar_json(["container", "compress", str(ent_peq), "-o", str(arq),
                                    "--formato", nome, "--device", "cpu"])
            rc2, j2, _ = rodar_json(["container", "decompress", str(arq), "-o", str(out),
                                     "--formato", "auto", "--device", "cpu"])
            checa(rc == 0 and rc2 == 0 and j1.get("ok") is True and j2.get("ok") is True and
                  j1.get("formato") == nome and j2.get("formato") == nome and
                  j1.get("device") == "cpu" and j2.get("device") == "cpu" and
                  out.read_bytes() == pequeno,
                  f"CLI container {nome}: compress/decompress + JSON + device cpu")
        rc, j, _ = rodar_json(["container", "compress", str(ent_peq),
                               "-o", str(d / "auto.foo"), "--formato", "auto"])
        checa(rc != 0 and j.get("ok") is False and "formato" in j.get("erro", "").lower(),
              "CLI container: extensão desconhecida rejeitada")
        rc, j, _ = rodar_json(["container", "compress", str(ent_peq),
                               "-o", str(d / "x.zst"), "--formato", "zstd",
                               "--nivel", "20"])
        checa(rc != 0 and j.get("ok") is False and "n" in j.get("erro", "").lower(),
              "CLI container: nível inválido rejeitado")
        rc, j, _ = rodar_json(["container", "compress", str(ent_peq),
                               "-o", str(d / "auto.zst"), "--formato", "auto",
                               "--progresso"])
        out = d / "auto.zst.out"
        rc2, j2, _ = rodar_json(["container", "decompress", str(d / "auto.zst"),
                                 "-o", str(out), "--formato", "auto"])
        checa(rc == 0 and rc2 == 0 and out.read_bytes() == pequeno,
              "CLI container: auto pela extensão e magic")
        # zip com progresso e unzip com limite
        f1 = d / "z1.txt"
        f2 = d / "z2.bin"
        f1.write_bytes(rng_data[:4000])
        f2.write_bytes(rng_data[4000:9000])
        zp = d / "a.zip"
        rc, out, err = rodar(["zip", str(f1), str(f2), "-o", str(zp),
                              "--device", "cpu", "--progresso", "--json"])
        evz = []
        for linha in err.splitlines():
            if linha.strip():
                try:
                    evz.append(json.loads(linha))
                except Exception:
                    pass
        ext = d / "unz"
        rc2, out2, err2 = rodar(["unzip", str(zp), "-o", str(ext),
                                 "--device", "cpu", "--progresso", "--json"])
        evu = []
        for linha in err2.splitlines():
            if linha.strip():
                try:
                    evu.append(json.loads(linha))
                except Exception:
                    pass
        checa(rc == 0 and rc2 == 0 and len(evz) >= 2 and len(evu) >= 2 and
              (ext / "z1.txt").read_bytes() == f1.read_bytes() and
              (ext / "z2.bin").read_bytes() == f2.read_bytes(),
              f"CLI zip/unzip --progresso: {len(evz)}/{len(evu)} eventos + roundtrip")
        zbig = d / "big.zip"
        rc, _, _ = rodar(["zip", str(zeros), "-o", str(zbig), "--device", "cpu"])
        rc2, j2, _ = rodar_json(["unzip", str(zbig), "-o", str(d / "unz_big"),
                                 "--limite-mib", "1", "--device", "cpu"])
        checa(rc == 0 and rc2 != 0 and j2.get("ok") is False and
              "limite" in j2.get("erro", "").lower(),
              "CLI unzip --limite-mib 1 rejeita ZIP de 1,5 MiB")
        # ZIP métodos 12/14/93 via CLI Python unzip
        for comp_t, nome in ((zipfile.ZIP_BZIP2, "bz2"), (zipfile.ZIP_LZMA, "lzma")):
            bio = io.BytesIO()
            with zipfile.ZipFile(bio, "w", compression=comp_t) as zf:
                zf.writestr("m.txt", pequeno)
            mz = d / f"met_{nome}.zip"
            mz.write_bytes(bio.getvalue())
            od = d / f"out_{nome}"
            rc, j, _ = rodar_json(["unzip", str(mz), "-o", str(od), "--device", "cpu"])
            checa(rc == 0 and j.get("ok") is True and
                  (od / "m.txt").read_bytes() == pequeno,
                  f"CLI Python unzip método {nome}")
        comp_z = codecs.container_comprimir("zstd", pequeno)
        mz = d / "met_zstd.zip"
        mz.write_bytes(zip_single_entry("m.txt", 93, comp_z, pequeno))
        od = d / "out_zstd"
        rc, j, _ = rodar_json(["unzip", str(mz), "-o", str(od), "--device", "cpu"])
        checa(rc == 0 and j.get("ok") is True and (od / "m.txt").read_bytes() == pequeno,
              "CLI Python unzip método 93 (Zstandard)")

    print("[GUI Python: opções de codec/perfil e linha de log]")
    from gpurar import gui
    opcoes_fake = {"device": "cpu", "streams": 1, "parsing": "guloso", "podar": 3,
                   "iteracoes": 3, "workers": 0, "chunk_mib": 0.5, "perfil": "maximo",
                   "algoritmo": "20", "nivel": 9, "filtro": "delta", "limite_mib": 256}
    pc = gui.App._params_job({"comando": "compress", "params": {"entrada": "in", "saida": "out"}},
                             opcoes_fake)
    pd = gui.App._params_job({"comando": "decompress", "params": {"entrada": "in", "saida": "out"}},
                             opcoes_fake)
    pu = gui.App._params_job({"comando": "unzip", "params": {"entrada": "in.zip", "saida": "out"}},
                             opcoes_fake)
    checa(pc.get("algoritmo") == "20" and pc.get("nivel") == 9 and
          pc.get("filtro") == "delta" and pc.get("perfil") == "maximo" and
          pd.get("limite_mib") == 256 and pu.get("limite_mib") == 256 and
          "--perfil" not in (gui.App._params_job(
              {"comando": "decompress", "params": {"entrada": "in"}}, opcoes_fake)),
          "GUI _params_job propaga perfil/algoritmo/nível/filtro/limite")
    linha = gui.App._linha_log({"comando": "compress"},
                               {"comando": "compress", "entrada": "in", "saida": "out",
                                "entrada_bytes": 10, "saida_bytes": 5, "razao": 2.0,
                                "mib_s": 1.0, "tempo_ms": 1.0, "device": "cpu",
                                "codec": "zstd", "nivel": 3, "filtro": "delta"})
    checa("codec zstd" in linha and ("nível 3" in linha or "nivel 3" in linha.lower()) and "delta" in linha,
          "GUI _linha_log reporta codec/nível/filtro")
    # Novas operações da GUI Tk: codec payload/frame e contêiner standalone
    opcoes_fmt = dict(opcoes_fake, formato="zstd", frame=True)
    for op, base, acao in (("codec_compress", "codec", "compress"),
                           ("codec_decompress", "codec", "decompress"),
                           ("container_compress", "container", "compress"),
                           ("container_decompress", "container", "decompress")):
        pj = {"op": op, "comando": base, "acao": acao,
              "params": {"entrada": "in", "saida": "out", "acao": acao}}
        r = gui.App._params_job(pj, opcoes_fmt)
        if op == "codec_compress":
            ok = (r.get("acao") == "compress" and r.get("algoritmo") == "20" and
                  r.get("nivel") == 9 and r.get("filtro") == "delta" and
                  r.get("frame") is True and r.get("device") == "cpu")
        elif op == "codec_decompress":
            ok = (r.get("acao") == "decompress" and r.get("algoritmo") == "20" and
                  r.get("frame") is True and r.get("limite_mib") == 256 and
                  r.get("device") == "cpu")
        elif op == "container_compress":
            ok = (r.get("acao") == "compress" and r.get("formato") == "zstd" and
                  r.get("nivel") == 9 and r.get("device") == "cpu")
        else:
            ok = (r.get("acao") == "decompress" and r.get("formato") == "zstd" and
                  r.get("limite_mib") == 256 and r.get("device") == "cpu")
        checa(ok, f"GUI _params_job {op} propaga ação/formato/algoritmo/frame/limite/device")
    p_tar = gui.App._params_job({"op": "tar", "comando": "tar",
                                 "params": {"entradas": ["in"], "saida": "out.tar.zst"}},
                                opcoes_fmt)
    p_untar = gui.App._params_job({"op": "untar", "comando": "untar",
                                   "params": {"entrada": "out.tar.zst", "saida": "dir"}},
                                  opcoes_fmt)
    checa(p_tar.get("formato") == "zstd" and p_tar.get("nivel") == 9 and
          p_untar.get("formato") == "zstd" and p_untar.get("limite_mib") == 256,
          "GUI _params_job tar/untar propaga formato/nível/limite")
    saidas_ok = (
        gui._saida_sugerida("codec_compress", r"C:\dado\a.bin").endswith("a.bin.codec") and
        gui._saida_sugerida("codec_compress", r"C:\dado\a.bin", frame=True).endswith("a.bin.frame") and
        gui._saida_sugerida("codec_decompress", r"C:\dado\a.bin.frame").endswith("a.bin") and
        gui._saida_sugerida("container_compress", r"C:\dado\a.bin", "zstd").endswith("a.bin.zst") and
        gui._saida_sugerida("container_decompress", r"C:\dado\a.bin.zst").endswith("a.bin") and
        gui._saida_sugerida("tar", r"C:\dado\a.bin", "zstd").endswith("a.bin.tar.zst")
    )
    checa(saidas_ok, "GUI _saida_sugerida codec/contêiner/tar extensões")
    lc = gui.App._linha_log({"comando": "codec"},
                            {"comando": "codec", "entrada": "in", "saida": "p.bin",
                             "codec": "zstd", "formato": "frame", "nivel": 3,
                             "filtro": "none", "razao": 2.0, "mib_s": 10.0,
                             "tempo_ms": 1.0, "device": "cpu"})
    lcont = gui.App._linha_log({"comando": "container"},
                               {"comando": "container", "entrada": "in", "saida": "a.zst",
                                "formato": "zstd", "nivel": 3, "razao": 2.0,
                                "mib_s": 10.0, "tempo_ms": 1.0, "device": "cpu"})
    checa("codec zstd" in lc and "frame" in lc and
          "contêiner zstd" in lcont, "GUI _linha_log codec/contêiner")
    ops_ui = {c for c, _r in gui._OPERACOES}
    checa({"codec_compress", "codec_decompress", "container_compress",
           "container_decompress"} <= ops_ui and
          gui._BASE_OP["codec_compress"] == ("codec", "compress") and
          gui._BASE_OP["container_decompress"] == ("container", "decompress"),
          "GUI catálogo de operações inclui codec/contêiner")

    print("[daemon: codecs/codec/container/perfis e cancelamento nativo]")
    from gpurar import daemon_client as dc
    with tempfile.TemporaryDirectory(prefix="gpurar_prod_daem_") as td:
        d = Path(td)
        disc = d / "disc.json"
        entrada = d / "entrada.bin"
        entrada.write_bytes(rng_data)
        try:
            info = dc.garantir_daemon(discovery=disc, timeout=15.0)
            checa(bool(info.get("ok")), "daemon iniciado para a suíte")
            r = dc.executar("codecs", {}, discovery=disc)
            checa(r.get("ok") is True and r.get("total") == 32 and
                  len(r.get("containers", [])) == 11 and
                  set(r.get("perfis", {})) == {"rapido", "equilibrado", "maximo"},
                  "daemon codecs: catálogo completo")
            r = dc.executar("compress", {"entrada": str(entrada), "saida": str(d / "a.gpurar"),
                                          "device": "cpu", "perfil": "equilibrado"},
                            discovery=disc)
            r2 = dc.executar("decompress", {"entrada": str(d / "a.gpurar"),
                                             "saida": str(d / "a.out"), "device": "cpu"},
                             discovery=disc)
            checa(r.get("ok") is True and r.get("codec") == "zstd" and
                  r2.get("ok") is True and r2.get("codec") == "zstd" and
                  (d / "a.out").read_bytes() == rng_data,
                  "daemon compress/decompress com perfil equilibrado")
            r = dc.executar("codec", {"acao": "compress", "entrada": str(entrada),
                                      "saida": str(d / "p.bin"), "algoritmo": "lzh",
                                      "filtro": "delta"},
                            discovery=disc)
            r2 = dc.executar("codec", {"acao": "decompress", "entrada": str(d / "p.bin"),
                                       "saida": str(d / "p.out"), "algoritmo": "lzh"},
                             discovery=disc)
            checa(r.get("ok") is True and r2.get("ok") is True and
                  (d / "p.out").read_bytes() == rng_data,
                  "daemon codec lzh payload/filtro roundtrip")
            r = dc.executar("container", {"acao": "compress", "entrada": str(entrada),
                                          "saida": str(d / "c.zst"), "formato": "auto",
                                          "nivel": 3}, discovery=disc)
            r2 = dc.executar("container", {"acao": "decompress", "entrada": str(d / "c.zst"),
                                           "saida": str(d / "c.out"), "formato": "auto"},
                             discovery=disc)
            checa(r.get("ok") is True and r.get("formato") == "zstd" and
                  r2.get("ok") is True and (d / "c.out").read_bytes() == rng_data,
                  "daemon container zstd roundtrip")
            # cancelar compressão nativa em andamento
            evs: list[dict] = []
            res_c: dict = {}
            grande = d / "cancel_in.bin"
            grande.write_bytes((rng_data * 1000)[:8_000_000])

            def rodar_cancel():
                res_c["r"] = dc.executar(
                    "compress", {"entrada": str(grande), "saida": str(d / "cancel.gpurar"),
                                 "device": "cpu", "perfil": "maximo", "chunk_mib": 0.05},
                    progresso=lambda e: evs.append(e), discovery=disc, id="cancel-o5")

            def pedir_cancel():
                t0 = time.time()
                while not evs and time.time() - t0 < 10:
                    time.sleep(0.002)
                dc.cancelar("cancel-o5", discovery=disc)

            t1 = threading.Thread(target=rodar_cancel)
            t2 = threading.Thread(target=pedir_cancel)
            t1.start(); t2.start(); t1.join(30); t2.join(30)
            rr = res_c.get("r", {})
            checa(rr.get("ok") is False and rr.get("erro") == "cancelado" and len(evs) >= 1,
                  f"daemon cancelar interrompe compressão nativa ({len(evs)} evento(s))")
            r = dc.executar("ping", {}, discovery=disc)
            checa(r.get("ok") is True, "daemon segue ativo após cancelamento nativo")
        finally:
            try:
                dc.encerrar_daemon(disc)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)

    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
