"""Interface de linha de comando do gpu-rar.

Imports pesados (torch/arquivo/bench/deflate/zipmod) são preguiçosos:
``--help``, ``--json`` leve e o lançamento da GUI não carregam o PyTorch.
Todos os comandos aceitam ``--json`` (exceto ``bench``/``gui``), imprimindo
uma única linha JSON com o resultado — útil para GUI/automação.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

__version__ = "0.2.0"
_COMANDOS = ("bench", "compress", "decompress", "deflate", "inflate", "zip",
             "unzip", "gui")


def _device(nome: str) -> str:
    if nome == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return nome


def _emitir(args: argparse.Namespace, texto: str, obj: dict) -> None:
    if getattr(args, "json", False):
        print(json.dumps(obj, ensure_ascii=False))
    elif texto:
        print(texto)


def _add_json(p: argparse.ArgumentParser) -> None:
    p.add_argument("--json", action="store_true",
                   help="imprime uma linha JSON com o resultado (para automação)")


def _add_progresso(p: argparse.ArgumentParser) -> None:
    p.add_argument("--progresso", action="store_true",
                   help="emite linhas JSON de progresso no stderr (feito/total/pct)")


def _progresso(args: argparse.Namespace, comando: str):
    if not getattr(args, "progresso", False):
        return None

    def cb(feito: int, total: int) -> None:
        pct = 100.0 if total <= 0 else 100.0 * feito / total
        print(json.dumps({"evento": "progresso", "comando": comando,
                          "feito": int(feito), "total": int(total),
                          "pct": round(pct, 1)}, ensure_ascii=False),
              file=sys.stderr, flush=True)
    return cb


def _add_bench_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--datasets", default="texto,logs,json,dna,f32,aleatorio",
                   help="lista separada por vírgula (texto, logs, json, dna, f32, aleatorio)")
    p.add_argument("--sizes", default="1,8", help="tamanhos em MiB, separados por vírgula")
    p.add_argument("--devices", default="auto", help="auto, cpu, cuda ou 'cpu,cuda'")
    p.add_argument("--reps", type=int, default=5, help="repetições por medição (mediana)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=1,
                   help="threads da CPU (0 = padrão do PyTorch)")
    p.add_argument("--max-bwt-mib", type=float, default=4.0,
                   help="tamanho máximo para rodar a BWT (é O(n log n) por rodada de sort)")
    p.add_argument("--max-mtf-mib", type=float, default=2.0,
                   help="tamanho máximo para rodar o MTF (é O(n * alfabeto))")
    p.add_argument("--max-lz-mib", type=float, default=1.0,
                   help="tamanho máximo para rodar o LZ77 (decode de referência é sequencial)")
    p.add_argument("--sem-bwt", action="store_true")
    p.add_argument("--sem-baselines", action="store_true")
    p.add_argument("--out-dir", default="results")


def _add_arquivo_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("entrada", help="arquivo de entrada")
    p.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    p.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    p.add_argument("--chunk-mib", type=float, default=1.0, help="tamanho do chunk em MiB (compressão)")
    p.add_argument("--streams", type=int, default=1,
                   help="CUDA streams concorrentes para processar chunks (GPU; 1 = sequencial)")
    _add_json(p)
    _add_progresso(p)


def _add_deflate_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--parsing", choices=("guloso", "otimo"), default="guloso",
                   help="guloso (rápido) ou otimo (DP com custo de bits)")
    p.add_argument("--podar", type=int, default=3,
                   help="DP: nº de maiores comprimentos por segmento (0 = exato)")
    p.add_argument("--iteracoes", type=int, default=3, help="DP: iterações de custo de Huffman")
    p.add_argument("--workers", type=int, default=0,
                   help="threads para DP/LZ77 CPU por chunk (0 = automático; 1 = sequencial)")
    p.add_argument("--cadeia", type=int, default=128,
                   help="nº de candidatos anteriores testados por posição no LZ77")


def _rodar_bench(args: argparse.Namespace) -> int:
    import torch
    from . import bench
    if args.threads:
        torch.set_num_threads(args.threads)

    if args.devices == "auto":
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    else:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]

    if "cuda" in devices and not torch.cuda.is_available():
        print("aviso: CUDA não disponível neste PyTorch; rodando apenas na CPU")
        devices = [d for d in devices if d != "cuda"]

    sizes = [float(s) for s in args.sizes.split(",")]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    rows = bench.rodar(
        datasets=datasets,
        sizes=sizes,
        devices=devices,
        reps=args.reps,
        warmup=args.warmup,
        max_bwt_bytes=int(args.max_bwt_mib * (1 << 20)),
        max_mtf_bytes=int(args.max_mtf_mib * (1 << 20)),
        max_lz_bytes=int(args.max_lz_mib * (1 << 20)),
        incluir_bwt=not args.sem_bwt,
        incluir_baselines=not args.sem_baselines,
    )
    if not rows:
        print("nada a fazer: verifique --datasets/--devices")
        return 1
    csv_path = bench.salvar(rows, Path(args.out_dir))
    print(f"resultados salvos em {csv_path} e {Path(args.out_dir) / 'resumo.md'}")
    print((Path(args.out_dir) / "resumo.md").read_text(encoding="utf-8"))
    return 0


def _rodar_compress(args: argparse.Namespace) -> int:
    from . import arquivo
    entrada = Path(args.entrada)
    dados = entrada.read_bytes()
    device = _device(args.device)
    cb = _progresso(args, "compress")
    if cb is not None:
        cb(0, len(dados))
    t0 = time.perf_counter()
    blob = arquivo.comprimir(dados, device=device,
                             chunk_size=int(args.chunk_mib * (1 << 20)),
                             streams=args.streams, progresso=cb)
    dt = time.perf_counter() - t0
    saida = Path(args.saida) if args.saida else entrada.with_name(entrada.name + ".gpurar")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{entrada} -> {saida}: {len(dados)} -> {len(blob)} bytes "
           f"(razão {razao:.2f}x, {mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, device {device})")
    _emitir(args, txt, {
        "ok": True, "comando": "compress", "formato": "gpurar",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(dados), "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device,
        "chunk_mib": args.chunk_mib, "streams": args.streams,
    })
    return 0


def _rodar_decompress(args: argparse.Namespace) -> int:
    from . import arquivo
    entrada = Path(args.entrada)
    blob = entrada.read_bytes()
    device = _device(args.device)
    cb = _progresso(args, "decompress")
    t0 = time.perf_counter()
    dados = arquivo.descomprimir(blob, device=device, streams=args.streams,
                                 progresso=cb)
    dt = time.perf_counter() - t0
    if args.saida:
        saida = Path(args.saida)
    elif entrada.suffix == ".gpurar":
        saida = entrada.with_suffix("")
    else:
        saida = entrada.with_name(entrada.name + ".out")
    saida.write_bytes(dados)
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{entrada} -> {saida}: {len(blob)} -> {len(dados)} bytes "
           f"({mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, device {device})")
    _emitir(args, txt, {
        "ok": True, "comando": "decompress", "formato": "gpurar",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(blob), "saida_bytes": len(dados),
        "razao": round(len(dados) / len(blob), 4) if blob else 0.0,
        "tempo_ms": round(dt * 1e3, 2), "mib_s": round(mib_s, 2),
        "device": device, "streams": args.streams,
    })
    return 0


def _rodar_deflate(args: argparse.Namespace) -> int:
    from . import deflate
    entrada = Path(args.entrada)
    dados = entrada.read_bytes()
    device = _device(args.device)
    cb = _progresso(args, "deflate")
    if cb is not None:
        cb(0, len(dados))
    t0 = time.perf_counter()
    blob = deflate.comprimir_deflate(
        dados, device=device, chunk_size=int(args.chunk_mib * (1 << 20)),
        parsing=args.parsing, iteracoes=args.iteracoes, podar=args.podar,
        workers=args.workers, cadeia=args.cadeia, progresso=cb)
    dt = time.perf_counter() - t0
    saida = Path(args.saida) if args.saida else entrada.with_name(entrada.name + ".deflate")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{entrada} -> {saida}: {len(dados)} -> {len(blob)} bytes "
           f"(razão {razao:.2f}x, {mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, {args.parsing}, device {device})")
    _emitir(args, txt, {
        "ok": True, "comando": "deflate", "formato": "deflate",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(dados), "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device,
        "parsing": args.parsing, "podar": args.podar, "iteracoes": args.iteracoes,
        "workers": args.workers, "cadeia": args.cadeia, "chunk_mib": args.chunk_mib,
    })
    return 0


def _rodar_inflate(args: argparse.Namespace) -> int:
    import zlib
    entrada = Path(args.entrada)
    blob = entrada.read_bytes()
    t0 = time.perf_counter()
    dados = zlib.decompress(blob, -15)
    dt = time.perf_counter() - t0
    if args.saida:
        saida = Path(args.saida)
    elif entrada.suffix in (".deflate", ".z", ".raw"):
        saida = entrada.with_suffix("")
    else:
        saida = entrada.with_name(entrada.name + ".out")
    saida.write_bytes(dados)
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{entrada} -> {saida}: {len(blob)} -> {len(dados)} bytes "
           f"({mib_s:.1f} MiB/s, {dt * 1e3:.1f} ms, inflate zlib)")
    _emitir(args, txt, {
        "ok": True, "comando": "inflate", "formato": "deflate",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(blob), "saida_bytes": len(dados),
        "razao": round(len(dados) / len(blob), 4) if blob else 0.0,
        "tempo_ms": round(dt * 1e3, 2), "mib_s": round(mib_s, 2),
    })
    return 0


def _rodar_zip(args: argparse.Namespace) -> int:
    from . import zipmod
    caminhos = [Path(p) for p in args.entradas]
    entradas: dict[str, bytes] = {}
    for p in caminhos:
        if p.name in entradas:
            raise ValueError(f"nome duplicado no ZIP: {p.name!r}")
        entradas[p.name] = p.read_bytes()
    device = _device(args.device)
    t0 = time.perf_counter()
    blob = zipmod.escrever_zip(
        entradas, device=device, chunk_size=int(args.chunk_mib * (1 << 20)),
        metodo=args.metodo, parsing=args.parsing, iteracoes=args.iteracoes,
        podar=args.podar, workers=args.workers)
    dt = time.perf_counter() - t0
    saida = Path(args.saida) if args.saida else caminhos[0].with_name(caminhos[0].name + ".zip")
    saida.write_bytes(blob)
    total_in = sum(len(v) for v in entradas.values())
    razao = total_in / len(blob) if blob else 0.0
    mib_s = (total_in / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{len(caminhos)} arquivo(s) -> {saida}: {total_in} -> {len(blob)} bytes "
           f"(razão {razao:.2f}x, {mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, {args.parsing}, device {device})")
    _emitir(args, txt, {
        "ok": True, "comando": "zip", "formato": "zip",
        "entrada": [str(p) for p in caminhos], "saida": str(saida),
        "entradas": list(entradas.keys()),
        "entrada_bytes": total_in, "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device, "metodo": args.metodo,
        "parsing": args.parsing, "podar": args.podar, "iteracoes": args.iteracoes,
        "workers": args.workers, "chunk_mib": args.chunk_mib,
    })
    return 0


def _extrair_seguro(nome: str, conteudo: bytes, raiz: Path) -> Path:
    p = Path(nome)
    if p.is_absolute() or p.drive or ".." in p.parts or any(x in ("", ".") for x in p.parts):
        raise ValueError(f"caminho inseguro no ZIP: {nome!r}")
    raiz_r = raiz.resolve()
    destino = (raiz_r / p).resolve()
    if destino != raiz_r and raiz_r not in destino.parents:
        raise ValueError(f"caminho escapa da pasta de saída: {nome!r}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(conteudo)
    return destino


def _rodar_unzip(args: argparse.Namespace) -> int:
    from . import inflate, zipmod
    entrada = Path(args.entrada)
    blob = entrada.read_bytes()
    t0 = time.perf_counter()
    if args.device == "cuda":
        if not inflate.disponivel():
            raise RuntimeError("inflate CUDA indisponível: " + str(inflate.motivo_indisponivel()))
        dados = zipmod.ler_zip_gpu(blob)
        modo = "cuda"
    elif args.device == "cpu":
        dados = zipmod.ler_zip(blob)
        modo = "cpu"
    else:  # auto
        if _device("auto") == "cuda" and inflate.disponivel():
            dados = zipmod.ler_zip_gpu(blob)
            modo = "cuda"
        else:
            dados = zipmod.ler_zip(blob)
            modo = "cpu"
    dt_leitura = time.perf_counter() - t0
    raiz = Path(args.saida) if args.saida else Path(entrada.stem or "extraido")
    raiz.mkdir(parents=True, exist_ok=True)
    total = 0
    for nome, conteudo in dados.items():
        _extrair_seguro(nome, conteudo, raiz)
        total += len(conteudo)
    dt = time.perf_counter() - t0
    mib_s = (total / (1 << 20)) / dt if dt > 0 else 0.0
    txt = (f"{entrada} -> {raiz}/: {len(dados)} arquivo(s), {len(blob)} -> {total} bytes "
           f"({mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, decode {modo} {dt_leitura * 1e3:.0f} ms)")
    _emitir(args, txt, {
        "ok": True, "comando": "unzip", "formato": "zip",
        "entrada": str(entrada), "saida": str(raiz),
        "arquivos": list(dados.keys()), "n_arquivos": len(dados),
        "entrada_bytes": len(blob), "saida_bytes": total,
        "tempo_ms": round(dt * 1e3, 2), "decode_ms": round(dt_leitura * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": modo,
    })
    return 0


def _rodar_gui(args: argparse.Namespace) -> int:
    from . import gui
    return gui.main(["--check"] if getattr(args, "check", False) else [])


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in _COMANDOS and argv[0] not in ("-h", "--help", "--version"):
        argv = ["bench"] + argv
    elif not argv:
        argv = ["bench"]

    p = argparse.ArgumentParser(
        prog="gpurar",
        description="Compressão de arquivos acelerada por GPU (protótipo) + benchmark.",
    )
    p.add_argument("--version", action="version", version=f"gpurar {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bench", help="benchmark CPU x GPU das etapas")
    _add_bench_args(pb)

    pc = sub.add_parser("compress", help="comprime um arquivo para o formato .gpurar")
    _add_arquivo_args(pc)

    pd = sub.add_parser("decompress", help="descomprime um arquivo .gpurar")
    _add_arquivo_args(pd)

    pdef = sub.add_parser("deflate", help="comprime para Deflate cru (RFC 1951)")
    pdef.add_argument("entrada", help="arquivo de entrada")
    pdef.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    pdef.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    pdef.add_argument("--chunk-mib", type=float, default=1.0, help="tamanho do chunk em MiB")
    _add_deflate_opts(pdef)
    _add_json(pdef)
    _add_progresso(pdef)

    pinf = sub.add_parser("inflate", help="descomprime Deflate cru (RFC 1951, zlib)")
    pinf.add_argument("entrada", help="arquivo .deflate de entrada")
    pinf.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    _add_json(pinf)

    pzip = sub.add_parser("zip", help="cria um ZIP com um ou mais arquivos (Deflate nosso)")
    pzip.add_argument("entradas", nargs="+", help="arquivos de entrada")
    pzip.add_argument("-o", "--saida", default=None, help="arquivo .zip de saída")
    pzip.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    pzip.add_argument("--chunk-mib", type=float, default=1.0, help="tamanho do chunk em MiB")
    pzip.add_argument("--metodo", choices=("auto", "deflate", "stored"), default="auto",
                      help="auto (Deflate/STORED), deflate ou stored")
    _add_deflate_opts(pzip)
    _add_json(pzip)

    punz = sub.add_parser("unzip", help="extrai um ZIP (inflate CUDA ou zlib CPU)")
    punz.add_argument("entrada", help="arquivo .zip")
    punz.add_argument("-o", "--saida", default=None,
                      help="pasta de saída (default: nome do zip sem extensão)")
    punz.add_argument("--device", default="auto", help="auto, cpu ou cuda")
    _add_json(punz)

    pg = sub.add_parser("gui", help="abre a interface gráfica (tkinter) que chama o CLI")
    pg.add_argument("--check", action="store_true",
                    help="só verifica se o Tk está disponível e sai")

    args = p.parse_args(argv)
    try:
        if args.cmd == "bench":
            return _rodar_bench(args)
        if args.cmd == "compress":
            return _rodar_compress(args)
        if args.cmd == "decompress":
            return _rodar_decompress(args)
        if args.cmd == "deflate":
            return _rodar_deflate(args)
        if args.cmd == "inflate":
            return _rodar_inflate(args)
        if args.cmd == "zip":
            return _rodar_zip(args)
        if args.cmd == "unzip":
            return _rodar_unzip(args)
        return _rodar_gui(args)
    except Exception as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "comando": args.cmd, "erro": str(e)},
                             ensure_ascii=False))
        else:
            print(f"erro: {e}", file=sys.stderr)
        return 1
