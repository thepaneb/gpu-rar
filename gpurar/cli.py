"""Interface de linha de comando do gpu-rar.

Imports pesados (torch/arquivo/bench) são preguiçosos: ``--help`` e o
lançamento da GUI não carregam o PyTorch (~2 s de startup).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_COMANDOS = ("bench", "compress", "decompress", "gui")


def _device(nome: str) -> str:
    if nome == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return nome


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
    t0 = time.perf_counter()
    blob = arquivo.comprimir(dados, device=device,
                             chunk_size=int(args.chunk_mib * (1 << 20)),
                             streams=args.streams)
    dt = time.perf_counter() - t0
    saida = Path(args.saida) if args.saida else entrada.with_name(entrada.name + ".gpurar")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    print(f"{entrada} -> {saida}: {len(dados)} -> {len(blob)} bytes "
          f"(razão {razao:.2f}x, {mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, device {device})")
    return 0


def _rodar_decompress(args: argparse.Namespace) -> int:
    from . import arquivo
    entrada = Path(args.entrada)
    blob = entrada.read_bytes()
    device = _device(args.device)
    t0 = time.perf_counter()
    dados = arquivo.descomprimir(blob, device=device, streams=args.streams)
    dt = time.perf_counter() - t0
    if args.saida:
        saida = Path(args.saida)
    elif entrada.suffix == ".gpurar":
        saida = entrada.with_suffix("")
    else:
        saida = entrada.with_name(entrada.name + ".out")
    saida.write_bytes(dados)
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    print(f"{entrada} -> {saida}: {len(blob)} -> {len(dados)} bytes "
          f"({mib_s:.1f} MiB/s, {dt * 1e3:.0f} ms, device {device})")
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
    if argv and argv[0] not in _COMANDOS and argv[0] not in ("-h", "--help"):
        argv = ["bench"] + argv
    elif not argv:
        argv = ["bench"]

    p = argparse.ArgumentParser(
        prog="gpurar",
        description="Compressão de arquivos acelerada por GPU (protótipo) + benchmark.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("bench", help="benchmark CPU x GPU das etapas")
    _add_bench_args(pb)

    pc = sub.add_parser("compress", help="comprime um arquivo para o formato .gpurar")
    _add_arquivo_args(pc)

    pd = sub.add_parser("decompress", help="descomprime um arquivo .gpurar")
    _add_arquivo_args(pd)

    pg = sub.add_parser("gui", help="abre a interface gráfica (tkinter) que chama o CLI")
    pg.add_argument("--check", action="store_true",
                    help="só verifica se o Tk está disponível e sai")

    args = p.parse_args(argv)
    if args.cmd == "bench":
        return _rodar_bench(args)
    if args.cmd == "compress":
        return _rodar_compress(args)
    if args.cmd == "decompress":
        return _rodar_decompress(args)
    return _rodar_gui(args)
