"""Interface de linha de comando do gpu-rar.

Imports pesados (torch/arquivo/bench/deflate/zipmod) são preguiçosos:
``--help`` e o lançamento da GUI/daemon não carregam o PyTorch. Todos os
comandos de arquivo aceitam ``--json`` (uma linha JSON no stdout) e
``--progresso`` (linhas JSON de progresso no stderr).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__

_COMANDOS = ("bench", "compress", "decompress", "deflate", "inflate", "zip",
             "unzip", "uncab", "un7z", "tar", "untar", "codecs", "codec", "container", "neural", "gui", "daemon")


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
    p.add_argument("--device", "--motor", dest="device", default="auto",
                   help="auto, cpu ou cuda (sinônimo: --motor)")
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
    from . import ops
    r = ops.op_compress(args.entrada, saida=args.saida, device=args.device,
                        chunk_mib=args.chunk_mib, streams=args.streams,
                        progresso=_progresso(args, "compress"),
                        algoritmo=args.algoritmo, nivel=args.nivel,
                        filtro=args.filtro, perfil=args.perfil)
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(razão {r['razao']:.2f}x, {r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, "
           f"codec {r.get('codec')} nível {r.get('nivel')} filtro {r.get('filtro')}, "
           f"device {r['device']})")
    _emitir(args, txt, r)
    return 0


def _rodar_decompress(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_decompress(args.entrada, saida=args.saida, device=args.device,
                          streams=args.streams, progresso=_progresso(args, "decompress"),
                          limite_mib=args.limite_mib)
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"({r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, codec {r.get('codec')}, "
           f"device {r['device']})")
    _emitir(args, txt, r)
    return 0


def _rodar_deflate(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_deflate(
        args.entrada, saida=args.saida, device=args.device,
        chunk_mib=args.chunk_mib, parsing=args.parsing, podar=args.podar,
        iteracoes=args.iteracoes, workers=args.workers, cadeia=args.cadeia,
        progresso=_progresso(args, "deflate"))
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(razão {r['razao']:.2f}x, {r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, "
           f"{r['parsing']}, device {r['device']})")
    _emitir(args, txt, r)
    return 0


def _rodar_inflate(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_inflate(args.entrada, saida=args.saida, limite_mib=args.limite_mib)
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"({r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.1f} ms, inflate zlib)")
    _emitir(args, txt, r)
    return 0


def _rodar_zip(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_zip(
        args.entradas, saida=args.saida, device=args.device,
        chunk_mib=args.chunk_mib, metodo=args.metodo, parsing=args.parsing,
        podar=args.podar, iteracoes=args.iteracoes, workers=args.workers,
        progresso=_progresso(args, "zip"))
    txt = (f"{len(r['entradas'])} arquivo(s) -> {r['saida']}: "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(razão {r['razao']:.2f}x, {r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, "
           f"{r['parsing']}, device {r['device']})")
    _emitir(args, txt, r)
    return 0


def _rodar_unzip(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_unzip(args.entrada, saida=args.saida, device=args.device,
                     limite_mib=args.limite_mib,
                     progresso=_progresso(args, "unzip"))
    txt = (f"{r['entrada']} -> {r['saida']}/: {r['n_arquivos']} arquivo(s), "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"({r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, decode {r['device']} {r['decode_ms']:.0f} ms)")
    _emitir(args, txt, r)
    return 0


def _rodar_uncab(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_uncab(args.entrada, saida=args.saida, limite_mib=args.limite_mib,
                     progresso=_progresso(args, "uncab"))
    txt = (f"{r['entrada']} -> {r['saida']}/: {r['n_arquivos']} arquivo(s), "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"({r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, cab NONE/MSZIP)")
    _emitir(args, txt, r)
    return 0

def _rodar_un7z(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_un7z(args.entrada, saida=args.saida, limite_mib=args.limite_mib,
                    progresso=_progresso(args, "un7z"))
    txt = (f"{r['entrada']} -> {r['saida']}/: {r['n_arquivos']} arquivo(s), "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"({r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms, 7z fase 1)")
    _emitir(args, txt, r)
    return 0


def _rodar_neural(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_neural(args.acao, args.entrada, saida=args.saida, mode=args.modo,
                      ctx=args.ctx, hidden=args.hidden, variante=args.variante,
                      seed=args.seed, lr=args.lr, mix=args.mix, steps=args.steps,
                      limite_mib=args.limite_mib, progresso=_progresso(args, "neural"))
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(razão {r['razao']:.3f}x, {r['mib_s']:.3f} MiB/s, {r['tempo_ms']:.0f} ms, "
           f"neural/{r['modo']}, ctx={r['ctx']}, hidden={r['hidden']})")
    _emitir(args, txt, r)
    return 0


def _rodar_codecs(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_codecs()
    if getattr(args, "json", False):
        _emitir(args, "", r)
        return 0
    print("Codecs implantados no .gpurar:")
    for c in r["codecs"]:
        print(f"  {c['id']:>3}  {c['nome']:<10} {c['estado']:<12} nv={c['nivel_min']}..{c['nivel_max']} "
              f"filtros=0x{c['filtros']:x}  {c['descricao']}")
    print("Contêineres standalone:")
    for c in r["containers"]:
        print(f"  {c['id']:>3}  {c['nome']}")
    print("Perfis .gpurar:")
    for nome, p in r["perfis"].items():
        print(f"  {nome:<11} algoritmo={p['algoritmo']} nível={p['nivel']} filtro={p['filtro']}")
    return 0


def _rodar_codec(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_codec(args.acao, args.entrada, saida=args.saida, algoritmo=args.algoritmo,
                     nivel=args.nivel, filtro=args.filtro, frame=args.frame,
                     limite_mib=args.limite_mib, device=args.device,
                     progresso=_progresso(args, "codec"))
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(razão {r['razao']:.2f}x, {r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.1f} ms, "
           f"codec {r['codec']} {r['formato']})")
    _emitir(args, txt, r)
    return 0


def _rodar_container(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_container(args.acao, args.entrada, saida=args.saida,
                         formato=args.formato, nivel=args.nivel,
                         limite_mib=args.limite_mib, device=args.device,
                         progresso=_progresso(args, "container"))
    txt = (f"{r['entrada']} -> {r['saida']}: {r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(formato {r['formato']}, razão {r['razao']:.2f}x, {r['mib_s']:.1f} MiB/s, "
           f"{r['tempo_ms']:.1f} ms)")
    _emitir(args, txt, r)
    return 0


def _rodar_tar(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_tar(args.entradas, saida=args.saida, formato=args.formato,
                   nivel=args.nivel, progresso=_progresso(args, "tar"))
    txt = (f"{len(r['entradas'])} arquivo(s) -> {r['saida']} ({r['formato']}): "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(tar {r['tar_bytes']} bytes, razão {r['razao']:.2f}x, "
           f"{r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms)")
    _emitir(args, txt, r)
    return 0


def _rodar_untar(args: argparse.Namespace) -> int:
    from . import ops
    r = ops.op_untar(args.entrada, saida=args.saida, formato=args.formato,
                     limite_mib=args.limite_mib, progresso=_progresso(args, "untar"))
    txt = (f"{r['entrada']} -> {r['saida']}/: {r['n_arquivos']} arquivo(s), "
           f"{r['entrada_bytes']} -> {r['saida_bytes']} bytes "
           f"(formato {r['formato']}, {r['mib_s']:.1f} MiB/s, {r['tempo_ms']:.0f} ms)")
    _emitir(args, txt, r)
    return 0


def _rodar_gui(args: argparse.Namespace) -> int:
    from . import gui
    return gui.main(["--check"] if getattr(args, "check", False) else [])


def _rodar_daemon(args: argparse.Namespace) -> int:
    from . import daemon
    return daemon.servir(host=args.host, port=args.port, discovery=args.discovery,
                         stdio=args.stdio, precarregar=args.precarregar)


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
    pc.add_argument("--algoritmo", default=None,
                    help="codec do .gpurar (nome ou ID; default alg2; ex.: lz4, zstd, lzma2, lzh)")
    pc.add_argument("--nivel", type=int, default=None,
                    help="nível do codec (0 = default do codec)")
    pc.add_argument("--filtro", default=None, choices=("none", "delta", "bcj", "shuffle"),
                    help="filtro reversível antes do codec (codecs novos)")
    pc.add_argument("--perfil", default=None, choices=("rapido", "equilibrado", "maximo"),
                    help="perfil pronto: rapido=LZ4, equilibrado=Zstd, maximo=LZMA2")

    pd = sub.add_parser("decompress", help="descomprime um arquivo .gpurar")
    _add_arquivo_args(pd)
    pd.add_argument("--limite-mib", type=float, default=1024.0,
                    help="limite de expansão em MiB (default 1024)")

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
    pinf.add_argument("--limite-mib", type=float, default=1024.0,
                      help="limite de expansão em MiB (default 1024)")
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
    _add_progresso(pzip)

    punz = sub.add_parser("unzip", help="extrai um ZIP (inflate CUDA/zlib e métodos 12/14/93)")
    punz.add_argument("entrada", help="arquivo .zip")
    punz.add_argument("-o", "--saida", default=None,
                      help="pasta de saída (default: nome do zip sem extensão)")
    punz.add_argument("--device", "--motor", dest="device", default="auto",
                      help="auto, cpu ou cuda")
    punz.add_argument("--limite-mib", type=float, default=1024.0,
                      help="limite de expansão em MiB (default 1024)")
    _add_json(punz)
    _add_progresso(punz)

    pcab = sub.add_parser("uncab", help="extrai um CAB (MS-CAB; compressão NONE/MSZIP; Quantum/LZX rejeitados)")
    pcab.add_argument("entrada", help="arquivo .cab")
    pcab.add_argument("-o", "--saida", default=None,
                      help="pasta de saída (default: nome do cab sem extensão)")
    pcab.add_argument("--limite-mib", type=float, default=1024.0,
                      help="limite de expansão em MiB (default 1024)")
    _add_json(pcab)
    _add_progresso(pcab)


    p7z = sub.add_parser("un7z", help="extrai um 7z (fase 1: Copy/LZMA/LZMA2/BCJ/Delta/PPMd7; criptografado rejeitado)")
    p7z.add_argument("entrada", help="arquivo .7z")
    p7z.add_argument("-o", "--saida", default=None,
                     help="pasta de saida (default: nome do 7z sem extensao)")
    p7z.add_argument("--limite-mib", type=float, default=2048.0,
                     help="limite de expansao em MiB (default 2048)")
    _add_json(p7z)
    _add_progresso(p7z)

    pneu = sub.add_parser("neural", help="EXPERIMENTO: compressão sem perda com preditor neural + range coding")
    pneu.add_argument("acao", choices=("compress", "decompress"))
    pneu.add_argument("entrada", help="arquivo de entrada")
    pneu.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    pneu.add_argument("--modo", default="adaptive", choices=("adaptive", "static"),
                      help="adaptive aprende por byte (lento, melhor) ou static (pesos fixos)")
    pneu.add_argument("--ctx", type=int, default=None, help="contexto em bytes (default: 16 ou da variante)")
    pneu.add_argument("--hidden", type=int, default=None, help="neuronios ocultos (default: 64 ou da variante)")
    pneu.add_argument("--variante", default=None, choices=("equilibrado", "texto", "log", "rapido"),
                      help="preset de ctx/hidden por necessidade (equilibrado/texto/log/rapido)")
    pneu.add_argument("--seed", type=int, default=1337, help="seed dos pesos (default 1337)")
    pneu.add_argument("--lr", type=float, default=0.01, help="taxa de aprendizado (adaptive)")
    pneu.add_argument("--no-mix", action="store_false", dest="mix", default=True, help="desativa mistura de especialistas (padrão: ativada)")
    pneu.add_argument("--steps", type=int, default=1, choices=(1, 2, 3, 4),
                      help="passos de treino por byte (EXPERIMENTAL; default 1)")
    pneu.add_argument("--limite-mib", type=float, default=64.0, help="limite de expansão (decompress)")
    _add_json(pneu)
    _add_progresso(pneu)

    pcs = sub.add_parser("codecs", help="lista o catálogo de codecs, contêineres e perfis")
    _add_json(pcs)

    pcod = sub.add_parser("codec", help="comprime/descomprime payload ou frame de um codec")
    pcod.add_argument("acao", choices=("compress", "decompress"))
    pcod.add_argument("entrada", help="arquivo de entrada")
    pcod.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    pcod.add_argument("--algoritmo", required=True, help="nome ou ID do codec")
    pcod.add_argument("--nivel", type=int, default=0, help="nível do codec (0=default)")
    pcod.add_argument("--filtro", default="none", choices=("none", "delta", "bcj", "shuffle"),
                      help="filtro reversível (somente compressão de payload)")
    pcod.add_argument("--frame", action="store_true",
                      help="usa frame padrão LZ4/Snappy em vez do payload interno")
    pcod.add_argument("--limite-mib", type=float, default=1024.0,
                      help="limite de expansão em MiB (default 1024)")
    pcod.add_argument("--device", "--motor", dest="device", default="auto",
                      help="auto/cpu (referência) ou cuda (DLL CUDA no wrapper; requer device)")
    _add_json(pcod)
    _add_progresso(pcod)

    pcont = sub.add_parser("container", help="formatos standalone (.gz/.bz2/.xz/.zst/.br/.lz4/.lzfse/.Z/.zpaq/.lzh)")
    pcont.add_argument("acao", choices=("compress", "decompress"))
    pcont.add_argument("entrada", help="arquivo de entrada")
    pcont.add_argument("-o", "--saida", default=None, help="arquivo de saída")
    pcont.add_argument("--formato", default="auto",
                       help="auto ou nome do formato (gzip, bzip2, xz, lzma, zstd, brotli, lz4, lzfse, z, zpaq, lzh)")
    pcont.add_argument("--nivel", type=int, default=0, help="nível do formato (0=default)")
    pcont.add_argument("--limite-mib", type=float, default=1024.0,
                       help="limite de expansão em MiB (default 1024)")
    pcont.add_argument("--device", "--motor", dest="device", default="auto",
                       help="auto/cpu (referência) ou cuda (DLL CUDA no wrapper)")
    _add_json(pcont)
    _add_progresso(pcont)

    ptar = sub.add_parser("tar", help="cria um tar ustar (opcionalmente comprimido com gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse)")
    ptar.add_argument("entradas", nargs="+", help="arquivos regulares de entrada")
    ptar.add_argument("-o", "--saida", default=None, help="arquivo .tar[.gz|.bz2|.xz|.zst|.br|.lz4|.lzfse|.lzma] de saída")
    ptar.add_argument("--formato", default="auto",
                      help="auto (extensão) ou tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse")
    ptar.add_argument("--nivel", type=int, default=0, help="nível do codec de compressão (0=default)")
    _add_json(ptar)
    _add_progresso(ptar)

    puntar = sub.add_parser("untar", help="extrai um tar ustar (simples ou comprimido) com validação de segurança")
    puntar.add_argument("entrada", help="arquivo .tar ou .tar.<codec>")
    puntar.add_argument("-o", "--saida", default=None, help="pasta de saída (default: nome sem extensão .tar)")
    puntar.add_argument("--formato", default="auto",
                        help="auto (magic/extensão) ou tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse")
    puntar.add_argument("--limite-mib", type=float, default=1024.0,
                        help="limite de expansão em MiB (default 1024)")
    _add_json(puntar)
    _add_progresso(puntar)

    pg = sub.add_parser("gui", help="abre a interface gráfica (tkinter) que consome o daemon/CLI")
    pg.add_argument("--check", action="store_true",
                    help="só verifica se o Tk está disponível e sai")

    pda = sub.add_parser("daemon", help="servidor local JSON-RPC (reusa contexto CUDA/torch)")
    pda.add_argument("--host", default="127.0.0.1", help="endereço de escuta (default localhost)")
    pda.add_argument("--port", type=int, default=0, help="porta TCP (0 = escolhe uma livre)")
    pda.add_argument("--discovery", default=None,
                     help="arquivo JSON de descoberta (default: <temp>/gpurar-daemon.json)")
    pda.add_argument("--stdio", action="store_true",
                     help="fala NDJSON por stdin/stdout em vez de TCP")
    pda.add_argument("--precarregar", action="store_true",
                     help="carrega torch/CUDA no startup do daemon")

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
        if args.cmd == "uncab":
            return _rodar_uncab(args)
        if args.cmd == "un7z":
            return _rodar_un7z(args)
        if args.cmd == "neural":
            return _rodar_neural(args)
        if args.cmd == "tar":
            return _rodar_tar(args)
        if args.cmd == "untar":
            return _rodar_untar(args)
        if args.cmd == "codecs":
            return _rodar_codecs(args)
        if args.cmd == "codec":
            return _rodar_codec(args)
        if args.cmd == "container":
            return _rodar_container(args)
        if args.cmd == "daemon":
            return _rodar_daemon(args)
        return _rodar_gui(args)
    except Exception as e:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "comando": args.cmd, "erro": str(e)},
                             ensure_ascii=False))
        else:
            print(f"erro: {e}", file=sys.stderr)
        return 1
