"""Harness de benchmark CPU x GPU para as etapas de compressão."""

from __future__ import annotations

import csv
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from . import baselines, data, kernels

MIB = 1 << 20


@dataclass
class Resultado:
    dataset: str
    tamanho_mib: float
    algoritmo: str
    operacao: str  # encode | decode | compress | decompress | h2d | d2h
    dispositivo: str  # cpu | cuda
    tempo_s: float
    throughput_mib_s: float
    razao: float | None = None
    correto: bool | None = None


# ---------------------------------------------------------------------------
# Medição
# ---------------------------------------------------------------------------
def _sincronizar(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def medir(fn, device: torch.device, warmup: int = 1, reps: int = 5) -> float:
    """Tempo mediano (s) de ``fn``; eventos CUDA na GPU, perf_counter na CPU."""
    for _ in range(warmup):
        fn()
    _sincronizar(device)
    tempos: list[float] = []
    if device.type == "cuda":
        for _ in range(reps):
            ini = torch.cuda.Event(enable_timing=True)
            fim = torch.cuda.Event(enable_timing=True)
            ini.record()
            fn()
            fim.record()
            torch.cuda.synchronize(device)
            tempos.append(ini.elapsed_time(fim) / 1e3)
    else:
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            tempos.append(time.perf_counter() - t0)
    return statistics.median(tempos)


def _resultado(
    dataset: str,
    tamanho_mib: float,
    algoritmo: str,
    operacao: str,
    device: torch.device,
    tempo_s: float,
    bytes_ref: int,
) -> Resultado:
    return Resultado(
        dataset=dataset,
        tamanho_mib=tamanho_mib,
        algoritmo=algoritmo,
        operacao=operacao,
        dispositivo=device.type,
        tempo_s=tempo_s,
        throughput_mib_s=(bytes_ref / MIB) / tempo_s if tempo_s > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# Etapas por kernel
# ---------------------------------------------------------------------------
def _bench_kernels(
    x: torch.Tensor,
    dataset: str,
    tamanho_mib: float,
    device: torch.device,
    reps: int,
    warmup: int,
    max_bwt_bytes: int,
    max_mtf_bytes: int,
    max_lz_bytes: int,
    incluir_bwt: bool,
) -> list[Resultado]:
    out: list[Resultado] = []
    n = x.numel()

    def par(nome, enc, dec, referencia, razao=None):
        payload = enc()
        recon = dec(payload)
        if isinstance(recon, torch.Tensor):
            a, b = recon, referencia
            if a.dtype != b.dtype:
                a, b = a.to(torch.int64), b.to(torch.int64)
            ok = bool(torch.equal(a, b))
        else:
            ok = bool(recon)
        t = medir(lambda: enc(), device, warmup, reps)
        r = _resultado(dataset, tamanho_mib, nome, "encode", device, t, n)
        r.razao, r.correto = razao, ok
        out.append(r)
        t = medir(lambda: dec(payload), device, warmup, reps)
        r = _resultado(dataset, tamanho_mib, nome, "decode", device, t, n)
        r.correto = ok
        out.append(r)

    # RLE
    values, lengths = kernels.rle_encode(x)
    tam = values.numel() * values.element_size() + lengths.numel() * lengths.element_size()
    par("rle", lambda: kernels.rle_encode(x), lambda p: kernels.rle_decode(*p), x,
        razao=n / tam if tam else None)

    # Bit-packing (4 bits)
    v4 = (x.to(torch.int64) & 0xF)
    par("bitpack4", lambda: kernels.bitpack_encode(v4, 4),
        lambda p: kernels.bitpack_decode(p, 4, n), v4)

    # Delta + zigzag
    vi = x.to(torch.int64)
    par("delta_zigzag", lambda: kernels.zigzag_encode(kernels.delta_encode(vi)),
        lambda p: kernels.delta_decode(kernels.zigzag_decode(p)), vi)

    # Byte-shuffle (elementos de 4 bytes)
    if n % 4 == 0:
        par("shuffle4", lambda: kernels.shuffle_encode(x, 4),
            lambda p: kernels.shuffle_decode(p, 4), x)

    # MTF por blocos (O(n * alfabeto): limitado por tamanho)
    if n <= max_mtf_bytes:
        mtf_payload = kernels.mtf_encode(x)
        ok = bool(torch.equal(kernels.mtf_decode(mtf_payload), x.to(torch.int64)))
        t = medir(lambda: kernels.mtf_encode(x), device, warmup, reps)
        r = _resultado(dataset, tamanho_mib, "mtf", "encode", device, t, n)
        r.correto = ok
        out.append(r)
        for nome, fn in (("mtf", kernels.mtf_decode), ("mtf_serial", kernels.mtf_decode_serial)):
            t = medir(lambda f=fn: f(mtf_payload), device, warmup, reps)
            r = _resultado(dataset, tamanho_mib, nome, "decode", device, t, n)
            r.correto = ok
            out.append(r)

    # Huffman (encode/decode paralelos)
    huf = kernels.huffman_encode(x)
    n_bits = huf[4]
    razao_huf = n / ((n_bits + 7) // 8) if n_bits else None
    par("huffman", lambda: kernels.huffman_encode(x), lambda p: kernels.huffman_decode(*p), x,
        razao=razao_huf)

    # rANS intercalado por blocos
    rp = kernels.rans_encode(x)
    razao_rans = n / rp[0].numel() if rp[0].numel() else None
    par("rans", lambda: kernels.rans_encode(x), lambda p: kernels.rans_decode(*p), x,
        razao=razao_rans)

    # LZ77 (matching paralelo; decode de referência sequencial)
    if n <= max_lz_bytes:
        lz = kernels.lz77_encode(x)
        n_lit = lz[3].numel()
        n_match = int(lz[0].sum())
        tam_lz = n_lit + 3 * n_match
        par("lz77", lambda: kernels.lz77_encode(x), lambda p: kernels.lz77_decode(*p, n), x,
            razao=n / tam_lz if tam_lz else None)

    # BWT (só em tamanhos moderados: O(n log n) trabalho por rodada de sort)
    if incluir_bwt and n <= max_bwt_bytes:
        par("bwt", lambda: kernels.bwt_encode(x), lambda p: kernels.bwt_decode(*p), x)

        def enc_bwt_rle():
            b, pr, off = kernels.bwt_encode(x)
            vals, lens = kernels.rle_encode(b)
            return vals, lens, pr, off

        def dec_bwt_rle(p):
            vals, lens, pr, off = p
            return kernels.bwt_decode(kernels.rle_decode(vals, lens), pr, off)

        vals, lens, _, _ = enc_bwt_rle()
        tam = vals.numel() * vals.element_size() + lens.numel() * lens.element_size()
        par("bwt+rle", enc_bwt_rle, dec_bwt_rle, x, razao=n / tam if tam else None)

        def enc_full():
            b, pr, off = kernels.bwt_encode(x)
            vals, lens = kernels.rle_encode(b)
            return (kernels.huffman_encode(vals), kernels.huffman_encode(lens), pr, off)

        def dec_full(p):
            hv, hl, pr, off = p
            vals = kernels.huffman_decode(*hv)
            lens = kernels.huffman_decode(*hl)
            return kernels.bwt_decode(kernels.rle_decode(vals, lens), pr, off)

        hv, hl, _, _ = enc_full()
        tam = ((hv[4] + 7) // 8) + ((hl[4] + 7) // 8)
        par("bwt+rle+huf", enc_full, dec_full, x, razao=n / tam if tam else None)

    return out


# ---------------------------------------------------------------------------
# Transferências e baselines de CPU
# ---------------------------------------------------------------------------
def _bench_transferencias(x_cpu: torch.Tensor, dataset: str, tamanho_mib: float, reps: int) -> list[Resultado]:
    if not torch.cuda.is_available():
        return []
    device = torch.device("cuda")
    x_gpu = x_cpu.to(device)
    out = []
    t = medir(lambda: x_cpu.to(device, non_blocking=True), device, warmup=1, reps=reps)
    out.append(_resultado(dataset, tamanho_mib, "transferencia", "h2d", device, t, x_cpu.numel()))
    t = medir(lambda: x_gpu.to("cpu", non_blocking=True), device, warmup=1, reps=reps)
    out.append(_resultado(dataset, tamanho_mib, "transferencia", "d2h", device, t, x_cpu.numel()))
    return out


def _bench_baselines(x_cpu: torch.Tensor, dataset: str, tamanho_mib: float, reps: int, warmup: int) -> list[Resultado]:
    out = []
    dados = x_cpu.numpy().tobytes()
    device = torch.device("cpu")
    for nome, (comp, decomp) in baselines.codecs_cpu().items():
        comprimido = comp(dados)
        ok = decomp(comprimido) == dados
        t = medir(lambda: comp(dados), device, warmup, reps)
        r = _resultado(dataset, tamanho_mib, nome, "compress", device, t, len(dados))
        r.razao = len(dados) / len(comprimido) if comprimido else None
        r.correto = ok
        out.append(r)
        t = medir(lambda: decomp(comprimido), device, warmup, reps)
        r = _resultado(dataset, tamanho_mib, nome, "decompress", device, t, len(dados))
        r.correto = ok
        out.append(r)
    return out


# ---------------------------------------------------------------------------
# Execução completa
# ---------------------------------------------------------------------------
def rodar(
    datasets: list[str],
    sizes: list[float],
    devices: list[str],
    reps: int = 5,
    warmup: int = 1,
    max_bwt_bytes: int = 4 * MIB,
    max_mtf_bytes: int = 2 * MIB,
    max_lz_bytes: int = 1 * MIB,
    incluir_bwt: bool = True,
    incluir_baselines: bool = True,
) -> list[Resultado]:
    rows: list[Resultado] = []
    devs = [torch.device(d) for d in devices]
    for nome_ds, gerador in data.DATASETS.items():
        if nome_ds not in datasets:
            continue
        for size_mb in sizes:
            n = int(size_mb * MIB)
            x_cpu = gerador(n)
            if incluir_baselines and any(d.type == "cpu" for d in devs):
                rows += _bench_baselines(x_cpu, nome_ds, size_mb, reps, warmup)
            if any(d.type == "cuda" for d in devs):
                rows += _bench_transferencias(x_cpu, nome_ds, size_mb, reps)
            for dev in devs:
                x = x_cpu.to(dev)
                # robustez a OOM: libera o cache e tenta a fase uma vez de novo
                for tentativa in range(2):
                    try:
                        rows += _bench_kernels(
                            x, nome_ds, size_mb, dev, reps, warmup, max_bwt_bytes,
                            max_mtf_bytes, max_lz_bytes, incluir_bwt,
                        )
                        break
                    except RuntimeError as e:
                        if "out of memory" not in str(e).lower() or tentativa == 1:
                            raise
                        print(f"aviso: OOM em {nome_ds} {size_mb} MiB ({dev}); limpando cache e repetindo")
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# Saída
# ---------------------------------------------------------------------------
def _fmt_tempo(t: float) -> str:
    return f"{t * 1e3:.2f} ms" if t >= 1e-3 else f"{t * 1e6:.0f} us"


def _markdown(rows: list[Resultado]) -> str:
    linhas = ["# Resultados do benchmark", ""]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "não disponível"
    linhas += [f"- GPU: {gpu}", f"- Threads da CPU: {torch.get_num_threads()}",
               "- Throughput relativo aos bytes de entrada (MiB/s)", ""]

    # kernels CPU x GPU
    kernels_tab: dict[tuple, dict] = {}
    transfers: dict[tuple, float] = {}
    base_tab: list[Resultado] = []
    for r in rows:
        if r.algoritmo == "transferencia":
            transfers[(r.dataset, r.tamanho_mib, r.operacao)] = r.tempo_s
        elif r.dispositivo == "cpu" and r.algoritmo in ("zlib", "brotli", "zstd", "lz4"):
            base_tab.append(r)
        else:
            kernels_tab.setdefault((r.dataset, r.tamanho_mib, r.algoritmo, r.operacao), {})[r.dispositivo] = r

    linhas += ["## Etapas vetorizadas: CPU x GPU", "",
               "| dataset | MiB | algoritmo | op | CPU | GPU | speedup | razão | ok |",
               "|---|---|---|---|---|---|---|---|---|"]
    for (ds, mb, alg, op), d in sorted(kernels_tab.items()):
        cpu, gpu = d.get("cpu"), d.get("cuda")
        t_cpu = _fmt_tempo(cpu.tempo_s) if cpu else "—"
        t_gpu = _fmt_tempo(gpu.tempo_s) if gpu else "—"
        speed = f"{cpu.tempo_s / gpu.tempo_s:.1f}x" if cpu and gpu and gpu.tempo_s > 0 else "—"
        raz = cpu.razao if cpu and cpu.razao is not None else (gpu.razao if gpu else None)
        raz_s = f"{raz:.2f}" if raz else "—"
        ok = cpu.correto if cpu else (gpu.correto if gpu else None)
        ok_s = "ok" if ok else "fail"
        linhas.append(f"| {ds} | {mb:g} | {alg} | {op} | {t_cpu} | {t_gpu} | {speed} | {raz_s} | {ok_s} |")

    if transfers:
        linhas += ["", "## Transferências (PCIe)", "", "| dataset | MiB | direção | tempo | MiB/s |",
                   "|---|---|---|---|---|"]
        for (ds, mb, op), t in sorted(transfers.items()):
            mib_s = mb / t if t > 0 else 0
            linhas.append(f"| {ds} | {mb:g} | {op} | {_fmt_tempo(t)} | {mib_s:.0f} |")

    if base_tab:
        linhas += ["", "## Baselines nativos da CPU", "",
                   "| dataset | MiB | codec | op | tempo | MiB/s | razão | ok |",
                   "|---|---|---|---|---|---|---|---|"]
        for r in sorted(base_tab, key=lambda r: (r.dataset, r.tamanho_mib, r.algoritmo, r.operacao)):
            raz = f"{r.razao:.2f}" if r.razao else "—"
            ok = "ok" if r.correto else "fail"
            linhas.append(
                f"| {r.dataset} | {r.tamanho_mib:g} | {r.algoritmo} | {r.operacao} | "
                f"{_fmt_tempo(r.tempo_s)} | {r.throughput_mib_s:.0f} | {raz} | {ok} |"
            )

    linhas.append("")
    return "\n".join(linhas)


def salvar(rows: list[Resultado], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "resultados.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    (out_dir / "resumo.md").write_text(_markdown(rows), encoding="utf-8")
    return csv_path
