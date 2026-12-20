"""Operações de arquivo compartilhadas entre CLI, daemon e GUI.

Cada função recebe caminhos/opções simples, executa a compressão/descompressão
e devolve um dicionário JSON-serializável com o resultado (ok, tempos, razão,
bytes etc.). Imports pesados (torch/deflate/zipmod/arquivo) são feitos dentro
das funções para manter o CLI e o daemon leves no startup.
"""

from __future__ import annotations

import time
import zlib
from pathlib import Path

__all__ = [
    "executar", "op_compress", "op_decompress", "op_deflate", "op_inflate",
    "op_zip", "op_unzip",
]


def _device(nome: str) -> str:
    if nome == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return nome


def _pct(feito: int, total: int) -> float:
    return 100.0 if total <= 0 else 100.0 * feito / total


def op_compress(entrada, saida=None, device: str = "auto", chunk_mib: float = 1.0,
                streams: int = 1, progresso=None) -> dict:
    from . import arquivo
    entrada = Path(entrada)
    dados = entrada.read_bytes()
    device = _device(device)
    if progresso is not None:
        progresso(0, len(dados))
    t0 = time.perf_counter()
    blob = arquivo.comprimir(dados, device=device,
                             chunk_size=int(chunk_mib * (1 << 20)),
                             streams=int(streams), progresso=progresso)
    dt = time.perf_counter() - t0
    saida = Path(saida) if saida else entrada.with_name(entrada.name + ".gpurar")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "compress", "formato": "gpurar",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(dados), "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device,
        "chunk_mib": chunk_mib, "streams": int(streams),
    }


def op_decompress(entrada, saida=None, device: str = "auto", streams: int = 1,
                   progresso=None) -> dict:
    from . import arquivo
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    device = _device(device)
    t0 = time.perf_counter()
    dados = arquivo.descomprimir(blob, device=device, streams=int(streams),
                                 progresso=progresso)
    dt = time.perf_counter() - t0
    if saida:
        saida = Path(saida)
    elif entrada.suffix == ".gpurar":
        saida = entrada.with_suffix("")
    else:
        saida = entrada.with_name(entrada.name + ".out")
    saida.write_bytes(dados)
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "decompress", "formato": "gpurar",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(blob), "saida_bytes": len(dados),
        "razao": round(len(dados) / len(blob), 4) if blob else 0.0,
        "tempo_ms": round(dt * 1e3, 2), "mib_s": round(mib_s, 2),
        "device": device, "streams": int(streams),
    }


def op_deflate(entrada, saida=None, device: str = "auto", chunk_mib: float = 1.0,
               parsing: str = "guloso", podar: int = 3, iteracoes: int = 3,
               workers: int = 0, cadeia: int = 128, progresso=None) -> dict:
    from . import deflate
    entrada = Path(entrada)
    dados = entrada.read_bytes()
    device = _device(device)
    if progresso is not None:
        progresso(0, len(dados))
    t0 = time.perf_counter()
    blob = deflate.comprimir_deflate(
        dados, device=device, chunk_size=int(chunk_mib * (1 << 20)),
        parsing=parsing, iteracoes=int(iteracoes), podar=int(podar),
        workers=int(workers), cadeia=int(cadeia), progresso=progresso)
    dt = time.perf_counter() - t0
    saida = Path(saida) if saida else entrada.with_name(entrada.name + ".deflate")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "deflate", "formato": "deflate",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(dados), "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device,
        "parsing": parsing, "podar": int(podar), "iteracoes": int(iteracoes),
        "workers": int(workers), "cadeia": int(cadeia), "chunk_mib": chunk_mib,
    }


def op_inflate(entrada, saida=None) -> dict:
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    t0 = time.perf_counter()
    dados = zlib.decompress(blob, -15)
    dt = time.perf_counter() - t0
    if saida:
        saida = Path(saida)
    elif entrada.suffix in (".deflate", ".z", ".raw"):
        saida = entrada.with_suffix("")
    else:
        saida = entrada.with_name(entrada.name + ".out")
    saida.write_bytes(dados)
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "inflate", "formato": "deflate",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(blob), "saida_bytes": len(dados),
        "razao": round(len(dados) / len(blob), 4) if blob else 0.0,
        "tempo_ms": round(dt * 1e3, 2), "mib_s": round(mib_s, 2),
    }


def op_zip(entradas, saida=None, device: str = "auto", chunk_mib: float = 1.0,
           metodo: str = "auto", parsing: str = "guloso", podar: int = 3,
           iteracoes: int = 3, workers: int = 0) -> dict:
    from . import zipmod
    caminhos = [Path(p) for p in (entradas if isinstance(entradas, (list, tuple)) else [entradas])]
    if not caminhos:
        raise ValueError("informe ao menos um arquivo para o ZIP")
    conteudos: dict[str, bytes] = {}
    for p in caminhos:
        if p.name in conteudos:
            raise ValueError(f"nome duplicado no ZIP: {p.name!r}")
        conteudos[p.name] = p.read_bytes()
    device = _device(device)
    t0 = time.perf_counter()
    blob = zipmod.escrever_zip(
        conteudos, device=device, chunk_size=int(chunk_mib * (1 << 20)),
        metodo=metodo, parsing=parsing, iteracoes=int(iteracoes),
        podar=int(podar), workers=int(workers))
    dt = time.perf_counter() - t0
    saida = Path(saida) if saida else caminhos[0].with_name(caminhos[0].name + ".zip")
    saida.write_bytes(blob)
    total_in = sum(len(v) for v in conteudos.values())
    razao = total_in / len(blob) if blob else 0.0
    mib_s = (total_in / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "zip", "formato": "zip",
        "entrada": [str(p) for p in caminhos], "saida": str(saida),
        "entradas": list(conteudos.keys()),
        "entrada_bytes": total_in, "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device, "metodo": metodo,
        "parsing": parsing, "podar": int(podar), "iteracoes": int(iteracoes),
        "workers": int(workers), "chunk_mib": chunk_mib,
    }


def extrair_seguro(nome: str, conteudo: bytes, raiz: Path) -> Path:
    """Extrai uma entrada recusando caminhos absolutos, com '..' ou drive."""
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


def op_unzip(entrada, saida=None, device: str = "auto") -> dict:
    from . import inflate, zipmod
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    t0 = time.perf_counter()
    if device == "cuda":
        if not inflate.disponivel():
            raise RuntimeError("inflate CUDA indisponível: " + str(inflate.motivo_indisponivel()))
        dados = zipmod.ler_zip_gpu(blob)
        modo = "cuda"
    elif device == "cpu":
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
    raiz = Path(saida) if saida else Path(entrada.stem or "extraido")
    raiz.mkdir(parents=True, exist_ok=True)
    total = 0
    for nome, conteudo in dados.items():
        extrair_seguro(nome, conteudo, raiz)
        total += len(conteudo)
    dt = time.perf_counter() - t0
    mib_s = (total / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "unzip", "formato": "zip",
        "entrada": str(entrada), "saida": str(raiz),
        "arquivos": list(dados.keys()), "n_arquivos": len(dados),
        "entrada_bytes": len(blob), "saida_bytes": total,
        "tempo_ms": round(dt * 1e3, 2), "decode_ms": round(dt_leitura * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": modo,
    }


_FUNCOES = {
    "compress": op_compress,
    "decompress": op_decompress,
    "deflate": op_deflate,
    "inflate": op_inflate,
    "zip": op_zip,
    "unzip": op_unzip,
}


def executar(comando: str, params: dict | None = None, progresso=None) -> dict:
    """Despacha um comando de arquivo (usado pelo daemon)."""
    fn = _FUNCOES.get(comando)
    if fn is None:
        raise ValueError(f"comando desconhecido: {comando!r}")
    kw = dict(params or {})
    kw.pop("progresso", None)
    if progresso is not None and comando in ("compress", "decompress", "deflate"):
        kw["progresso"] = progresso
    return fn(**kw)
