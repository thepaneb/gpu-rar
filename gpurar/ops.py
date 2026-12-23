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
    "op_zip", "op_unzip", "op_codecs", "op_codec", "op_container",
    "op_tar", "op_untar", "op_uncab", "op_un7z", "op_neural",
]

_EXT_FORMATO = {
    ".gz": "gzip", ".gzip": "gzip", ".bz2": "bzip2", ".bzip2": "bzip2",
    ".xz": "xz", ".lzma": "lzma", ".zst": "zstd", ".zstd": "zstd",
    ".br": "brotli", ".brotli": "brotli", ".lz4": "lz4", ".lzfse": "lzfse",
    ".z": "z", ".zpaq": "zpaq", ".lzh": "lzh", ".lha": "lzh",
}
_FORMATO_EXT = {
    "gzip": "gz", "gz": "gz", "bzip2": "bz2", "bz2": "bz2", "xz": "xz",
    "lzma": "lzma", "zstd": "zst", "zst": "zst", "brotli": "br", "br": "br",
    "lz4": "lz4", "lzfse": "lzfse", "z": "Z", "compress": "Z", "zpaq": "zpaq",
    "lzh": "lzh", "lha": "lzh",
}
_EXT_TAR = {
    ".tar.gz": "gzip", ".tgz": "gzip", ".tar.bz2": "bzip2", ".tbz2": "bzip2",
    ".tbz": "bzip2", ".tar.xz": "xz", ".txz": "xz", ".tar.zst": "zstd",
    ".tzst": "zstd", ".tar.br": "brotli", ".tar.lz4": "lz4",
    ".tar.lzfse": "lzfse", ".tar.lzma": "lzma", ".tar.z": "z",
    ".tar": "tar",
}


def _formato_tar_extensao(nome: str):
    low = str(nome).lower()
    for suf in sorted(_EXT_TAR, key=len, reverse=True):
        if low.endswith(suf):
            return _EXT_TAR[suf]
    return None


def _motor_valido(nome: str) -> str:
    m = str(nome or "auto").strip().lower()
    if m not in ("auto", "cpu", "cuda"):
        raise ValueError(f"motor inválido: {nome!r} (use auto, cpu ou cuda)")
    return m


def _device(nome: str) -> str:
    if nome == "auto":
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return nome


def _pct(feito: int, total: int) -> float:
    return 100.0 if total <= 0 else 100.0 * feito / total


def _resolver_motor(device=None, motor=None) -> str:
    return _motor_valido(motor if motor is not None else (device or "auto"))


def op_codecs() -> dict:
    from . import codecs
    cs = codecs.listar_codecs()
    conts = codecs.listar_containers()
    return {
        "ok": True, "comando": "codecs", "total": len(cs), "codecs": cs,
        "containers": conts, "perfis": dict(codecs.PERFIS),
        "versao_core": codecs.versao() if codecs.disponivel() else None,
    }


def op_compress(entrada, saida=None, device: str = "auto", chunk_mib: float = 1.0,
                streams: int = 1, progresso=None, algoritmo=None,
                nivel: int | None = None, filtro=None, perfil: str | None = None,
                motor: str | None = None, usar_cuda: bool = False) -> dict:
    from . import arquivo
    entrada = Path(entrada)
    dados = entrada.read_bytes()
    motor_ef = _resolver_motor(device, motor) if (motor is not None or device != "auto") else "auto"
    if perfil:
        from . import codecs
        p = codecs.resolver_perfil(perfil)
        alg = p["algoritmo"]
        nv = p["nivel"]
        fl = p["filtro"]
        perfil_aplicado = p["perfil"]
    else:
        alg = 2
        nv = 0
        fl = 0
        perfil_aplicado = None
    if algoritmo is not None:
        from . import codecs
        alg = codecs.resolver_algoritmo(algoritmo)
    if nivel is not None:
        nv = int(nivel)
    if filtro is not None:
        from . import codecs
        fl = codecs.normalizar_filtro(filtro)
    if progresso is not None:
        progresso(0, len(dados))
    t0 = time.perf_counter()
    if alg in (1, 2):
        if nv != 0 or fl != 0:
            raise ValueError("alg1/alg2 não aceitam --nivel/--filtro (use um codec novo)")
        dev = _device("cpu" if motor_ef == "cpu" else ("cuda" if motor_ef == "cuda" else "auto"))
        blob = arquivo.comprimir(dados, device=dev,
                                 chunk_size=int(chunk_mib * (1 << 20)),
                                 algoritmo=alg, streams=int(streams),
                                 progresso=progresso)
        device_ef = dev
        nome_codec = "alg1" if alg == 1 else "alg2"
        if motor_ef == "cuda" and dev != "cuda":
            raise ErrCodecFromOps("motor CUDA solicitado, mas nenhum device CUDA está disponível")
    else:
        from . import codecs
        usar_cuda_n = (motor_ef == "cuda") or bool(usar_cuda)
        info = codecs.validar_opcoes(alg, nv, fl)
        nome_codec = info["nome"]
        blob = codecs.comprimir_gpurar(
            dados, int(chunk_mib * (1 << 20)), algoritmo=alg, nivel=nv,
            filtro=fl, progresso=progresso, usar_cuda=usar_cuda_n)
        device_ef = "cuda" if usar_cuda_n else "cpu"
    dt = time.perf_counter() - t0
    saida = Path(saida) if saida else entrada.with_name(entrada.name + ".gpurar")
    saida.write_bytes(blob)
    razao = len(dados) / len(blob) if blob else 0.0
    mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    from . import codecs as _c
    return {
        "ok": True, "comando": "compress", "formato": "gpurar",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": len(dados), "saida_bytes": len(blob),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": device_ef,
        "chunk_mib": chunk_mib, "streams": int(streams),
        "codec": nome_codec, "algoritmo": int(alg), "nivel": int(nv),
        "filtro": _c.nome_filtro(fl), "perfil": perfil_aplicado,
    }


class ErrCodecFromOps(RuntimeError):
    pass


def op_decompress(entrada, saida=None, device: str = "auto", streams: int = 1,
                  progresso=None, limite_mib: float = 1024.0,
                  motor: str | None = None) -> dict:
    from . import arquivo, codecs
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    motor_ef = _resolver_motor(device, motor) if (motor is not None or device != "auto") else "auto"
    try:
        info = codecs.info_gpurar(blob)
    except Exception:
        info = {"versao": None, "algoritmo": None, "codec": None,
                "nivel": 0, "filtro": 0, "filtro_nome": "none"}
    alg = info.get("algoritmo")
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if limite_bytes <= 0:
        raise ValueError("limite-mib deve ser >= 1")
    if progresso is not None:
        progresso(0, 0)
    t0 = time.perf_counter()
    if alg in (1, 2) or alg is None:
        dev = _device("cpu" if motor_ef == "cpu" else ("cuda" if motor_ef == "cuda" else "auto"))
        if motor_ef == "cuda" and dev != "cuda":
            raise ErrCodecFromOps("motor CUDA solicitado, mas nenhum device CUDA está disponível")
        dados = arquivo.descomprimir(blob, device=dev, streams=int(streams),
                                     progresso=progresso)
        if len(dados) > limite_bytes:
            raise ValueError(
                f"limite de extração excedido (zip bomb?): {len(dados)} bytes > {limite_bytes}")
        device_ef = dev
        nome_codec = "alg1" if alg == 1 else ("alg2" if alg == 2 else (info.get("codec") or "?"))
        nv = int(info.get("nivel") or 0)
        fl_nome = info.get("filtro_nome") or "none"
    else:
        usar_cuda_n = motor_ef == "cuda"
        dados = codecs.descomprimir_gpurar(
            blob, max_out=limite_bytes, progresso=progresso, usar_cuda=usar_cuda_n)
        device_ef = "cuda" if usar_cuda_n else "cpu"
        nome_codec = info.get("codec") or codecs.nome_por_id(alg) or str(alg)
        nv = int(info.get("nivel") or 0)
        fl_nome = info.get("filtro_nome") or "none"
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
        "device": device_ef, "streams": int(streams),
        "codec": nome_codec, "algoritmo": alg, "nivel": nv, "filtro": fl_nome,
        "limite_mib": limite_mib,
    }


def _usar_cuda_device(device: str) -> bool:
    dev = str(device or "auto").strip().lower()
    if dev not in ("auto", "cpu", "cuda"):
        raise ValueError("device deve ser auto, cpu ou cuda")
    return dev == "cuda"


def op_codec(acao: str, entrada, saida=None, algoritmo="2", nivel: int = 0,
             filtro="none", frame: bool = False, limite_mib: float = 1024.0,
             device: str = "auto", progresso=None) -> dict:
    from . import codecs
    acao = str(acao).lower()
    if acao not in ("compress", "decompress"):
        raise ValueError("ação deve ser compress ou decompress")
    usar_cuda = _usar_cuda_device(device)
    entrada = Path(entrada)
    dados = entrada.read_bytes()
    cid = codecs.resolver_algoritmo(algoritmo)
    filtro_i = codecs.normalizar_filtro(filtro)
    eh_compress = acao == "compress"
    if progresso is not None:
        progresso(0, len(dados))
    t0 = time.perf_counter()
    if eh_compress:
        if frame:
            out = codecs.comprimir_frame(cid, dados, int(nivel), progresso=progresso,
                                         usar_cuda=usar_cuda)
        else:
            out = codecs.comprimir_payload(cid, dados, int(nivel), filtro_i,
                                           progresso=progresso, usar_cuda=usar_cuda)
    else:
        limite_bytes = int(float(limite_mib) * (1 << 20))
        if limite_bytes <= 0:
            raise ValueError("limite-mib deve ser >= 1")
        if frame:
            out = codecs.descomprimir_frame(cid, dados, limite_bytes, progresso=progresso,
                                            usar_cuda=usar_cuda)
        else:
            out = codecs.descomprimir_payload(cid, dados, limite_bytes, progresso=progresso,
                                              usar_cuda=usar_cuda)
    dt = time.perf_counter() - t0
    saida = Path(saida) if saida else Path(str(entrada) + (".codec" if eh_compress else ".out"))
    saida.write_bytes(out)
    info = codecs.info_codec(cid)
    in_len = len(dados)
    out_len = len(out)
    if eh_compress:
        razao = in_len / out_len if out_len else 0.0
        mib_s = (in_len / (1 << 20)) / dt if dt > 0 else 0.0
    else:
        razao = out_len / in_len if in_len else 0.0
        mib_s = (out_len / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "codec", "acao": acao,
        "formato": "frame" if frame else "payload",
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": in_len, "saida_bytes": out_len,
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "codec": info["nome"], "algoritmo": cid,
        "nivel": int(nivel), "filtro": codecs.nome_filtro(filtro_i),
        "frame": bool(frame), "device": "cuda" if usar_cuda else "cpu",
        "motor": "nativo_cuda" if usar_cuda else "nativo_cpu",
        "limite_mib": limite_mib if not eh_compress else None,
    }


def op_container(acao: str, entrada, saida=None, formato: str = "auto",
                 nivel: int = 0, limite_mib: float = 1024.0,
                 device: str = "auto", progresso=None) -> dict:
    from . import codecs
    acao = str(acao).lower()
    if acao not in ("compress", "decompress"):
        raise ValueError("ação deve ser compress ou decompress")
    usar_cuda = _usar_cuda_device(device)
    entrada_p = Path(entrada)
    dados = entrada_p.read_bytes()
    eh_compress = acao == "compress"
    if eh_compress:
        if formato == "auto":
            if saida is None:
                raise ValueError("com --formato auto informe -o/--saida com extensão conhecida")
            out_path = Path(saida)
            ext = out_path.suffix.lower()
            nome_fmt = _EXT_FORMATO.get(ext)
            if not nome_fmt:
                raise ValueError(f"formato auto: extensão desconhecida na saída: {ext!r}")
        else:
            nome_fmt = str(formato).lower()
            if nome_fmt == "tar":
                raise ValueError("formato tar pertence aos comandos tar/untar")
            ext = _FORMATO_EXT.get(nome_fmt, "bin")
            out_path = Path(saida) if saida else Path(str(entrada_p) + "." + ext)
        cid = codecs.container_id_por_nome(nome_fmt)
        if cid is None:
            raise ValueError(f"formato de container desconhecido: {nome_fmt!r}")
        canon = codecs.container_nome(cid) or nome_fmt
        if progresso is not None:
            progresso(0, len(dados))
        t0 = time.perf_counter()
        out = codecs.container_comprimir(cid, dados, int(nivel), progresso=progresso,
                                         usar_cuda=usar_cuda)
        dt = time.perf_counter() - t0
        out_path.write_bytes(out)
        razao = len(dados) / len(out) if out else 0.0
        mib_s = (len(dados) / (1 << 20)) / dt if dt > 0 else 0.0
    else:
        if formato == "auto":
            cid = codecs.container_detectar(dados)
            if cid < 0:
                nome_fmt = _EXT_FORMATO.get(entrada_p.suffix.lower())
                if not nome_fmt:
                    raise ValueError(
                        "formato não reconhecido pelo magic/extensão (use --formato)")
                cid = codecs.container_id_por_nome(nome_fmt)
            if cid is None or cid < 0:
                raise ValueError("formato não reconhecido pelo magic/extensão (use --formato)")
        else:
            nome_fmt = str(formato).lower()
            if nome_fmt == "tar":
                raise ValueError("formato tar pertence aos comandos tar/untar")
            cid = codecs.container_id_por_nome(nome_fmt)
            if cid is None:
                raise ValueError(f"formato de container desconhecido: {nome_fmt!r}")
        canon = codecs.container_nome(cid) or str(nome_fmt)
        limite_bytes = int(float(limite_mib) * (1 << 20))
        if limite_bytes <= 0:
            raise ValueError("limite-mib deve ser >= 1")
        if saida:
            out_path = Path(saida)
        else:
            ext = entrada_p.suffix
            if ext and ext.lower() in _EXT_FORMATO:
                out_path = entrada_p.with_suffix("")
            else:
                out_path = Path(str(entrada_p) + ".out")
        if progresso is not None:
            progresso(0, 0)
        t0 = time.perf_counter()
        out = codecs.container_descomprimir(cid, dados, max_out=limite_bytes,
                                            progresso=progresso, usar_cuda=usar_cuda)
        dt = time.perf_counter() - t0
        out_path.write_bytes(out)
        razao = len(out) / len(dados) if dados else 0.0
        mib_s = (len(out) / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "container", "acao": acao, "formato": canon,
        "formato_id": int(cid), "entrada": str(entrada_p), "saida": str(out_path),
        "entrada_bytes": len(dados), "saida_bytes": len(out),
        "razao": round(razao, 4), "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round(mib_s, 2), "nivel": int(nivel),
        "motor": "nativo_cuda" if usar_cuda else "nativo_cpu",
        "device": "cuda" if usar_cuda else "cpu",
        "limite_mib": None if eh_compress else limite_mib,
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


def op_inflate(entrada, saida=None, limite_mib: float = 1024.0) -> dict:
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    t0 = time.perf_counter()
    dados = zlib.decompress(blob, -15)
    dt = time.perf_counter() - t0
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if len(dados) > limite_bytes:
        raise ValueError(
            f"limite de extração excedido (zip bomb?): {len(dados)} bytes > {limite_bytes}")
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
        "limite_mib": limite_mib,
    }


def op_zip(entradas, saida=None, device: str = "auto", chunk_mib: float = 1.0,
           metodo: str = "auto", parsing: str = "guloso", podar: int = 3,
           iteracoes: int = 3, workers: int = 0, progresso=None) -> dict:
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
        podar=int(podar), workers=int(workers), progresso=progresso)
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


def op_unzip(entrada, saida=None, device: str = "auto", limite_mib: float = 1024.0,
             progresso=None) -> dict:
    from . import inflate, zipmod
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if limite_bytes <= 0:
        raise ValueError("limite-mib deve ser >= 1")
    t0 = time.perf_counter()
    if device == "cuda":
        if not inflate.disponivel():
            raise RuntimeError("inflate CUDA indisponível: " + str(inflate.motivo_indisponivel()))
        dados = zipmod.ler_zip_gpu(blob, limite_bytes=limite_bytes, progresso=progresso)
        modo = "cuda"
    elif device == "cpu":
        dados = zipmod.ler_zip(blob, limite_bytes=limite_bytes, progresso=progresso)
        modo = "cpu"
    else:  # auto
        if _device("auto") == "cuda" and inflate.disponivel():
            dados = zipmod.ler_zip_gpu(blob, limite_bytes=limite_bytes, progresso=progresso)
            modo = "cuda"
        else:
            dados = zipmod.ler_zip(blob, limite_bytes=limite_bytes, progresso=progresso)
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
        "codec": "zip", "limite_mib": limite_mib,
    }


def op_tar(entradas, saida=None, formato: str = "auto", nivel: int = 0,
           progresso=None) -> dict:
    from . import codecs, tarmod
    caminhos = [Path(p) for p in (entradas if isinstance(entradas, (list, tuple)) else [entradas])]
    if not caminhos:
        raise ValueError("informe ao menos um arquivo para o tar")
    out_path = Path(saida) if saida else Path(str(caminhos[0]) + ".tar")
    if str(formato).lower() == "auto":
        fmt = _formato_tar_extensao(out_path.name)
        if fmt is None:
            raise ValueError(
                "formato auto: extensão desconhecida na saída (use -o arq.tar[.gz|.bz2|.xz|.zst|.br|.lz4|.lzfse|.lzma] ou --formato)")
    else:
        fmt = str(formato).lower()
    if progresso is not None:
        progresso(0, 0)
    t0 = time.perf_counter()
    tar_bytes, nomes, total_orig = tarmod.escrever_tar(caminhos)
    if fmt == "tar":
        out = tar_bytes
        formato_nome = "tar"
    else:
        cid = codecs.container_id_por_nome(fmt)
        if cid is None or fmt == "tar":
            raise ValueError(f"formato de compressão desconhecido para tar: {fmt!r}")
        formato_nome = codecs.container_nome(cid) or fmt
        out = codecs.container_comprimir(cid, tar_bytes, int(nivel), progresso=progresso)
        if progresso is not None:
            progresso(len(out), len(out))
    out_path.write_bytes(out)
    dt = time.perf_counter() - t0
    if progresso is not None and fmt == "tar":
        progresso(total_orig, total_orig)
    return {
        "ok": True, "comando": "tar", "formato": formato_nome,
        "entrada": [str(p) for p in caminhos], "entradas": nomes, "arquivos": nomes,
        "saida": str(out_path), "entrada_bytes": total_orig,
        "tar_bytes": len(tar_bytes), "saida_bytes": len(out),
        "razao": round(total_orig / len(out), 4) if len(out) else 0.0,
        "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round((total_orig / (1 << 20)) / dt, 2) if dt > 0 else 0.0,
        "n_arquivos": len(nomes), "nivel": int(nivel), "motor": "nativo_cpu",
    }


def op_untar(entrada, saida=None, formato: str = "auto", limite_mib: float = 1024.0,
             progresso=None) -> dict:
    from . import codecs, tarmod
    entrada_p = Path(entrada)
    blob = entrada_p.read_bytes()
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if limite_bytes <= 0:
        raise ValueError("limite-mib deve ser >= 1")
    fmt_req = str(formato).lower()
    descomp = None
    formato_nome = "tar"
    if fmt_req != "tar":
        cid = None
        if fmt_req == "auto":
            cid = codecs.container_detectar(blob)
            if cid < 0:
                ext_fmt = _formato_tar_extensao(entrada_p.name)
                if ext_fmt and ext_fmt != "tar":
                    cid = codecs.container_id_por_nome(ext_fmt)
        else:
            cid = codecs.container_id_por_nome(fmt_req)
            if cid is None:
                raise ValueError(f"formato de container desconhecido: {fmt_req!r}")
        if cid is not None and cid >= 0:
            formato_nome = codecs.container_nome(cid) or str(fmt_req)
            if progresso is not None:
                progresso(0, 0)
            descomp = codecs.container_descomprimir(
                cid, blob, max_out=limite_bytes, progresso=progresso)
        elif fmt_req != "auto":
            raise ValueError(f"formato de container desconhecido: {fmt_req!r}")
    tar_bytes = descomp if descomp is not None else blob
    out_dir = Path(saida) if saida else tarmod.pasta_untar_padrao(entrada)
    t0 = time.perf_counter()
    arquivos, total = tarmod.extrair_tar_seguro(
        tar_bytes, out_dir, limite_bytes=limite_bytes, progresso=progresso)
    dt = time.perf_counter() - t0
    return {
        "ok": True, "comando": "untar", "formato": formato_nome,
        "entrada": str(entrada_p), "saida": str(out_dir),
        "arquivos": arquivos, "n_arquivos": len(arquivos),
        "entrada_bytes": len(blob), "saida_bytes": total,
        "tempo_ms": round(dt * 1e3, 2),
        "mib_s": round((total / (1 << 20)) / dt, 2) if dt > 0 else 0.0,
        "limite_mib": limite_mib, "motor": "nativo_cpu",
    }


def op_uncab(entrada, saida=None, limite_mib: float = 1024.0, progresso=None) -> dict:
    from . import cab
    entrada = Path(entrada)
    blob = entrada.read_bytes()
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if limite_bytes <= 0:
        raise ValueError("limite-mib deve ser >= 1")
    t0 = time.perf_counter()
    dados = cab.ler_cab(blob, limite_bytes=limite_bytes, progresso=progresso)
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
        "ok": True, "comando": "uncab", "formato": "cab",
        "entrada": str(entrada), "saida": str(raiz),
        "arquivos": list(dados.keys()), "n_arquivos": len(dados),
        "entrada_bytes": len(blob), "saida_bytes": total,
        "tempo_ms": round(dt * 1e3, 2), "decode_ms": round(dt_leitura * 1e3, 2),
        "mib_s": round(mib_s, 2), "device": "cpu",
        "codec": "cab", "limite_mib": limite_mib,
        "compressao_suportada": "none,mszip",
    }

def op_un7z(entrada, saida=None, limite_mib: float = 2048.0, progresso=None) -> dict:
    from . import sevenzip
    entrada = Path(entrada)
    limite_bytes = int(float(limite_mib) * (1 << 20))
    if limite_bytes <= 0:
        raise ValueError("limite-mib deve ser >= 1")
    t0 = time.perf_counter()
    raiz = Path(saida) if saida else Path(entrada.stem or "extraido")
    entradas = sevenzip.listar_7z(entrada)
    extraidos = sevenzip.extrair_7z(entrada, raiz, limite_mib=int(limite_mib))
    dt = time.perf_counter() - t0
    total = sum(e.tamanho for e in entradas if not e.eh_dir)
    mib_s = (total / (1 << 20)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "un7z", "formato": "7z",
        "entrada": str(entrada), "saida": str(raiz),
        "arquivos": extraidos, "n_arquivos": len(extraidos),
        "entrada_bytes": entrada.stat().st_size, "saida_bytes": total,
        "tempo_ms": round(dt * 1e3, 2), "mib_s": round(mib_s, 2), "device": "cpu",
        "codec": "7z", "limite_mib": limite_mib,
        "fase": 1, "codecs_suportados": "copy,lzma,lzma2,bcj,delta,ppmd7",
    }

def op_neural(acao: str, entrada, saida=None, mode: str = "adaptive", ctx=None,
              hidden=None, variante: str | None = None, seed: int = 1337, lr: float = 0.01,
              mix: bool = True, steps: int = 1, limite_mib: float = 64.0, progresso=None) -> dict:
    from . import neural
    if variante:
        v = neural.resolver_variante(variante)
        if ctx is None:
            ctx = v["ctx"]
        if hidden is None:
            hidden = v["hidden"]
    ctx = 16 if ctx is None else ctx
    hidden = 64 if hidden is None else hidden
    entrada = Path(entrada)
    dados = entrada.read_bytes()
    saida = Path(saida) if saida else Path(str(entrada) + (".neur1" if acao == "compress" else ".out"))
    t0 = time.perf_counter()
    if acao == "compress":
        out = neural.compress_neural(dados, mode=mode, ctx=int(ctx), hidden=int(hidden),
                                     seed=int(seed), lr=float(lr), mix=bool(mix), steps=int(steps),
                                     progresso=progresso)
        saida.write_bytes(out)
        razao = (len(dados) / len(out)) if out else 0.0
    elif acao == "decompress":
        limite = int(float(limite_mib) * 1024 * 1024)
        res = neural.decompress_neural(dados, limite=limite, lr=float(lr), progresso=progresso)
        saida.write_bytes(res.data)
        out = res.data
        razao = (len(out) / len(dados)) if dados else 0.0
        mode, ctx, hidden, seed = res.mode, res.ctx, res.hidden, res.seed
    else:
        raise ValueError("acao deve ser compress ou decompress")
    dt = time.perf_counter() - t0
    tam_in = len(dados)
    tam_out = len(out)
    mib_s = (max(tam_in, tam_out) / (1024 * 1024)) / dt if dt > 0 else 0.0
    return {
        "ok": True, "comando": "neural", "acao": acao, "modo": mode,
        "entrada": str(entrada), "saida": str(saida),
        "entrada_bytes": tam_in, "saida_bytes": tam_out,
        "razao": round(razao, 4), "tempo_ms": round(dt * 1000, 2), "mib_s": round(mib_s, 3),
        "ctx": int(ctx), "hidden": int(hidden), "seed": int(seed), "lr": float(lr),
        "codec": "neural", "mix": bool(mix), "steps": int(steps),
    }


_FUNCOES = {
    "codecs": op_codecs,
    "compress": op_compress,
    "decompress": op_decompress,
    "deflate": op_deflate,
    "inflate": op_inflate,
    "zip": op_zip,
    "unzip": op_unzip,
    "uncab": op_uncab,
    "un7z": op_un7z,
    "neural": op_neural,
    "codec": op_codec,
    "container": op_container,
    "tar": op_tar,
    "untar": op_untar,
}

_COM_PROGRESSO = {"compress", "decompress", "deflate", "zip", "unzip", "uncab", "un7z", "codec",
                  "container", "tar", "untar", "neural"}


def executar(comando: str, params: dict | None = None, progresso=None) -> dict:
    """Despacha um comando de arquivo (usado pelo daemon)."""
    fn = _FUNCOES.get(comando)
    if fn is None:
        raise ValueError(f"comando desconhecido: {comando!r}")
    kw = dict(params or {})
    kw.pop("progresso", None)
    if progresso is not None and comando in _COM_PROGRESSO:
        kw["progresso"] = progresso
    return fn(**kw)
