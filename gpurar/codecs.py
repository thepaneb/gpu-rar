"""Catálogo e chamadas nativas de codecs/contêineres (Fase 6, Onda 5).

Envolve a API C de ``native/gpurar_core`` (ou ``gpurar_cuda`` quando pedido
explicitamente em ``usar_cuda=True``) sem depender de torch no caminho nativo:
codecs embutidos no ``.gpurar`` (com mini-header/filtros), frames LZ4/Snappy,
contêineres standalone da Onda 4 e perfis ``rapido``/``equilibrado``/``maximo``.
Callbacks de progresso são cooperativos: exceções (ex.: cancelamento do
daemon) pedem cancelamento ao núcleo via ``gpurar_core_cancelar``.
"""

from __future__ import annotations

import ctypes
import os
import struct
from pathlib import Path

from ._libpath import caminho_nativo

__all__ = [
    "ErroCodec", "PERFIS", "disponivel", "motivo_indisponivel", "listar_codecs",
    "info_codec", "id_por_nome", "nome_por_id", "listar_containers",
    "container_id_por_nome", "container_nome", "container_detectar",
    "resolver_algoritmo", "normalizar_filtro", "nome_filtro", "validar_opcoes",
    "resolver_perfil", "comprimir_payload", "descomprimir_payload",
    "comprimir_frame", "descomprimir_frame", "comprimir_gpurar",
    "descomprimir_gpurar", "container_comprimir", "container_descomprimir",
    "cancelar", "info_gpurar", "versao",
]


class ErroCodec(RuntimeError):
    """Erro retornado pelo núcleo nativo (ou opção inválida)."""


PERFIS = {
    "rapido": {"algoritmo": 3, "nivel": 0, "filtro": 0},       # LZ4
    "equilibrado": {"algoritmo": 17, "nivel": 3, "filtro": 0},  # Zstd
    "maximo": {"algoritmo": 20, "nivel": 9, "filtro": 0},       # LZMA2/xz
}

_FILTROS = {"none": 0, "nenhum": 0, "delta": 1, "bcj": 2, "bcj_x86": 2,
            "shuffle": 3, "shuffle4": 3}
_FILTRO_NOMES = {0: "none", 1: "delta", 2: "bcj", 3: "shuffle"}


class _CodecInfo(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32), ("nome", ctypes.c_char * 24),
        ("descricao", ctypes.c_char * 96), ("licenca", ctypes.c_char * 32),
        ("faixa", ctypes.c_int32), ("implementado", ctypes.c_int32),
        ("gpu", ctypes.c_int32), ("nivel_min", ctypes.c_int32),
        ("nivel_max", ctypes.c_int32), ("filtros", ctypes.c_int32),
    ]


_CB = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p)
_CB_NULL = _CB(0)
_LIB = None
_ERRO: str | None = None
_CARREGADO = False
_LIB_CUDA = None
_ERRO_CUDA: str | None = None
_CARREGADO_CUDA = False


def _configurar(lib) -> None:
    # gpurar_core.* exporta os simbolos com prefixo gpurar_core_;
    # gpurar_cuda.* usa gpurar_cuda_* (mesmas assinaturas). Aliasa para que o
    # wrapper Python funcione com qualquer uma das DLLs (usar_cuda=True).
    if not hasattr(lib, "gpurar_core_free"):
        nomes = ("free", "ultimo_erro", "versao", "codec_total",
                 "codec_info_por_indice", "codec_info_por_id", "codec_id_por_nome",
                 "codec_comprimir", "codec_descomprimir",
                 "codec_frame_comprimir", "codec_frame_descomprimir",
                 "gpurar_compress_ex_progresso",
                 "gpurar_decompress_limit_progresso", "container_total",
                 "container_nome", "container_id_por_nome", "container_detectar",
                 "container_comprimir", "container_descomprimir", "cancelar", "crc32")
        for nome in nomes:
            origem = "gpurar_cuda_" + nome
            if hasattr(lib, origem):
                setattr(lib, "gpurar_core_" + nome, getattr(lib, origem))
    lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
    lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
    lib.gpurar_core_versao.restype = ctypes.c_char_p
    lib.gpurar_core_codec_total.restype = ctypes.c_int
    lib.gpurar_core_codec_info_por_indice.argtypes = [
        ctypes.c_int, ctypes.POINTER(_CodecInfo)]
    lib.gpurar_core_codec_info_por_indice.restype = ctypes.c_int
    lib.gpurar_core_codec_info_por_id.argtypes = [
        ctypes.c_int, ctypes.POINTER(_CodecInfo)]
    lib.gpurar_core_codec_info_por_id.restype = ctypes.c_int
    lib.gpurar_core_codec_id_por_nome.argtypes = [ctypes.c_char_p]
    lib.gpurar_core_codec_id_por_nome.restype = ctypes.c_int
    lib.gpurar_core_codec_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_int32, _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_comprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_descomprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_frame_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32,
        _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_frame_comprimir.restype = ctypes.c_int
    lib.gpurar_core_codec_frame_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_codec_frame_descomprimir.restype = ctypes.c_int
    lib.gpurar_core_gpurar_compress_ex_progresso.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, _CB, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_gpurar_compress_ex_progresso.restype = ctypes.c_int
    lib.gpurar_core_gpurar_decompress_limit_progresso.argtypes = [
        ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64, _CB,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_gpurar_decompress_limit_progresso.restype = ctypes.c_int
    lib.gpurar_core_container_total.restype = ctypes.c_int
    lib.gpurar_core_container_nome.argtypes = [ctypes.c_int]
    lib.gpurar_core_container_nome.restype = ctypes.c_char_p
    lib.gpurar_core_container_id_por_nome.argtypes = [ctypes.c_char_p]
    lib.gpurar_core_container_id_por_nome.restype = ctypes.c_int
    lib.gpurar_core_container_detectar.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.gpurar_core_container_detectar.restype = ctypes.c_int
    lib.gpurar_core_container_comprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int32,
        _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_container_comprimir.restype = ctypes.c_int
    lib.gpurar_core_container_descomprimir.argtypes = [
        ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint64,
        _CB, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gpurar_core_container_descomprimir.restype = ctypes.c_int
    if hasattr(lib, "gpurar_core_cancelar"):
        lib.gpurar_core_cancelar.argtypes = [ctypes.c_int32]
        lib.gpurar_core_cancelar.restype = ctypes.c_int
    lib.gpurar_core_crc32.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.gpurar_core_crc32.restype = ctypes.c_uint32


def _carregar(usar_cuda: bool = False):
    global _LIB, _ERRO, _CARREGADO, _LIB_CUDA, _ERRO_CUDA, _CARREGADO_CUDA
    if usar_cuda:
        if _CARREGADO_CUDA:
            return _LIB_CUDA
        _CARREGADO_CUDA = True
        env = os.environ.get("GPURAR_CUDA_DLL")
        cand = Path(env) if env else caminho_nativo("gpurar_cuda")
        if not cand.exists():
            _ERRO_CUDA = f"biblioteca CUDA ausente: {cand}"
            return None
        try:
            lib = ctypes.CDLL(str(cand))
            _configurar(lib)
        except Exception as e:  # noqa: BLE001
            _ERRO_CUDA = f"falha ao carregar {cand}: {e}"
            return None
        _LIB_CUDA = lib
        return lib
    if _CARREGADO:
        return _LIB
    _CARREGADO = True
    env = os.environ.get("GPURAR_CORE_DLL")
    cand = Path(env) if env else caminho_nativo("gpurar_core")
    if not cand.exists():
        _ERRO = (f"biblioteca nativa ausente: {cand} "
                 "(rode tools/build_gpurar_core.ps1 ou tools/build_native_unix.sh)")
        return None
    try:
        lib = ctypes.CDLL(str(cand))
        _configurar(lib)
    except Exception as e:  # noqa: BLE001
        _ERRO = f"falha ao carregar {cand}: {e}"
        return None
    _LIB = lib
    return lib


def _lib(usar_cuda: bool = False):
    lib = _carregar(usar_cuda)
    if lib is None:
        raise ErroCodec(_ERRO_CUDA if usar_cuda else _ERRO)
    return lib


def disponivel() -> bool:
    return _carregar(False) is not None


def motivo_indisponivel() -> str | None:
    _carregar(False)
    return _ERRO


def versao() -> str:
    lib = _lib()
    try:
        p = lib.gpurar_core_versao()
        return p.decode("utf-8", "replace") if p else "?"
    except Exception:
        return "?"


def _erro_nativo(lib) -> str:
    p = lib.gpurar_core_ultimo_erro()
    return p.decode("utf-8", "replace") if p else "erro nativo desconhecido"


def _preparar_cb(lib, progresso):
    if progresso is None:
        return _CB_NULL, None
    guard: dict = {"exc": None}

    def cb(feito, total, _user):
        if guard["exc"] is not None:
            return
        try:
            progresso(int(feito), int(total))
        except BaseException as e:  # noqa: BLE001 - repassa após a chamada C
            guard["exc"] = e
            try:
                if hasattr(lib, "gpurar_core_cancelar"):
                    lib.gpurar_core_cancelar(1)
            except Exception:
                pass

    return _CB(cb), guard


def _pedir_cancelamento(lib, ativo: bool) -> None:
    try:
        if hasattr(lib, "gpurar_core_cancelar"):
            lib.gpurar_core_cancelar(1 if ativo else 0)
    except Exception:
        pass


def _chamar(lib, fn, progresso, chamar, usar_cuda=None):
    """Executa ``chamar(cb)`` retornando bytes; trata progresso/cancelamento."""
    if usar_cuda is None:
        usar_cuda = lib is _LIB_CUDA and lib is not None
    cb, guard = _preparar_cb(lib, progresso)
    _pedir_cancelamento(lib, False)
    try:
        rc, p, n = chamar(cb)
        if guard is not None and guard["exc"] is not None:
            raise guard["exc"]
        if rc != 0:
            raise ErroCodec(_erro_nativo(lib))
        if not p.value:
            return b""
        out = ctypes.string_at(p.value, n.value)
        lib.gpurar_core_free(p)
        return out
    finally:
        _pedir_cancelamento(lib, False)


def _executar_bytes(lib, fn, dados, progresso, *args_meio):
    """Helper para funções C com assinatura (meio..., in, n, ... cb, user, out, out_len)."""
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"
    # Cada wrapper monta a ordem exata; este helper é só para referência.
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Catálogo
# ---------------------------------------------------------------------------
def _info_dict(inf: _CodecInfo) -> dict:
    nome = inf.nome.split(b"\x00", 1)[0].decode("utf-8", "replace")
    desc = inf.descricao.split(b"\x00", 1)[0].decode("utf-8", "replace")
    lic = inf.licenca.split(b"\x00", 1)[0].decode("utf-8", "replace")
    faixa = chr(inf.faixa) if 0 < inf.faixa < 128 else "?"
    if inf.implementado:
        estado = "implementado"
    elif inf.id == 0:
        estado = "reservado"
    elif inf.faixa == ord("B"):
        estado = "fora-escopo"
    else:
        estado = "planejado"
    return {
        "id": int(inf.id), "nome": nome, "descricao": desc, "licenca": lic,
        "faixa": faixa, "implementado": bool(inf.implementado),
        "gpu": bool(inf.gpu), "nivel_min": int(inf.nivel_min),
        "nivel_max": int(inf.nivel_max), "filtros": int(inf.filtros),
        "estado": estado,
    }


def listar_codecs() -> list[dict]:
    lib = _lib()
    total = int(lib.gpurar_core_codec_total())
    out = []
    for i in range(total):
        inf = _CodecInfo()
        if lib.gpurar_core_codec_info_por_indice(i, ctypes.byref(inf)) != 0:
            raise ErroCodec(_erro_nativo(lib))
        out.append(_info_dict(inf))
    return out


def info_codec(id_ou_nome) -> dict:
    lib = _lib()
    cid = resolver_algoritmo(id_ou_nome)
    inf = _CodecInfo()
    if lib.gpurar_core_codec_info_por_id(cid, ctypes.byref(inf)) != 0:
        raise ErroCodec(f"codec desconhecido: {id_ou_nome!r}")
    return _info_dict(inf)


def id_por_nome(nome: str) -> int | None:
    lib = _lib()
    try:
        c = str(nome).encode("utf-8")
    except Exception:
        return None
    cid = int(lib.gpurar_core_codec_id_por_nome(c))
    return cid if cid >= 0 else None


def nome_por_id(cid: int) -> str | None:
    try:
        return info_codec(int(cid))["nome"]
    except ErroCodec:
        return None


def listar_containers() -> list[dict]:
    lib = _lib()
    total = int(lib.gpurar_core_container_total())
    out = []
    for cid in range(1, total + 1):
        p = lib.gpurar_core_container_nome(cid)
        if p:
            out.append({"id": cid, "nome": p.decode("utf-8", "replace")})
    return out


def container_id_por_nome(nome) -> int | None:
    if isinstance(nome, int):
        ids = {c["id"] for c in listar_containers()}
        return int(nome) if int(nome) in ids else None
    lib = _lib()
    c = str(nome).encode("utf-8")
    cid = int(lib.gpurar_core_container_id_por_nome(c))
    return cid if cid >= 0 else None


def container_nome(cid: int) -> str | None:
    lib = _lib()
    p = lib.gpurar_core_container_nome(int(cid))
    return p.decode("utf-8", "replace") if p else None


def container_detectar(dados: bytes) -> int:
    lib = _lib()
    buf = dados if dados else b"\x00"
    return int(lib.gpurar_core_container_detectar(buf, len(dados)))


# ---------------------------------------------------------------------------
# Opções/filtros/perfis
# ---------------------------------------------------------------------------
def resolver_algoritmo(valor) -> int:
    if isinstance(valor, bool):
        raise ErroCodec(f"algoritmo inválido: {valor!r}")
    if isinstance(valor, int):
        if id_codec_existe(valor):
            return valor
        raise ErroCodec(f"algoritmo inválido: {valor}")
    s = str(valor).strip()
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return resolver_algoritmo(int(s))
    cid = id_por_nome(s.lower())
    if cid is None:
        raise ErroCodec(f"algoritmo desconhecido: {valor!r}")
    return cid


def id_codec_existe(cid: int) -> bool:
    lib = _carregar(False)
    if lib is None:
        return False
    inf = _CodecInfo()
    return lib.gpurar_core_codec_info_por_id(int(cid), ctypes.byref(inf)) == 0


def normalizar_filtro(filtro) -> int:
    if isinstance(filtro, int) and not isinstance(filtro, bool):
        if 0 <= filtro <= 3:
            return filtro
        raise ErroCodec(f"filtro inválido: {filtro}")
    s = str(filtro).strip().lower()
    if s in _FILTROS:
        return _FILTROS[s]
    raise ErroCodec(f"filtro desconhecido: {filtro!r} (use none, delta, bcj ou shuffle)")


def nome_filtro(filtro: int) -> str:
    return _FILTRO_NOMES.get(int(filtro), "none")


def validar_opcoes(cid: int, nivel: int, filtro: int) -> dict:
    info = info_codec(cid)
    if not info["implementado"]:
        raise ErroCodec(f"codec {info['nome']} ainda não implementado nesta build")
    nivel = int(nivel)
    filtro = normalizar_filtro(filtro)
    if info["nivel_min"] == 0 and info["nivel_max"] == 0:
        if nivel != 0:
            raise ErroCodec(f"codec {info['nome']} não aceita nível (use 0)")
    elif nivel != 0 and not (info["nivel_min"] <= nivel <= info["nivel_max"]):
        raise ErroCodec(
            f"codec {info['nome']} aceita nível 0 (padrão) ou "
            f"{info['nivel_min']}..{info['nivel_max']}")
    if filtro != 0 and (info["filtros"] & (1 << filtro)) == 0:
        raise ErroCodec(f"codec {info['nome']} não suporta o filtro selecionado")
    return info


def resolver_perfil(nome: str) -> dict:
    key = str(nome).strip().lower()
    if key not in PERFIS:
        raise ErroCodec(f"perfil desconhecido: {nome!r} (use rapido, equilibrado ou maximo)")
    p = dict(PERFIS[key])
    p["perfil"] = key
    return p


# ---------------------------------------------------------------------------
# Payloads/frames/.gpurar/contêineres
# ---------------------------------------------------------------------------
def comprimir_payload(cid_or_nome, dados: bytes, nivel: int = 0, filtro=0,
                      progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = resolver_algoritmo(cid_or_nome)
    filtro_i = normalizar_filtro(filtro)
    validar_opcoes(cid, int(nivel), filtro_i)
    buf = dados if dados else b"\x00"
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)

    def chamar(cb):
        rc = lib.gpurar_core_codec_comprimir(
            cid, buf, len(dados), int(nivel), filtro_i, cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def descomprimir_payload(cid_or_nome, dados: bytes, max_out: int = 1 << 30,
                         progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = resolver_algoritmo(cid_or_nome)
    info = info_codec(cid)
    if not info["implementado"]:
        raise ErroCodec(f"codec {info['nome']} ainda não implementado nesta build")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_codec_descomprimir(
            cid, buf, len(dados), int(max_out), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def comprimir_frame(cid_or_nome, dados: bytes, nivel: int = 0, progresso=None,
                    usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = resolver_algoritmo(cid_or_nome)
    if cid not in (3, 4):
        raise ErroCodec("frame só é suportado para lz4 (3) e snappy (4)")
    validar_opcoes(cid, int(nivel), 0)
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_codec_frame_comprimir(
            cid, buf, len(dados), int(nivel), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def descomprimir_frame(cid_or_nome, dados: bytes, max_out: int = 1 << 30,
                       progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = resolver_algoritmo(cid_or_nome)
    if cid not in (3, 4):
        raise ErroCodec("frame só é suportado para lz4 (3) e snappy (4)")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_codec_frame_descomprimir(
            cid, buf, len(dados), int(max_out), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def comprimir_gpurar(dados: bytes, chunk_size: int, algoritmo=2, nivel: int = 0,
                     filtro=0, progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = resolver_algoritmo(algoritmo)
    filtro_i = normalizar_filtro(filtro)
    if cid in (1, 2):
        if int(nivel) != 0 or filtro_i != 0:
            raise ErroCodec("alg1/alg2 não aceitam --nivel/--filtro (use um codec novo)")
        info = info_codec(cid)
    else:
        info = validar_opcoes(cid, int(nivel), filtro_i)
    if not info["implementado"]:
        raise ErroCodec(f"codec {info['nome']} ainda não implementado nesta build")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"
    chunk = int(chunk_size)
    if chunk <= 0:
        chunk = 1 << 20
    if chunk > (16 << 20):
        raise ErroCodec("chunk inválido (máximo 16 MiB no núcleo nativo)")

    def chamar(cb):
        rc = lib.gpurar_core_gpurar_compress_ex_progresso(
            buf, len(dados), chunk, cid, int(nivel), filtro_i, cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def descomprimir_gpurar(dados: bytes, max_out: int = 1 << 30, progresso=None,
                        usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_gpurar_decompress_limit_progresso(
            buf, len(dados), int(max_out), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def container_comprimir(cid_or_nome, dados: bytes, nivel: int = 0,
                        progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = container_id_por_nome(cid_or_nome)
    if cid is None:
        raise ErroCodec(f"formato de container desconhecido: {cid_or_nome!r}")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_container_comprimir(
            cid, buf, len(dados), int(nivel), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def container_descomprimir(cid_or_nome, dados: bytes, max_out: int = 1 << 30,
                           progresso=None, usar_cuda: bool = False) -> bytes:
    lib = _lib(usar_cuda)
    cid = container_id_por_nome(cid_or_nome)
    if cid is None:
        raise ErroCodec(f"formato de container desconhecido: {cid_or_nome!r}")
    p = ctypes.c_void_p()
    n = ctypes.c_uint64(0)
    buf = dados if dados else b"\x00"

    def chamar(cb):
        rc = lib.gpurar_core_container_descomprimir(
            cid, buf, len(dados), int(max_out), cb, None,
            ctypes.byref(p), ctypes.byref(n))
        return rc, p, n

    return _chamar(lib, None, progresso, chamar, usar_cuda)


def cancelar(ativo: bool = True) -> None:
    lib = _carregar(False)
    if lib is not None:
        _pedir_cancelamento(lib, ativo)


def info_gpurar(blob: bytes) -> dict:
    """Lê metadados do header .gpurar (versão, codec do primeiro chunk, nível/filtro)."""
    res = {"versao": None, "formato": "gpurar", "algoritmo": None,
           "codec": None, "nivel": 0, "filtro": 0, "filtro_nome": "none",
           "chunks": 0}
    if len(blob) < 24 or blob[:6] != b"GPURAR":
        return res
    versao = blob[6]
    alg_hdr = blob[7]
    nchunks = struct.unpack_from("<Q", blob, 16)[0]
    res["versao"] = versao
    res["algoritmo"] = alg_hdr
    res["chunks"] = int(nchunks)
    alg_chunk = alg_hdr
    nivel = 0
    filtro = 0
    off = 24
    if nchunks > 0 and len(blob) >= off + 20:
        _clen, _crc, comp = struct.unpack_from("<QIQ", blob, off)
        off += 20
        if versao == 2:
            alg_chunk = blob[off] if off < len(blob) else 0
            off += 1
        payload_off = off
        if alg_chunk != 0 and comp >= 16 and payload_off + 4 <= len(blob):
            nivel = blob[payload_off + 2]
            filtro = blob[payload_off + 3]
    cid = alg_chunk if alg_chunk != 0 else (alg_hdr if alg_hdr != 0 else 0)
    nome = nome_por_id(cid) if cid else "stored"
    res["algoritmo"] = alg_hdr
    res["codec"] = nome or str(cid)
    res["nivel"] = int(nivel)
    res["filtro"] = int(filtro)
    res["filtro_nome"] = nome_filtro(filtro)
    return res
