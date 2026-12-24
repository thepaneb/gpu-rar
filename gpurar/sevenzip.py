"""Leitor/extrator 7z faseado (fase 1).

Prefere a API do core nativo (`gpurar_core_7z_extrair`) quando disponível;
faz fallback para o binário `un7z.exe` (LZMA SDK, domínio público).

Fase 1 (codecs suportados pelo LZMA SDK): Copy, LZMA, LZMA2, BCJ, Delta, PPMd7.
Arquivos criptografados ou com codecs não suportados falham com erro claro.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Entrada7z:
    nome: str
    tamanho: int
    eh_dir: bool


def _exe_un7z() -> Path:
    raiz = Path(__file__).resolve().parents[1]
    exe = raiz / "native" / ("un7z.exe" if os.name == "nt" else "un7z")
    if not exe.exists():
        raise FileNotFoundError(f"binário un7z não encontrado: {exe}")
    return exe


def _core_lib():
    raiz = Path(__file__).resolve().parents[1]
    dll = raiz / "native" / ("gpurar_core.dll" if os.name == "nt" else "libgpurar_core.so")
    if not dll.exists():
        return None
    try:
        lib = ctypes.CDLL(str(dll))
        lib.gpurar_core_ultimo_erro.restype = ctypes.c_char_p
        lib.gpurar_core_free.restype = None
        lib.gpurar_core_free.argtypes = [ctypes.c_void_p]
        lib.gpurar_core_7z_extrair.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
        lib.gpurar_core_7z_extrair.restype = ctypes.c_int
        # listar (opcional em builds antigos)
        try:
            lib.gpurar_core_7z_listar.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint64)]
            lib.gpurar_core_7z_listar.restype = ctypes.c_int
        except Exception:
            pass
        try:
            lib.gpurar_core_7z_definir_senha.argtypes = [ctypes.c_char_p]
            lib.gpurar_core_7z_definir_senha.restype = ctypes.c_int
        except Exception:
            pass
        return lib
    except Exception:
        return None


def _parse_lista(txt: str) -> list[Entrada7z]:
    out: list[Entrada7z] = []
    for ln in txt.splitlines():
        if not ln.strip():
            continue
        parts = ln.split("\t", 2)
        if len(parts) != 3:
            continue
        tipo, tam, nome = parts
        out.append(Entrada7z(nome=nome, tamanho=int(tam), eh_dir=(tipo.strip() == "D")))
    return out


def _set_senha(lib, senha: str | None):
    if lib is None or not hasattr(lib, "gpurar_core_7z_definir_senha"):
        return
    if senha is None:
        lib.gpurar_core_7z_definir_senha(None)
    else:
        lib.gpurar_core_7z_definir_senha(str(senha).encode("utf-8"))


def listar_7z(arquivo: str | os.PathLike, *, senha: str | None = None) -> list[Entrada7z]:
    lib = _core_lib()
    if lib is not None and hasattr(lib, "gpurar_core_7z_listar"):
        _set_senha(lib, senha)
        p = ctypes.c_void_p(); n = ctypes.c_uint64(0)
        rc = lib.gpurar_core_7z_listar(str(arquivo).encode("utf-8"), ctypes.byref(p), ctypes.byref(n))
        if rc == 0:
            txt = ctypes.string_at(p, n.value).decode("utf-8", "replace")
            lib.gpurar_core_free(p)
            _set_senha(lib, None)
            return _parse_lista(txt)
        err = lib.gpurar_core_ultimo_erro()
        msg = err.decode("utf-8", "replace") if err else "erro desconhecido"
        _set_senha(lib, None)
        raise RuntimeError(f"falha ao listar 7z (core): {msg}")

    exe = _exe_un7z()
    cmd = [str(exe), "list", str(arquivo)]
    if senha: cmd += ["--senha", str(senha)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        raise RuntimeError(f"falha ao listar 7z: {msg}")
    return _parse_lista(r.stdout)


def extrair_7z(arquivo: str | os.PathLike, saida: str | os.PathLike, *, limite_mib: int = 2048, senha: str | None = None) -> list[str]:
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    # prefere core DLL
    lib = _core_lib()
    if lib is not None:
        _set_senha(lib, senha)
        rc = lib.gpurar_core_7z_extrair(str(arquivo).encode("utf-8"), str(saida).encode("utf-8"), int(limite_mib))
        if rc == 0:
            _set_senha(lib, None)
            nomes: list[str] = []
            for p in sorted(saida.rglob("*")):
                if p.is_file():
                    nomes.append(p.relative_to(saida).as_posix())
            return nomes
        err = lib.gpurar_core_ultimo_erro()
        msg = err.decode("utf-8", "replace") if err else "erro desconhecido"
        _set_senha(lib, None)
        raise RuntimeError(f"falha ao extrair 7z (core): {msg}")

    # fallback exe
    exe = _exe_un7z()
    cmd = [str(exe), "extract", str(arquivo), str(saida), "--limite-mib", str(int(limite_mib))]
    if senha: cmd += ["--senha", str(senha)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        raise RuntimeError(f"falha ao extrair 7z: {msg}")
    extraidos: list[str] = []
    for ln in r.stdout.splitlines():
        if ln.startswith("OK\t"):
            extraidos.append(ln.split("\t", 2)[1])
    return extraidos
