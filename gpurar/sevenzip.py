"""Leitor/extrator 7z faseado (fase 1).

Usa o binário nativo `un7z.exe` (LZMA SDK, domínio público) para listar e
extrair arquivos .7z com verificação de caminhos e limite de tamanho.

Fase 1 (codecs suportados pelo LZMA SDK): Copy, LZMA, LZMA2, BCJ, Delta, PPMd7.
Arquivos criptografados ou com codecs não suportados falham com erro claro.
"""
from __future__ import annotations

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


def listar_7z(arquivo: str | os.PathLike) -> list[Entrada7z]:
    exe = _exe_un7z()
    r = subprocess.run([str(exe), "list", str(arquivo)], capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        raise RuntimeError(f"falha ao listar 7z: {msg}")
    out: list[Entrada7z] = []
    for ln in r.stdout.splitlines():
        if not ln.strip():
            continue
        # formato: D|F \t tamanho \t nome
        parts = ln.split("\t", 2)
        if len(parts) != 3:
            continue
        tipo, tam, nome = parts
        out.append(Entrada7z(nome=nome, tamanho=int(tam), eh_dir=(tipo.strip() == "D")))
    return out


def extrair_7z(arquivo: str | os.PathLike, saida: str | os.PathLike, *, limite_mib: int = 2048) -> list[str]:
    exe = _exe_un7z()
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    cmd = [str(exe), "extract", str(arquivo), str(saida), "--limite-mib", str(int(limite_mib))]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip()
        raise RuntimeError(f"falha ao extrair 7z: {msg}")
    extraidos: list[str] = []
    for ln in r.stdout.splitlines():
        if ln.startswith("OK\t"):
            extraidos.append(ln.split("\t", 2)[1])
    return extraidos
