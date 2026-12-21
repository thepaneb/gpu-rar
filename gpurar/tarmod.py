"""TAR ustar seguro (criação e extração) para paridade Python/daemon.

- ``escrever_tar(entradas)`` cria um tar POSIX ustar com arquivos regulares
  (sem pastas/symlinks), nomes <=100 bytes, CRC/checksum ustar correto e
  trailer de dois blocos zero.
- ``extrair_tar_seguro(blob, destino, limite_bytes, progresso)`` valida
  checksum/tamanho/blocos finais e extrai apenas arquivos regulares e
  diretórios, recusando caminhos absolutos/`,,..``/backslash/drive, symlinks,
  hardlinks, dispositivos, PAX/GNU longname e lixo não-zero após o trailer.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

__all__ = ["escrever_tar", "extrair_tar_seguro", "pasta_untar_padrao"]

_BLOCK = 512


def _octal(valor: int, largura: int) -> bytes:
    if valor < 0:
        raise ValueError("valor octal negativo")
    texto = format(valor, "o")
    if len(texto) > largura - 1:
        raise ValueError("valor grande demais para campo octal do tar")
    return (texto.rjust(largura - 1, "0") + "\0").encode("ascii")


def _parse_octal(campo: bytes) -> int:
    s = campo.strip(b" \0")
    if not s:
        return 0
    try:
        texto = s.decode("ascii")
        if any(c not in "01234567" for c in texto):
            raise ValueError
        return int(texto, 8)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"campo octal tar inválido: {s!r}") from e


def _campo_cstr(campo: bytes) -> str:
    fim = campo.find(b"\0")
    if fim < 0:
        fim = len(campo)
    return campo[:fim].decode("utf-8", "replace")


def _normalizar_caminho(nome: str) -> str:
    if "\\" in nome or ":" in nome or nome.startswith("/"):
        raise ValueError(f"caminho inseguro no tar: {nome!r}")
    s = nome
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or s == ".":
        return ""
    partes = []
    for seg in s.split("/"):
        if seg == "" or seg == "." or seg == "..":
            raise ValueError(f"caminho inseguro no tar: {nome!r}")
        partes.append(seg)
    return "/".join(partes)


def escrever_tar(entradas, progresso=None) -> tuple[bytes, list[str], int]:
    """Retorna (bytes_tar, nomes, total_bytes_originais)."""
    caminhos = [Path(p) for p in (entradas if isinstance(entradas, (list, tuple)) else [entradas])]
    if not caminhos:
        raise ValueError("informe ao menos um arquivo para o tar")
    nomes: list[str] = []
    total_orig = 0
    buf = bytearray()
    for p in caminhos:
        try:
            st = os.lstat(p)
        except OSError as e:
            raise ValueError(f"erro lendo metadados de {p}: {e}") from e
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"tar: apenas arquivos regulares são suportados (sem pastas/symlinks): {p}")
        nome = p.name
        nb = nome.encode("utf-8")
        if not nb or len(nb) > 100:
            raise ValueError(f"nome grande demais para tar ustar (<=100 bytes): {nome!r}")
        if nome in nomes:
            raise ValueError(f"nome duplicado no tar: {nome}")
        dados = p.read_bytes()
        if len(dados) >= (1 << 33):
            raise ValueError(f"arquivo grande demais para tar: {p}")
        hdr = bytearray(_BLOCK)
        hdr[: len(nb)] = nb
        hdr[100:108] = _octal(0o644, 8)
        hdr[108:116] = _octal(0, 8)
        hdr[116:124] = _octal(0, 8)
        hdr[124:136] = _octal(len(dados), 12)
        hdr[136:148] = _octal(int(st.st_mtime) & 0xFFFFFFFF, 12)
        hdr[148:156] = b" " * 8
        hdr[156] = ord("0")
        hdr[257:263] = b"ustar\0"
        hdr[263:265] = b"00"
        soma = sum(hdr)
        hdr[148:156] = (f"{soma:06o}\0 ".encode("ascii"))
        buf += hdr
        buf += dados
        buf += b"\0" * ((_BLOCK - (len(dados) % _BLOCK)) % _BLOCK)
        nomes.append(nome)
        total_orig += len(dados)
        if progresso is not None:
            progresso(total_orig, total_orig)  # progresso incremental por arquivo
    buf += b"\0" * (2 * _BLOCK)
    if progresso is not None and total_orig == 0:
        progresso(0, 0)
    return bytes(buf), nomes, total_orig


def _destino_seguro(raiz: Path, rel: str) -> Path:
    raiz_r = raiz.resolve()
    alvo = raiz_r
    for seg in rel.split("/"):
        alvo = alvo / seg
        try:
            if alvo.is_symlink():
                raise ValueError(f"caminho com symlink recusado no tar: {rel!r}")
        except OSError:
            pass
    dest = alvo.resolve()
    if dest != raiz_r and raiz_r not in dest.parents:
        raise ValueError(f"caminho escapa da pasta de saída: {rel!r}")
    return dest


def extrair_tar_seguro(tar: bytes, destino, limite_bytes: int | None = None,
                       progresso=None) -> tuple[list[str], int]:
    if len(tar) < 1024 or len(tar) % _BLOCK != 0:
        raise ValueError("tar inválido/truncado (tamanho não múltiplo de 512 ou sem blocos finais)")
    raiz = Path(destino)
    raiz.mkdir(parents=True, exist_ok=True)
    arquivos: list[str] = []
    total = 0
    pos = 0
    fim = False
    while pos + _BLOCK <= len(tar):
        hdr = tar[pos : pos + _BLOCK]
        if all(b == 0 for b in hdr):
            if pos + 1024 > len(tar):
                raise ValueError("tar truncado (segundo bloco zero ausente)")
            if any(b != 0 for b in tar[pos:]):
                raise ValueError("tar: dados não-zero após bloco final")
            fim = True
            break
        esperado = _parse_octal(hdr[148:156])
        soma = 256 + sum(hdr[:148]) + sum(hdr[156:])
        if soma != esperado:
            raise ValueError(f"tar: checksum inválido em offset {pos} "
                             f"(esperado {esperado:o}, calculado {soma:o})")
        size = _parse_octal(hdr[124:136])
        if size > (1 << 33):
            raise ValueError("tar: tamanho grande demais")
        nome = _campo_cstr(hdr[0:100])
        prefixo = _campo_cstr(hdr[345:500])
        completo = f"{prefixo}/{nome}" if prefixo else nome
        rel = _normalizar_caminho(completo)
        tipo = hdr[156:157]
        data_pos = pos + _BLOCK
        data_fim = data_pos + size
        if data_fim > len(tar):
            raise ValueError(f"tar: entrada truncada: {completo!r}")
        pad = (-size) % _BLOCK
        prox = data_fim + pad
        if prox > len(tar):
            raise ValueError(f"tar: padding truncado em {completo!r}")
        if tipo == b"5":
            if size != 0:
                raise ValueError(f"tar: diretório com tamanho != 0: {completo!r}")
            if rel:
                alvo = _destino_seguro(raiz, rel)
                if alvo.exists() and not alvo.is_dir():
                    raise ValueError(f"tar: caminho de diretório conflita com arquivo: {rel!r}")
                alvo.mkdir(parents=True, exist_ok=True)
        elif tipo in (b"0", b"\0"):
            if not rel:
                raise ValueError(f"tar: arquivo com nome vazio/inválido: {completo!r}")
            total += size
            if limite_bytes is not None and total > int(limite_bytes):
                raise ValueError(
                    f"limite de extração excedido (tar bomb?): {total} bytes > {int(limite_bytes)}")
            alvo = _destino_seguro(raiz, rel)
            if alvo.exists() and alvo.is_dir():
                raise ValueError(f"tar: arquivo conflita com diretório: {rel!r}")
            alvo.parent.mkdir(parents=True, exist_ok=True)
            alvo.write_bytes(tar[data_pos:data_fim])
            arquivos.append(rel)
            if progresso is not None:
                progresso(total, limite_bytes if limite_bytes is not None else max(total, len(tar[pos:])))
        else:
            raise ValueError(f"tar: tipo de entrada não suportado (0x{tipo.hex() or '00'}) em {completo!r}")
        pos = prox
    if not fim:
        raise ValueError("tar: blocos finais ausentes/truncado")
    if progresso is not None and not arquivos:
        progresso(0, 0)
    return arquivos, total


def pasta_untar_padrao(entrada: str) -> Path:
    nome = Path(entrada).name
    low = nome.lower()
    for suf in (".tar.gz", ".tar.bz2", ".tar.xz", ".tar.zst", ".tar.br", ".tar.lz4",
                ".tar.lzfse", ".tar.lzma", ".tar.z", ".tar", ".tgz", ".tbz2", ".tbz",
                ".txz", ".tzst"):
        if low.endswith(suf):
            base = nome[: len(nome) - len(suf)]
            return Path(base or "extraido")
    base = Path(nome).stem
    return Path(base or "extraido")
