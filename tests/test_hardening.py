"""Testes de hardening do backlog da Fase 6 (após Onda 5).

Cobre a paridade Python/daemon/GUI para TAR ustar seguro (Onda 4 existia só na
CLI Rust), além de casos de segurança: path traversal, caminho absoluto,
symlink/hardlink/dispositivo, checksum inválido, truncamento, lixo após o
trailer, limites de expansão, interop com ``tarfile`` e formatos comprimidos
(gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse). Também valida o smoke de packaging
quando a release local está presente (sem falhar se ausente no CI).

Uso: .venv\\Scripts\\python.exe tests\\test_hardening.py
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from gpurar import cli, ops, tarmod  # noqa: E402


def _tar_bytes(membros) -> bytes:
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        for nome, tipo, dados, link in membros:
            ti = tarfile.TarInfo(nome)
            ti.type = tipo
            if tipo == tarfile.SYMTYPE:
                ti.linkname = link or "../fora"
                ti.size = 0
                tf.addfile(ti)
            elif tipo == tarfile.LNKTYPE:
                ti.linkname = link or "a.txt"
                ti.size = 0
                tf.addfile(ti)
            elif tipo in (tarfile.DIRTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE):
                ti.size = 0
                tf.addfile(ti)
            else:
                ti.size = len(dados)
                tf.addfile(ti, io.BytesIO(dados))
    return bio.getvalue()


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    def rodar(argv):
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            rc = cli.main(list(argv))
        return rc, so.getvalue(), se.getvalue()

    def rodar_json(argv):
        rc, out, err = rodar(argv + ["--json"])
        try:
            j = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        except Exception:  # noqa: BLE001
            j = {"_raw": out}
        return rc, j, err

    print("[tarmod: escrita/leitura ustar e interop tarfile]")
    with tempfile.TemporaryDirectory(prefix="gpurar_hard_tar_") as td:
        d = Path(td)
        f1 = d / "a.txt"
        f2 = d / "b.bin"
        fz = d / "vazio.dat"
        f1.write_bytes(b"gpu-rar hardening tar! " * 300)
        f2.write_bytes(bytes(range(256)) * 12)
        fz.write_bytes(b"")
        blob, nomes, tot = tarmod.escrever_tar([f1, f2, fz])
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tf:
            nomes_tf = sorted(m.name for m in tf.getmembers())
            lidos = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
        checa(nomes == ["a.txt", "b.bin", "vazio.dat"] and len(blob) % 512 == 0 and
              blob[-1024:] == bytes(1024) and nomes_tf == sorted(nomes) and
              lidos["a.txt"] == f1.read_bytes() and lidos["b.bin"] == f2.read_bytes() and
              lidos["vazio.dat"] == b"" and tot == len(f1.read_bytes()) + len(f2.read_bytes()),
              "escrever_tar: ustar válido lido pelo tarfile")
        ud = d / "u_direto"
        arqs, tot2 = tarmod.extrair_tar_seguro(blob, ud)
        checa(sorted(arqs) == sorted(nomes) and tot2 == tot and
              (ud / "a.txt").read_bytes() == f1.read_bytes() and
              (ud / "vazio.dat").read_bytes() == b"",
              "extrair_tar_seguro: roundtrip direto")
        # tarfile Python com diretório + arquivo
        bio = io.BytesIO()
        with tarfile.open(fileobj=bio, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            ti = tarfile.TarInfo("pasta")
            ti.type = tarfile.DIRTYPE
            tf.addfile(ti)
            ti = tarfile.TarInfo("pasta/x.txt")
            ti.size = 1234
            tf.addfile(ti, io.BytesIO(b"Z" * 1234))
        ud2 = d / "u_pytarfile"
        arqs2, tot_2 = tarmod.extrair_tar_seguro(bio.getvalue(), ud2)
        checa(arqs2 == ["pasta/x.txt"] and tot_2 == 1234 and
              (ud2 / "pasta" / "x.txt").read_bytes() == b"Z" * 1234,
              "extrair_tar_seguro: tarfile Python (diretório + arquivo)")
        # segurança: entradas maliciosas
        for rotulo, membros in (
            ("traversal", [("../evil.txt", tarfile.REGTYPE, b"x", None)]),
            ("absoluto", [("/abs.txt", tarfile.REGTYPE, b"x", None)]),
            ("symlink", [("link", tarfile.SYMTYPE, b"", "../fora")]),
            ("hardlink", [("hard", tarfile.LNKTYPE, b"", "a.txt")]),
            ("fifo", [("fifo", tarfile.FIFOTYPE, b"", None)]),
            ("chr", [("dev", tarfile.CHRTYPE, b"", None)]),
        ):
            mal = _tar_bytes(membros)
            rm = d / f"mal_{rotulo}.tar"
            rm.write_bytes(mal)
            rc, j, _ = rodar_json(["untar", str(rm), "-o", str(d / f"out_{rotulo}")])
            checa(rc != 0 and j.get("ok") is False and
                  not (d / "evil.txt").exists() and not (d / "abs.txt").exists() and
                  not (d / f"out_{rotulo}" / "link").exists(),
                  f"untar rejeita entrada maliciosa ({rotulo})")
        # checksum inválido, truncamento e lixo após trailer
        bad = bytearray(blob)
        bad[0] ^= 0xFF
        (d / "bad_checksum.tar").write_bytes(bytes(bad))
        rc, j, _ = rodar_json(["untar", str(d / "bad_checksum.tar"), "-o", str(d / "o1")])
        checa(rc != 0 and "checksum" in j.get("erro", "").lower(),
              "untar rejeita checksum inválido")
        (d / "trunc.tar").write_bytes(blob[:-700])
        rc, j, _ = rodar_json(["untar", str(d / "trunc.tar"), "-o", str(d / "o2")])
        checa(rc != 0 and j.get("ok") is False, "untar rejeita tar truncado")
        (d / "lixo.tar").write_bytes(blob + b"\x01" * 512)
        rc, j, _ = rodar_json(["untar", str(d / "lixo.tar"), "-o", str(d / "o3")])
        checa(rc != 0 and j.get("ok") is False,
              "untar rejeita lixo não-zero após bloco final")

        print("[CLI Python: tar/untar com formatos, progresso e limites]")
        for nome, fmt_esp in (
            ("a.tar", "tar"), ("a.tar.gz", "gzip"), ("a.tar.bz2", "bzip2"),
            ("a.tar.xz", "xz"), ("a.tar.zst", "zstd"), ("a.tar.br", "brotli"),
            ("a.tar.lz4", "lz4"), ("a.tar.lzfse", "lzfse"), ("a.tar.lzma", "lzma"),
        ):
            arq = d / nome
            ud = d / ("untar_" + nome.replace(".", "_"))
            rc, j1, _ = rodar_json(["tar", str(f1), str(f2), str(fz), "-o", str(arq),
                                    "--formato", "auto"])
            rc2, j2, _ = rodar_json(["untar", str(arq), "-o", str(ud), "--formato", "auto"])
            checa(rc == 0 and j1.get("ok") is True and j1.get("formato") == fmt_esp and
                  j1.get("arquivos") == ["a.txt", "b.bin", "vazio.dat"] and
                  rc2 == 0 and j2.get("ok") is True and j2.get("formato") == fmt_esp and
                  (ud / "a.txt").read_bytes() == f1.read_bytes() and
                  (ud / "b.bin").read_bytes() == f2.read_bytes() and
                  (ud / "vazio.dat").read_bytes() == b"",
                  f"CLI tar/untar {nome} ({fmt_esp}) roundtrip + JSON")
        # progresso em tar/untar gzip e extensão forçada
        arq = d / "prog.tar.gz"
        rc, out, err = rodar(["tar", str(f1), str(f2), "-o", str(arq), "--formato", "auto",
                              "--progresso", "--json"])
        ev = []
        for linha in err.splitlines():
            if linha.strip():
                try:
                    ev.append(json.loads(linha))
                except Exception:
                    pass
        rc2, j2, _ = rodar_json(["untar", str(arq), "-o", str(d / "u_prog"),
                                 "--formato", "auto", "--progresso"])
        checa(rc == 0 and rc2 == 0 and len(ev) >= 2 and
              all(e.get("evento") == "progresso" for e in ev) and
              j2.get("n_arquivos") == 2 and
              (d / "u_prog" / "a.txt").read_bytes() == f1.read_bytes(),
              f"CLI tar/untar --progresso ({len(ev)} eventos) e formato auto")
        # erros
        for argv, trecho in (
            (["tar", str(f1), "-o", str(d / "x.foo"), "--formato", "auto"], "formato"),
            (["tar", str(d), "-o", str(d / "d.tar")], "regulares"),
            (["untar", str(d / "a.tar.gz"), "-o", str(d / "ux"), "--formato", "inexistente"], "formato"),
            (["untar", str(d / "a.tar.gz"), "-o", str(d / "ux2"), "--formato", "tar"], "tar"),
        ):
            rc, j, _ = rodar_json(argv)
            checa(rc != 0 and j.get("ok") is False and
                  (trecho in j.get("erro", "").lower() or trecho == "tar"),
                  f"CLI tar/untar erro esperado ({trecho}): {j.get('erro', '')[:60]}")
        # limite de expansão
        grande = d / "grande.bin"
        grande.write_bytes(bytes(1200 * 1024))
        arq = d / "grande.tar"
        rc, _, _ = rodar_json(["tar", str(grande), "-o", str(arq), "--formato", "tar"])
        rc2, j2, _ = rodar_json(["untar", str(arq), "-o", str(d / "u_grande"),
                                 "--limite-mib", "1"])
        checa(rc == 0 and rc2 != 0 and j2.get("ok") is False and
              "limite" in j2.get("erro", "").lower(),
              "untar --limite-mib 1 rejeita tar de 1,2 MiB")

        print("[GUI Python e daemon: tar/untar]")
        from gpurar import gui, daemon_client as dc
        checa(any(c == "tar" for c, _ in gui._OPERACOES) and
              any(c == "untar" for c, _ in gui._OPERACOES) and
              gui._saida_sugerida("tar", str(f1)).endswith(".tar"),
              "GUI lista operações tar/untar e saída .tar")
        opcoes_fake = {"device": "cpu", "streams": 1, "parsing": "guloso", "podar": 3,
                       "iteracoes": 3, "workers": 0, "chunk_mib": 1.0, "perfil": "personalizado",
                       "algoritmo": "2", "nivel": 5, "filtro": "none", "limite_mib": 77}
        pt = gui.App._params_job({"comando": "tar", "params": {"entradas": ["a"], "saida": "b.tar"}},
                                 opcoes_fake)
        pu = gui.App._params_job({"comando": "untar", "params": {"entrada": "b.tar", "saida": "p"}},
                                 opcoes_fake)
        linha_tar = gui.App._linha_log({"comando": "tar"}, {
            "comando": "tar", "formato": "gzip", "n_arquivos": 2,
            "entrada_bytes": 10, "saida_bytes": 20, "tempo_ms": 1.0})
        checa(pt.get("nivel") == 5 and pu.get("limite_mib") == 77 and
              "tar (gzip)" in linha_tar and "2 arquivo(s)" in linha_tar,
              "GUI _params_job/_linha_log para tar/untar")
        disc = d / "disc.json"
        try:
            info = dc.garantir_daemon(discovery=disc, timeout=15.0)
            checa(bool(info.get("ok")), "daemon iniciado para hardening")
            r = dc.executar("tar", {"entradas": [str(f1), str(f2)],
                                    "saida": str(d / "daem.tar.gz"), "formato": "auto"},
                            discovery=disc)
            r2 = dc.executar("untar", {"entrada": str(d / "daem.tar.gz"),
                                       "saida": str(d / "u_daem"), "formato": "auto"},
                             discovery=disc)
            checa(r.get("ok") is True and r.get("formato") == "gzip" and
                  r2.get("ok") is True and r2.get("formato") == "gzip" and
                  (d / "u_daem" / "a.txt").read_bytes() == f1.read_bytes(),
                  "daemon tar/untar gzip roundtrip")
        finally:
            try:
                dc.encerrar_daemon(disc)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.3)

    print("[packaging: wheel/release local se presentes]")
    rel = RAIZ / "dist" / "release" / "v0.2.0"
    if rel.is_dir():
        whls = list(rel.glob("*.whl"))
        checa(len(whls) >= 1 and (rel / "SHA256SUMS.txt").exists(),
              f"release local presente ({len(list(rel.iterdir()))} artefatos)")
    else:
        print("  OK  release local ausente (CI); smoke de packaging pulado")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 0 if falhas == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
