"""Testes da CLI completa: deflate/inflate, zip/unzip, .gpurar compress/decompress e --json."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import cli, data  # noqa: E402


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    def rodar(argv: list[str]) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = cli.main(list(argv))
        return rc, buf.getvalue()

    def rodar_json(argv: list[str]) -> tuple[int, dict]:
        rc, out = rodar(argv + ["--json"])
        try:
            obj = json.loads(out.strip().splitlines()[-1])
        except Exception:
            obj = {"_bruto": out}
        return rc, obj

    def rodar_separado(argv: list[str]) -> tuple[int, str, str]:
        so, se = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            rc = cli.main(list(argv))
        return rc, so.getvalue(), se.getvalue()

    s1 = data.texto(60_000).numpy().tobytes()
    s2 = data.json_records(50_000).numpy().tobytes()
    with tempfile.TemporaryDirectory(prefix="gpurar_cli_") as tmp:
        d = Path(tmp)
        f1, f2 = d / "a.txt", d / "b.json"
        f1.write_bytes(s1)
        f2.write_bytes(s2)

        print("[deflate / inflate]")
        for device in ("cpu",) + (("cuda",) if torch.cuda.is_available() else ()):
            out_def = d / f"a_{device}.deflate"
            out_inf = d / f"a_{device}.out"
            params = ["deflate", str(f1), "-o", str(out_def), "--device", device]
            if device == "cuda":
                params += ["--parsing", "otimo", "--podar", "2", "--iteracoes", "2",
                           "--workers", "2"]
            rc, obj = rodar_json(params)
            checa(rc == 0 and obj.get("ok") is True and out_def.exists()
                  and obj.get("comando") == "deflate"
                  and obj.get("entrada_bytes") == len(s1),
                  f"deflate {device} --json ({len(s1)} -> {out_def.stat().st_size if out_def.exists() else '?'} bytes)")
            rc, obj = rodar_json(["inflate", str(out_def), "-o", str(out_inf)])
            checa(rc == 0 and obj.get("ok") is True and out_inf.read_bytes() == s1,
                  f"inflate {device} roundtrip identico")

        print("[zip / unzip]")
        zpath = d / "arqs.zip"
        rc, obj = rodar_json(["zip", str(f1), str(f2), "-o", str(zpath),
                              "--device", "cpu", "--parsing", "otimo",
                              "--iteracoes", "2", "--workers", "2"])
        checa(rc == 0 and obj.get("ok") is True and obj.get("n_arquivos", obj.get("entradas")) == ["a.txt", "b.json"],
              f"zip --json ({zpath.stat().st_size if zpath.exists() else '?'} bytes)")
        ext = d / "extraido"
        rc, obj = rodar_json(["unzip", str(zpath), "-o", str(ext), "--device", "cpu"])
        checa(rc == 0 and obj.get("ok") is True and obj.get("n_arquivos") == 2
              and (ext / "a.txt").read_bytes() == s1 and (ext / "b.json").read_bytes() == s2,
              "unzip CPU roundtrip identico")
        if torch.cuda.is_available():
            extg = d / "extraido_gpu"
            rc, obj = rodar_json(["unzip", str(zpath), "-o", str(extg), "--device", "cuda"])
            checa(rc == 0 and obj.get("ok") is True and obj.get("device") == "cuda"
                  and (extg / "a.txt").read_bytes() == s1,
                  "unzip CUDA roundtrip identico")
        # ZIP malicioso: caminho com '..' deve ser recusado
        mal = d / "mal.zip"
        with zipfile.ZipFile(mal, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("../escapou.txt", b"x")
        rc, obj = rodar_json(["unzip", str(mal), "-o", str(d / "saida_mal")])
        checa(rc == 1 and obj.get("ok") is False and "inseguro" in obj.get("erro", "")
              and not (d / "escapou.txt").exists(),
              "unzip recusa caminho com '..' (path traversal)")

        print("[compress / decompress .gpurar]")
        gp = d / "a.gpurar"
        rc, obj = rodar_json(["compress", str(f1), "-o", str(gp), "--device", "cpu"])
        checa(rc == 0 and obj.get("ok") is True and gp.exists(),
              "compress .gpurar --json")
        rest = d / "a.restaurado"
        rc, obj = rodar_json(["decompress", str(gp), "-o", str(rest), "--device", "cpu"])
        checa(rc == 0 and obj.get("ok") is True and rest.read_bytes() == s1,
              "decompress .gpurar roundtrip identico")

        print("[progresso incremental]")
        big = d / "grande.txt"
        big.write_bytes((data.texto(300_000).numpy().tobytes()))
        rc, out, err = rodar_separado(
            ["deflate", str(big), "-o", str(d / "grande.deflate"), "--device", "cpu",
             "--chunk-mib", "0.1", "--progresso", "--json"])
        obj = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
        eventos = []
        for linha in err.splitlines():
            if linha.strip():
                try:
                    eventos.append(json.loads(linha))
                except Exception:
                    pass
        checa(rc == 0 and obj.get("ok") is True and len(eventos) >= 4
              and all(e.get("evento") == "progresso" for e in eventos)
              and eventos[0]["pct"] == 0.0 and eventos[-1]["pct"] == 100.0
              and all(eventos[i]["feito"] <= eventos[i + 1]["feito"]
                      for i in range(len(eventos) - 1)),
              f"deflate --progresso: {len(eventos)} eventos JSON no stderr, stdout 1 JSON")
        rc, out, err = rodar_separado(
            ["compress", str(big), "-o", str(d / "grande.gpurar"), "--device", "cpu",
             "--chunk-mib", "0.1", "--progresso"])
        eventos = []
        for linha in err.splitlines():
            if linha.strip():
                try:
                    eventos.append(json.loads(linha))
                except Exception:
                    pass
        checa(rc == 0 and len(eventos) >= 4 and eventos[-1]["pct"] == 100.0,
              f"compress --progresso: {len(eventos)} eventos JSON no stderr")

        print("[erros e utilitarios]")
        rc, obj = rodar_json(["deflate", str(d / "nao_existe.bin")])
        checa(rc == 1 and obj.get("ok") is False and "erro" in obj,
              "erro em JSON (arquivo ausente, exit 1)")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                cli.main(["--version"])
                ver_ok = False
            except SystemExit as e:
                ver_ok = e.code == 0
        checa(ver_ok and "gpurar" in buf.getvalue(), "--version responde")
        if sys.platform != "linux":
            rc, out = rodar(["gui", "--check"])
            checa(rc == 0 and "ok" in out, "gui --check (tkinter disponível)")
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
