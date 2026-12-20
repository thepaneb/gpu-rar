"""Testes do daemon local (JSON-RPC TCP/stdio) e do cliente (progresso, cancelamento)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpurar import daemon_client as dc, data  # noqa: E402


def main() -> int:
    falhas = 0

    def checa(cond: bool, msg: str) -> None:
        nonlocal falhas
        if not cond:
            falhas += 1
        print(f"  {'OK ' if cond else 'FALHOU'} {msg}")

    with tempfile.TemporaryDirectory(prefix="gpurar_daemon_") as tmp:
        d = Path(tmp)
        disc = d / "disc.json"
        f1 = d / "a.txt"
        f2 = d / "b.json"
        f1.write_bytes(data.texto(120_000).numpy().tobytes())
        f2.write_bytes(data.json_records(90_000).numpy().tobytes())

        print("[daemon TCP]")
        info = None
        try:
            info = dc.garantir_daemon(discovery=disc, timeout=15.0)
            checa(bool(info.get("ok")) and info.get("pid") == dc.ping(discovery=disc)["pid"],
                  f"garantir_daemon inicia e reutiliza o processo (pid {info.get('pid')})")
            checa(disc.exists() and dc.ler_descoberta(disc)["pid"] == info["pid"],
                  "arquivo de descoberta escrito com host/port/pid")

            print("[comandos e progresso]")
            evs: list[dict] = []
            r = dc.executar("deflate", {"entrada": str(f1), "saida": str(d / "a.deflate"),
                                        "device": "cpu", "chunk_mib": 0.04},
                            progresso=evs.append, discovery=disc)
            ok = (r.get("ok") is True and zlib.decompress((d / "a.deflate").read_bytes(), -15) == f1.read_bytes()
                  and len(evs) >= 4 and evs[-1]["pct"] == 100.0
                  and all(evs[i]["feito"] <= evs[i + 1]["feito"] for i in range(len(evs) - 1)))
            checa(ok, f"deflate pelo daemon com {len(evs)} eventos de progresso")
            r = dc.executar("inflate", {"entrada": str(d / "a.deflate"), "saida": str(d / "a.out")},
                            discovery=disc)
            checa(r.get("ok") is True and (d / "a.out").read_bytes() == f1.read_bytes(),
                  "inflate pelo daemon roundtrip identico")
            r = dc.executar("zip", {"entradas": [str(f1), str(f2)], "saida": str(d / "arqs.zip"),
                                    "device": "cpu"}, discovery=disc)
            r2 = dc.executar("unzip", {"entrada": str(d / "arqs.zip"), "saida": str(d / "ext"),
                                       "device": "cpu"}, discovery=disc)
            checa(r.get("ok") is True and r2.get("ok") is True and r2.get("n_arquivos") == 2
                  and (d / "ext" / "a.txt").read_bytes() == f1.read_bytes()
                  and (d / "ext" / "b.json").read_bytes() == f2.read_bytes(),
                  "zip/unzip pelo daemon roundtrip identico")

            print("[erros e cancelamento]")
            r = dc.executar("deflate", {"entrada": str(d / "nao_existe")}, discovery=disc)
            checa(r.get("ok") is False and "erro" in r, "erro de arquivo ausente volta ok=false")
            r = dc.executar("comando_inexistente", {}, discovery=disc)
            checa(r.get("ok") is False and "desconhecido" in r.get("erro", ""),
                  "comando desconhecido volta ok=false")
            evs2: list[dict] = []
            res_c: dict = {}

            def rodar_cancelavel():
                res_c["r"] = dc.executar(
                    "deflate", {"entrada": str(f1), "saida": str(d / "c.deflate"),
                                "device": "cpu", "parsing": "otimo", "podar": 0,
                                "iteracoes": 5, "chunk_mib": 0.02},
                    progresso=lambda e: evs2.append(e), discovery=disc, id="cancel-1")

            def cancelar():
                t0 = time.time()
                while not evs2 and time.time() - t0 < 10:
                    time.sleep(0.005)
                dc.cancelar("cancel-1", discovery=disc)

            t1 = threading.Thread(target=rodar_cancelavel)
            t2 = threading.Thread(target=cancelar)
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            rr = res_c.get("r", {})
            checa(rr.get("ok") is False and rr.get("erro") == "cancelado",
                  "comando cancelar interrompe o job em andamento")
            r = dc.executar("ping", {}, discovery=disc)
            checa(r.get("ok") is True, "daemon continua respondendo apos cancelamento")
        finally:
            try:
                dc.encerrar_daemon(disc)
            except Exception:
                pass
            time.sleep(0.4)
        checa(not disc.exists(), "shutdown encerra o daemon e remove a descoberta")

        print("[daemon --stdio]")
        proc = subprocess.Popen([sys.executable, "-m", "gpurar", "daemon", "--stdio"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"id": 1, "comando": "ping", "params": {}}) + "\n")
            proc.stdin.flush()
            linha = proc.stdout.readline()
            obj = json.loads(linha)
            checa(obj.get("ok") is True and obj.get("comando") == "ping", "ping via stdio")
            proc.stdin.write(json.dumps({"id": 2, "comando": "shutdown", "params": {}}) + "\n")
            proc.stdin.flush()
            obj = json.loads(proc.stdout.readline())
            checa(obj.get("comando") == "shutdown" and obj.get("ok") is True, "shutdown via stdio")
            rc = proc.wait(timeout=10)
            checa(rc == 0, "processo --stdio encerra com codigo 0")
        finally:
            if proc.poll() is None:
                proc.kill()
    print("tudo certo" if falhas == 0 else f"{falhas} falha(s)")
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
