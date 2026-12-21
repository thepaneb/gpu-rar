"""Daemon local do gpu-rar (JSON-RPC em NDJSON via TCP ou stdio).

Mantém um processo Python vivo para reutilizar o contexto CUDA/torch e as
bibliotecas nativas entre várias operações (CLI, GUI, automação). Protocolo:
uma requisição JSON por linha e uma ou mais respostas JSON por linha:

  -> {"id": 1, "comando": "deflate", "params": {...}, "progresso": true}
  <- {"id": 1, "evento": "progresso", "comando": "deflate", "feito": ..., "total": ..., "pct": ...}
  <- {"id": 1, "evento": "resultado", "ok": true, ...campos do resultado...}

Comandos: ping/info, codecs, compress, decompress, deflate, inflate, zip, unzip,
tar, untar, codec (payload/frame), container (standalone), cancelar (params.id = id da requisição em andamento) e shutdown.
Por padrão escuta só em 127.0.0.1 (porta livre escolhida pelo SO) e grava um
arquivo de descoberta com host/port/pid.
"""

from __future__ import annotations

import json
import os
import socketserver
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import __version__, ops

DISCOVERY_PADRAO = Path(tempfile.gettempdir()) / "gpurar-daemon.json"

_OP_LOCK = threading.Lock()
_ATIVOS: dict[str, threading.Event] = {}
_ESTADO = {"inicio": time.time(), "cuda": None}


class Interrompido(Exception):
    """Operação cancelada cooperativamente via comando ``cancelar``."""


def _json_linha(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _cuda_atual():
    if "torch" in sys.modules:
        try:
            import torch
            _ESTADO["cuda"] = bool(torch.cuda.is_available())
        except Exception:
            pass
    return _ESTADO["cuda"]


def _processar(req, emitir, encerrar_cb=None) -> bool:
    """Processa uma requisição; retorna True se o servidor deve encerrar."""
    if not isinstance(req, dict):
        emitir({"evento": "resultado", "ok": False, "erro": "requisição deve ser um objeto JSON"})
        return False
    rid = req.get("id")
    cmd = req.get("comando")
    params = req.get("params") or {}
    quer_prog = bool(req.get("progresso", True))
    if not isinstance(cmd, str):
        emitir({"id": rid, "evento": "resultado", "ok": False, "erro": "comando ausente"})
        return False
    if cmd in ("ping", "info"):
        emitir({
            "id": rid, "evento": "resultado", "comando": cmd, "ok": True,
            "versao": __version__, "pid": os.getpid(),
            "uptime_s": round(time.time() - _ESTADO["inicio"], 2),
            "torch_carregado": "torch" in sys.modules, "cuda": _cuda_atual(),
        })
        return False
    if cmd == "cancelar":
        alvo = params.get("id", rid) if isinstance(params, dict) else rid
        ev = _ATIVOS.get(str(alvo))
        if ev is not None:
            ev.set()
        emitir({"id": rid, "evento": "resultado", "comando": "cancelar", "ok": True,
                "cancelado": ev is not None})
        return False
    if cmd == "shutdown":
        emitir({"id": rid, "evento": "resultado", "comando": "shutdown", "ok": True,
                "pid": os.getpid()})
        if encerrar_cb is not None:
            encerrar_cb()
        return True
    if not isinstance(params, dict):
        emitir({"id": rid, "evento": "resultado", "comando": cmd, "ok": False,
                "erro": "params deve ser um objeto JSON"})
        return False

    key = str(rid) if rid is not None else f"anon-{threading.get_ident()}-{time.monotonic_ns()}"
    ev = threading.Event()
    _ATIVOS[key] = ev

    def cb(feito: int, total: int) -> None:
        if ev.is_set():
            raise Interrompido("cancelado")
        if quer_prog:
            pct = 100.0 if total <= 0 else 100.0 * feito / total
            emitir({"id": rid, "evento": "progresso", "comando": cmd,
                    "feito": int(feito), "total": int(total), "pct": round(pct, 1)})

    try:
        with _OP_LOCK:
            if ev.is_set():
                raise Interrompido("cancelado")
            r = ops.executar(cmd, params, progresso=cb)
        res = dict(r)
        res["id"] = rid
        res["evento"] = "resultado"
        emitir(res)
        if "torch" in sys.modules:
            _cuda_atual()
    except Interrompido:
        emitir({"id": rid, "evento": "resultado", "comando": cmd, "ok": False,
                "erro": "cancelado"})
    except Exception as e:
        emitir({"id": rid, "evento": "resultado", "comando": cmd, "ok": False,
                "erro": str(e)})
    finally:
        _ATIVOS.pop(key, None)
    return False


# ---------------------------------------------------------------------------
# TCP
# ---------------------------------------------------------------------------
class _Servidor(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    encerrar_cb = None


class _Handler(socketserver.StreamRequestHandler):
    def _emitir(self, obj: dict) -> None:
        try:
            self.wfile.write((_json_linha(obj) + "\n").encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    def handle(self) -> None:
        while True:
            try:
                linha = self.rfile.readline(1 << 24)
            except (ConnectionError, OSError):
                return
            if not linha:
                return
            try:
                req = json.loads(linha.decode("utf-8"))
            except Exception as e:
                self._emitir({"evento": "resultado", "ok": False,
                              "erro": f"JSON inválido: {e}"})
                continue
            if _processar(req, self._emitir, self.server.encerrar_cb):
                return


# ---------------------------------------------------------------------------
# Descoberta e serviço
# ---------------------------------------------------------------------------
def _escrever_descoberta(path: Path, host: str, port: int) -> None:
    dados = {"host": host, "port": int(port), "pid": os.getpid(),
             "versao": __version__, "criado_em": time.time()}
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(_json_linha(dados), encoding="utf-8")
    os.replace(tmp, path)


def _limpar_descoberta(path: Path) -> None:
    try:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            if d.get("pid") == os.getpid():
                path.unlink()
    except Exception:
        pass


def _emitir_stdout(obj: dict) -> None:
    try:
        sys.stdout.write(_json_linha(obj) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def servir(host: str = "127.0.0.1", port: int = 0, discovery=None,
           stdio: bool = False, precarregar: bool = False) -> int:
    """Inicia o daemon (TCP ou stdio). Bloqueia até shutdown/Ctrl+C."""
    if precarregar:
        try:
            import torch
            _ESTADO["cuda"] = bool(torch.cuda.is_available())
        except Exception:
            pass
    if stdio:
        for linha in sys.stdin:
            if not linha.strip():
                continue
            try:
                req = json.loads(linha)
            except Exception as e:
                _emitir_stdout({"evento": "resultado", "ok": False,
                                "erro": f"JSON inválido: {e}"})
                continue
            if _processar(req, _emitir_stdout, None):
                break
        return 0

    disc = Path(discovery) if discovery else DISCOVERY_PADRAO
    servidor = _Servidor((host, int(port)), _Handler)

    def encerrar():
        threading.Thread(target=servidor.shutdown, daemon=True).start()

    servidor.encerrar_cb = encerrar
    real_host, real_port = servidor.server_address[0], servidor.server_address[1]
    try:
        disc.parent.mkdir(parents=True, exist_ok=True)
        _escrever_descoberta(disc, real_host, real_port)
        _emitir_stdout({"evento": "pronto", "host": real_host, "port": real_port,
                        "pid": os.getpid(), "versao": __version__,
                        "discovery": str(disc)})
        servidor.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            servidor.server_close()
        except Exception:
            pass
        _limpar_descoberta(disc)
    return 0
