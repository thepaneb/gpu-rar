"""Cliente do daemon local do gpu-rar (JSON-RPC em NDJSON via TCP).

A GUI (e automação) usa estas funções para descobrir/iniciar o daemon e
enviar comandos, recebendo eventos de progresso incrementais.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

__all__ = [
    "DISCOVERY_PADRAO", "ler_descoberta", "ping", "garantir_daemon",
    "executar", "cancelar", "encerrar_daemon",
]

DISCOVERY_PADRAO = Path(tempfile.gettempdir()) / "gpurar-daemon.json"
_id_lock = threading.Lock()
_next_id = [0]


def _novo_id() -> str:
    with _id_lock:
        _next_id[0] += 1
        return f"{os.getpid()}-{_next_id[0]}"


def ler_descoberta(arquivo=None) -> dict | None:
    p = Path(arquivo) if arquivo else DISCOVERY_PADRAO
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _pedir_em(host: str, port: int, req: dict, progresso=None, timeout: float = 5.0,
              sock_timeout: float | None = None) -> dict:
    sock = socket.create_connection((host, int(port)), timeout=timeout)
    try:
        if sock_timeout is not None:
            sock.settimeout(sock_timeout)
        sock.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        rf = sock.makefile("r", encoding="utf-8", newline="\n")
        try:
            for linha in rf:
                linha = linha.strip()
                if not linha:
                    continue
                ev = json.loads(linha)
                if ev.get("evento") == "progresso":
                    if progresso is not None:
                        progresso(ev)
                elif ev.get("evento") == "resultado":
                    return ev
        finally:
            try:
                rf.close()
            except Exception:
                pass
        raise ConnectionError("conexão encerrada sem resultado")
    finally:
        try:
            sock.close()
        except Exception:
            pass


def ping(discovery=None, host: str | None = None, port: int | None = None,
         timeout: float = 0.5) -> dict | None:
    """Verifica se o daemon responde; retorna o resultado do ping ou None."""
    if host is None or port is None:
        info = ler_descoberta(discovery)
        if not info:
            return None
        host, port = info.get("host"), info.get("port")
        if not host or not port:
            return None
    try:
        res = _pedir_em(host, int(port),
                        {"id": _novo_id(), "comando": "ping", "params": {}},
                        timeout=timeout, sock_timeout=timeout)
        return res if res.get("ok") else None
    except Exception:
        return None


def garantir_daemon(discovery=None, timeout: float = 10.0) -> dict:
    """Retorna o ping de um daemon vivo, iniciando um em background se preciso."""
    info = ping(discovery)
    if info is not None:
        return info
    disc = Path(discovery) if discovery else DISCOVERY_PADRAO
    try:
        disc.unlink()
    except OSError:
        pass
    cmd = [sys.executable, "-m", "gpurar", "daemon", "--port", "0",
           "--discovery", str(disc)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=flags)
    except Exception as e:
        raise RuntimeError(f"falha ao iniciar o daemon: {e}") from e
    t0 = time.time()
    while time.time() - t0 < timeout:
        res = ping(discovery=disc, timeout=0.2)
        if res is not None:
            return res
        time.sleep(0.05)
    try:
        proc.terminate()
    except Exception:
        pass
    raise RuntimeError("timeout aguardando o daemon iniciar")


def executar(comando: str, params: dict | None = None, progresso=None,
             discovery=None, host: str | None = None, port: int | None = None,
             id=None, timeout: float = 30.0) -> dict:
    """Envia um comando ao daemon; retorna o objeto de resultado final."""
    if host is None or port is None:
        info = ler_descoberta(discovery)
        if not info:
            raise ConnectionError("daemon não está rodando (arquivo de descoberta ausente)")
        host, port = info.get("host"), info.get("port")
    rid = id if id is not None else _novo_id()
    req = {"id": rid, "comando": comando, "params": params or {},
           "progresso": progresso is not None}
    return _pedir_em(host, int(port), req, progresso=progresso, timeout=timeout,
                     sock_timeout=None)


def cancelar(id, discovery=None, host: str | None = None, port: int | None = None) -> dict:
    """Pede o cancelamento cooperativo da requisição ``id`` em andamento."""
    if host is None or port is None:
        info = ler_descoberta(discovery)
        if not info:
            return {"ok": False, "erro": "daemon não está rodando"}
        host, port = info.get("host"), info.get("port")
    return _pedir_em(host, int(port),
                     {"id": _novo_id(), "comando": "cancelar", "params": {"id": id}},
                     timeout=2.0, sock_timeout=2.0)


def encerrar_daemon(discovery=None) -> dict:
    info = ler_descoberta(discovery)
    if not info:
        return {"ok": False, "erro": "daemon não está rodando"}
    return _pedir_em(info["host"], int(info["port"]),
                     {"id": _novo_id(), "comando": "shutdown", "params": {}},
                     timeout=2.0, sock_timeout=2.0)
