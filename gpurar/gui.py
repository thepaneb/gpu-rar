"""GUI fina do gpu-rar (tkinter) consumindo o daemon local via JSON-RPC.

A GUI não importa torch nem as bibliotecas nativas: ela garante um daemon
(`gpurar daemon`) em background e envia comandos via `gpurar.daemon_client`,
recebendo eventos de progresso incrementais. Recursos: fila de arquivos,
operações .gpurar/Deflate/ZIP (criar e extrair), opções do encoder
(dispositivo, parsing guloso/ótimo, podar, iterações, workers, chunk,
streams), cancelamento cooperativo e log.

Uso: ``python -m gpurar gui`` (ou ``python -m gpurar gui --check``).
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

__all__ = ["App", "main"]

_OPERACOES = [
    ("compress", "Comprimir (.gpurar)"),
    ("decompress", "Descomprimir (.gpurar)"),
    ("deflate", "Comprimir (Deflate)"),
    ("inflate", "Descomprimir (Deflate)"),
    ("zip", "Criar ZIP"),
    ("unzip", "Extrair ZIP"),
    ("tar", "Criar TAR"),
    ("untar", "Extrair TAR"),
]
_ROTULO = dict(_OPERACOES)


def _saida_sugerida(comando: str, entrada: str) -> str:
    p = Path(entrada)
    if comando == "compress":
        return str(p.with_name(p.name + ".gpurar"))
    if comando == "decompress":
        return str(p.with_suffix("")) if p.suffix == ".gpurar" else str(p.with_name(p.name + ".out"))
    if comando == "deflate":
        return str(p.with_name(p.name + ".deflate"))
    if comando == "inflate":
        return str(p.with_suffix("")) if p.suffix in (".deflate", ".z", ".raw") else str(p.with_name(p.name + ".out"))
    if comando == "zip":
        return str(p.with_name(p.name + ".zip"))
    if comando == "unzip":
        return str(p.with_name(p.stem or (p.name + "_extraido")))
    if comando == "tar":
        return str(p.with_name(p.name + ".tar"))
    if comando == "untar":
        try:
            from .tarmod import pasta_untar_padrao
            return str(p.with_name(str(pasta_untar_padrao(entrada))))
        except Exception:
            return str(p.with_name(p.stem or (p.name + "_extraido")))
    return str(p.with_name(p.name + ".out"))


class App:
    """Janela principal com fila de arquivos ligada ao daemon."""

    def __init__(self, root=None):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox, font

        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.root = root if root is not None else tk.Tk()
        self.root.title("gpu-rar")
        self.root.geometry("920x660")
        self.root.minsize(760, 520)

        self._fila_ui: queue.Queue = queue.Queue()
        self.jobs: list[dict] = []
        self.jobs_por_iid: dict[str, dict] = {}
        self._seq = 0
        self._executando = False
        self._cancelar = threading.Event()
        self._rid_atual: str | None = None
        self._thread: threading.Thread | None = None
        self._fechando = False

        self.op = tk.StringVar(value="Comprimir (.gpurar)")
        self.device = tk.StringVar(value="auto")
        self.perfil = tk.StringVar(value="personalizado")
        self.algoritmo = tk.StringVar(value="2")
        self.nivel = tk.StringVar(value="0")
        self.filtro = tk.StringVar(value="none")
        self.limite = tk.StringVar(value="1024")
        self.streams = tk.IntVar(value=1)
        self.parsing = tk.StringVar(value="guloso")
        self.podar = tk.StringVar(value="3")
        self.iteracoes = tk.StringVar(value="3")
        self.workers = tk.StringVar(value="0")
        self.chunk = tk.StringVar(value="1.0")
        self.status = tk.StringVar(value="Pronto.")
        self.daemon_txt = tk.StringVar(value="Daemon: verificando…")

        self._montar()
        self._verificar_daemon()
        self.root.after(40, self._bombear)
        self.root.protocol("WM_DELETE_WINDOW", self._fechar)

    # ------------------------------------------------------------------ UI
    def _montar(self) -> None:
        tk, ttk = self.tk, self.ttk
        frm = ttk.Frame(self.root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(4, weight=1)

        topo = ttk.Frame(frm)
        topo.grid(row=0, column=0, sticky="ew")
        ttk.Label(topo, text="gpu-rar — compressão acelerada", font=("Segoe UI", 13, "bold")).pack(side="left")
        ttk.Label(topo, textvariable=self.daemon_txt).pack(side="right")

        barra = ttk.Frame(frm)
        barra.grid(row=1, column=0, sticky="ew", pady=(8, 4))
        ttk.Label(barra, text="Operação:").pack(side="left")
        cb_op = ttk.Combobox(barra, textvariable=self.op, state="readonly", width=24,
                             values=[r for _c, r in _OPERACOES])
        cb_op.pack(side="left", padx=(4, 10))
        self.btn_add = ttk.Button(barra, text="Adicionar arquivos…", command=self._adicionar)
        self.btn_add.pack(side="left")
        self.btn_remover = ttk.Button(barra, text="Remover selecionado", command=self._remover)
        self.btn_remover.pack(side="left", padx=(6, 0))
        self.btn_limpar = ttk.Button(barra, text="Limpar concluídos", command=self._limpar)
        self.btn_limpar.pack(side="left", padx=(6, 0))
        self.btn_exec = ttk.Button(barra, text="Executar fila", command=self._executar)
        self.btn_exec.pack(side="right")
        self.btn_cancel = ttk.Button(barra, text="Cancelar", command=self._cancelar_fila, state="disabled")
        self.btn_cancel.pack(side="right", padx=(0, 6))

        opt = ttk.LabelFrame(frm, text="Opções do encoder / decoder", padding=6)
        opt.grid(row=2, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(opt, text="Dispositivo:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(opt, textvariable=self.device, values=("auto", "cpu", "cuda"),
                     width=6, state="readonly").grid(row=0, column=1, padx=(4, 12))
        ttk.Label(opt, text="Parsing:").grid(row=0, column=2, sticky="w")
        ttk.Combobox(opt, textvariable=self.parsing, values=("guloso", "otimo"),
                     width=8, state="readonly").grid(row=0, column=3, padx=(4, 12))
        ttk.Label(opt, text="Podar:").grid(row=0, column=4, sticky="w")
        ttk.Entry(opt, textvariable=self.podar, width=5).grid(row=0, column=5, padx=(4, 12))
        ttk.Label(opt, text="Iterações:").grid(row=0, column=6, sticky="w")
        ttk.Entry(opt, textvariable=self.iteracoes, width=5).grid(row=0, column=7, padx=(4, 12))
        ttk.Label(opt, text="Workers:").grid(row=0, column=8, sticky="w")
        ttk.Entry(opt, textvariable=self.workers, width=5).grid(row=0, column=9, padx=(4, 12))
        ttk.Label(opt, text="Chunk MiB:").grid(row=0, column=10, sticky="w")
        ttk.Entry(opt, textvariable=self.chunk, width=6).grid(row=0, column=11, padx=(4, 12))
        ttk.Label(opt, text="Streams:").grid(row=0, column=12, sticky="w")
        ttk.Spinbox(opt, from_=1, to=8, textvariable=self.streams, width=4).grid(row=0, column=13, padx=(4, 0))

        opt2 = ttk.LabelFrame(frm, text="Codec / perfil (.gpurar) e limites", padding=6)
        opt2.grid(row=3, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(opt2, text="Perfil:").grid(row=0, column=0, sticky="w")
        cb_perfil = ttk.Combobox(opt2, textvariable=self.perfil, state="readonly", width=12,
                                 values=("personalizado", "rapido", "equilibrado", "maximo"))
        cb_perfil.grid(row=0, column=1, padx=(4, 10))
        cb_perfil.bind("<<ComboboxSelected>>", lambda _e: self._aplicar_perfil())
        ttk.Label(opt2, text="Algoritmo:").grid(row=0, column=2, sticky="w")
        ttk.Combobox(opt2, textvariable=self.algoritmo, width=10,
                     values=("2", "1", "rle", "lzss", "lzw", "lzrw", "lzp", "huffman",
                             "deflate", "lz4", "snappy", "lzf", "fastlz", "lzav", "lzjb",
                             "lzfx", "lizard", "zstd", "lzfse", "lzvn", "lzham", "density",
                             "brotli", "lzma", "lzma2", "bzip2", "ppmd", "zpaq", "lzh")
                     ).grid(row=0, column=3, padx=(4, 10))
        ttk.Label(opt2, text="Nível:").grid(row=0, column=4, sticky="w")
        ttk.Entry(opt2, textvariable=self.nivel, width=4).grid(row=0, column=5, padx=(4, 10))
        ttk.Label(opt2, text="Filtro:").grid(row=0, column=6, sticky="w")
        ttk.Combobox(opt2, textvariable=self.filtro, state="readonly", width=8,
                     values=("none", "delta", "bcj", "shuffle")).grid(row=0, column=7, padx=(4, 10))
        ttk.Label(opt2, text="Limite MiB:").grid(row=0, column=8, sticky="w")
        ttk.Entry(opt2, textvariable=self.limite, width=6).grid(row=0, column=9, padx=(4, 0))

        colunas = ("op", "entrada", "saida", "status", "razao", "tempo")
        qf = ttk.Frame(frm)
        qf.grid(row=4, column=0, sticky="nsew", pady=(0, 6))
        self.tree = ttk.Treeview(qf, columns=colunas, show="headings", selectmode="extended")
        for c, txt, w, anc in (
            ("op", "Operação", 135, "w"),
            ("entrada", "Entrada", 250, "w"),
            ("saida", "Saída", 250, "w"),
            ("status", "Status", 95, "center"),
            ("razao", "Razão", 70, "center"),
            ("tempo", "Tempo", 80, "center"),
        ):
            self.tree.heading(c, text=txt)
            self.tree.column(c, width=w, anchor=anc, stretch=(c in ("entrada", "saida")))
        sb = ttk.Scrollbar(qf, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", self._editar_saida)

        baixo = ttk.Frame(frm)
        baixo.grid(row=5, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(baixo, textvariable=self.status).pack(side="left")
        self.pbar = ttk.Progressbar(baixo, mode="determinate", maximum=100, length=220)
        self.pbar.pack(side="right")

        logfrm = ttk.Frame(frm)
        logfrm.grid(row=6, column=0, sticky="nsew")
        frm.rowconfigure(6, weight=1)
        self.txt = tk.Text(logfrm, height=9, wrap="word", state="disabled")
        sb2 = ttk.Scrollbar(logfrm, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb2.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb2.pack(side="right", fill="y")

    # -------------------------------------------------------- daemon status
    def _verificar_daemon(self) -> None:
        try:
            from . import daemon_client
            info = daemon_client.ping()
            if info is not None:
                self.daemon_txt.set(f"Daemon: ativo (porta {self._porta_de(info)})")
                return
        except Exception:
            pass
        self.daemon_txt.set("Daemon: será iniciado ao executar (automático)")

    @staticmethod
    def _porta_de(ping_info: dict | None) -> str:
        if ping_info and ping_info.get("port"):
            return str(ping_info["port"])
        try:
            from . import daemon_client
            d = daemon_client.ler_descoberta()
            return str(d.get("port", "?")) if d else "?"
        except Exception:
            return "?"

    # ------------------------------------------------------------- fila
    def _comando_atual(self) -> str:
        rot = self.op.get()
        for c, r in _OPERACOES:
            if r == rot:
                return c
        return "compress"

    def _adicionar(self) -> None:
        if self._executando:
            return
        comando = self._comando_atual()
        if comando == "unzip":
            ft = [("ZIP", "*.zip"), ("Todos", "*.*")]
        elif comando == "untar":
            ft = [("TAR", "*.tar *.tar.gz *.tgz *.tar.bz2 *.tar.xz *.tar.zst *.tar.br *.tar.lz4 *.tar.lzfse *.tar.lzma"),
                  ("Todos", "*.*")]
        elif comando == "inflate":
            ft = [("Deflate", "*.deflate *.z *.raw"), ("Todos", "*.*")]
        elif comando == "decompress":
            ft = [("gpu-rar", "*.gpurar"), ("Todos", "*.*")]
        else:
            ft = [("Todos", "*.*")]
        caminhos = self.filedialog.askopenfilenames(title="Escolher arquivo(s)", filetypes=ft)
        if not caminhos:
            return
        if comando in ("zip", "tar"):
            ext = ".zip" if comando == "zip" else ".tar"
            rotulo = "ZIP" if comando == "zip" else "TAR"
            saida = self.filedialog.asksaveasfilename(
                title=f"Salvar {rotulo}", defaultextension=ext,
                initialfile=Path(caminhos[0]).name + ext,
                filetypes=[(rotulo, "*" + ext), ("Todos", "*.*")])
            if not saida:
                return
            self._add_job(comando, entrada=list(caminhos), saida=saida)
            return
        for c in caminhos:
            self._add_job(comando, entrada=c, saida=_saida_sugerida(comando, c))

    def _add_job(self, comando: str, entrada, saida: str) -> None:
        self._seq += 1
        iid = f"j{self._seq}"
        if isinstance(entrada, (list, tuple)):
            nomes = [Path(p).name for p in entrada]
            desc = nomes[0] if len(nomes) == 1 else f"{len(nomes)} arquivos: " + ", ".join(nomes[:3]) + ("…" if len(nomes) > 3 else "")
            params = {"entradas": [str(p) for p in entrada], "saida": str(saida)}
        else:
            desc = str(entrada)
            params = {"entrada": str(entrada), "saida": str(saida)}
        job = {"iid": iid, "comando": comando, "entrada": entrada, "saida": str(saida),
               "descricao": desc, "params": params, "status": "Na fila",
               "razao": "—", "tempo": "—", "resultado": None}
        self.jobs.append(job)
        self.jobs_por_iid[iid] = job
        self.tree.insert("", "end", iid=iid, values=self._valores(job))

    def _valores(self, job: dict) -> tuple:
        return (_ROTULO.get(job["comando"], job["comando"]), job["descricao"],
                job["saida"], job["status"], job["razao"], job["tempo"])

    def _atualizar(self, job: dict) -> None:
        if job["iid"] in self.jobs_por_iid:
            self.tree.item(job["iid"], values=self._valores(job))

    def _remover(self) -> None:
        if self._executando:
            return
        for iid in self.tree.selection():
            job = self.jobs_por_iid.pop(iid, None)
            if job is not None and job in self.jobs:
                self.jobs.remove(job)
                self.tree.delete(iid)

    def _limpar(self) -> None:
        if self._executando:
            return
        for job in list(self.jobs):
            if job["status"] in ("Concluído", "Falhou", "Cancelado"):
                self.jobs.remove(job)
                self.jobs_por_iid.pop(job["iid"], None)
                self.tree.delete(job["iid"])

    def _editar_saida(self, _event=None) -> None:
        if self._executando:
            return
        sel = self.tree.selection()
        if not sel:
            return
        job = self.jobs_por_iid.get(sel[0])
        if job is None:
            return
        atual = Path(job["saida"])
        if job["comando"] in ("unzip", "untar"):
            nova = self.filedialog.askdirectory(title="Pasta de saída",
                                                initialdir=str(atual.parent) if atual.parent.exists() else None)
        else:
            extensao = atual.suffix or (".gpurar" if job["comando"] == "compress" else "")
            nova = self.filedialog.asksaveasfilename(
                title="Salvar como", initialdir=str(atual.parent) if atual.parent.exists() else None,
                initialfile=atual.name, defaultextension=extensao)
        if nova:
            job["saida"] = str(nova)
            job["params"]["saida"] = str(nova)
            self._atualizar(job)

    def _aplicar_perfil(self) -> None:
        nome = self.perfil.get()
        if nome == "personalizado":
            return
        try:
            from . import codecs
            p = codecs.resolver_perfil(nome)
        except Exception:
            return
        self.algoritmo.set(str(p["algoritmo"]))
        self.nivel.set(str(p["nivel"]))
        self.filtro.set(codecs.nome_filtro(p["filtro"]))

    def _coletar_opcoes(self) -> dict:
        try:
            opcoes = {
                "device": self.device.get(),
                "streams": int(self.streams.get()),
                "parsing": self.parsing.get(),
                "podar": int(self.podar.get()),
                "iteracoes": int(self.iteracoes.get()),
                "workers": int(self.workers.get()),
                "chunk_mib": float(str(self.chunk.get()).strip() or "1.0"),
                "perfil": self.perfil.get(),
                "algoritmo": self.algoritmo.get().strip() or "2",
                "nivel": int(str(self.nivel.get()).strip() or "0"),
                "filtro": self.filtro.get() or "none",
                "limite_mib": float(str(self.limite.get()).strip() or "1024"),
            }
        except ValueError as e:
            raise ValueError(f"opção numérica inválida: {e}") from e
        if opcoes["podar"] < 0 or opcoes["iteracoes"] < 1 or opcoes["workers"] < 0:
            raise ValueError("podar/iteracoes/workers inválidos")
        if opcoes["nivel"] < 0 or opcoes["limite_mib"] < 1:
            raise ValueError("nivel/limite_mib inválidos")
        return opcoes

    @staticmethod
    def _params_job(job: dict, opcoes: dict) -> dict:
        p = dict(job["params"])
        c = job["comando"]
        if c in ("compress", "decompress"):
            p["device"] = opcoes["device"]
            p["streams"] = opcoes["streams"]
        if c == "compress":
            p["algoritmo"] = opcoes["algoritmo"]
            p["nivel"] = opcoes["nivel"]
            p["filtro"] = opcoes["filtro"]
            if opcoes.get("perfil") and opcoes["perfil"] != "personalizado":
                p["perfil"] = opcoes["perfil"]
        if c in ("decompress", "unzip", "untar", "inflate"):
            p["limite_mib"] = opcoes["limite_mib"]
        if c == "tar":
            p["nivel"] = opcoes["nivel"]
        if c in ("compress", "deflate", "zip"):
            p["chunk_mib"] = opcoes["chunk_mib"]
        if c in ("deflate", "zip"):
            p["parsing"] = opcoes["parsing"]
            p["podar"] = opcoes["podar"]
            p["iteracoes"] = opcoes["iteracoes"]
            p["workers"] = opcoes["workers"]
        if c in ("deflate", "zip", "compress", "unzip"):
            p["device"] = opcoes["device"]
        return p

    # ------------------------------------------------------------- execução
    def _executar(self) -> None:
        if self._executando:
            return
        pendentes = [j for j in self.jobs if j["status"] in ("Na fila", "Falhou", "Cancelado")]
        if not pendentes:
            self.messagebox.showinfo("gpu-rar", "Adicione arquivos à fila primeiro.")
            return
        try:
            opcoes = self._coletar_opcoes()
        except ValueError as e:
            self.messagebox.showwarning("gpu-rar", str(e))
            return
        for j in pendentes:
            j["status"] = "Na fila"
            j["razao"] = "—"
            j["tempo"] = "—"
            j["resultado"] = None
            self._atualizar(j)
        self._executando = True
        self._cancelar.clear()
        self._rid_atual = None
        self.btn_exec.configure(state="disabled")
        self.btn_add.configure(state="disabled")
        self.btn_remover.configure(state="disabled")
        self.btn_limpar.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.pbar["value"] = 0
        self.status.set(f"Executando {len(pendentes)} job(s)…")
        self._thread = threading.Thread(target=self._rodar_fila, args=(pendentes, opcoes), daemon=True)
        self._thread.start()

    def _rodar_fila(self, pendentes: list[dict], opcoes: dict) -> None:
        from . import daemon_client
        q = self._fila_ui
        try:
            info = daemon_client.garantir_daemon()
            q.put(("daemon", info))
        except Exception as e:
            q.put(("log", f"erro ao iniciar daemon: {e}\n"))
            for j in pendentes:
                q.put(("job_status", j["iid"], "Falhou"))
            q.put(("fim_fila",))
            return
        for idx, job in enumerate(pendentes):
            if self._cancelar.is_set():
                q.put(("job_status", job["iid"], "Cancelado"))
                continue
            rid = f"gui-{os.getpid()}-{int(time.time() * 1000)}-{idx}"
            self._rid_atual = rid
            q.put(("job_status", job["iid"], "Executando…"))
            q.put(("progresso", job["iid"], 0.0))

            def cb(ev, iid=job["iid"]):
                q.put(("progresso", iid, float(ev.get("pct", 0.0))))

            params = self._params_job(job, opcoes)
            try:
                res = daemon_client.executar(job["comando"], params, progresso=cb, id=rid)
            except ConnectionError as e:
                # daemon pode ter sido encerrado entre jobs: reinicia uma vez
                try:
                    daemon_client.garantir_daemon()
                    res = daemon_client.executar(job["comando"], params, progresso=cb, id=rid)
                except Exception as e2:
                    res = {"ok": False, "erro": str(e2)}
            except Exception as e:
                res = {"ok": False, "erro": str(e)}
            self._rid_atual = None
            if res.get("ok"):
                razao = res.get("razao")
                raz_s = f"{razao:.2f}x" if isinstance(razao, (int, float)) else "—"
                t = res.get("tempo_ms")
                t_s = f"{t:.0f} ms" if isinstance(t, (int, float)) else "—"
                q.put(("job_done", job["iid"], "Concluído", raz_s, t_s, res))
                q.put(("log", self._linha_log(job, res) + "\n"))
            else:
                erro = res.get("erro", "erro desconhecido")
                if erro == "cancelado":
                    q.put(("job_done", job["iid"], "Cancelado", "—", "—", res))
                    q.put(("log", f"{job['descricao']}: cancelado\n"))
                    self._cancelar.set()
                else:
                    q.put(("job_done", job["iid"], "Falhou", "—", "—", res))
                    q.put(("log", f"{job['descricao']}: FALHOU — {erro}\n"))
        q.put(("fim_fila",))

    @staticmethod
    def _linha_log(job: dict, res: dict) -> str:
        comando = res.get("comando", job["comando"])
        if comando == "unzip":
            return (f"{res.get('entrada')} -> {res.get('saida')}/: {res.get('n_arquivos')} arquivo(s), "
                    f"{res.get('entrada_bytes')} -> {res.get('saida_bytes')} bytes "
                    f"({res.get('tempo_ms', 0):.0f} ms, {res.get('device')})")
        if comando in ("tar", "untar"):
            return (f"{comando} ({res.get('formato')}): {res.get('n_arquivos')} arquivo(s), "
                    f"{res.get('entrada_bytes')} -> {res.get('saida_bytes')} bytes "
                    f"({res.get('tempo_ms', 0):.0f} ms)")
        return (f"{res.get('entrada')} -> {res.get('saida')}: "
                f"{res.get('entrada_bytes')} -> {res.get('saida_bytes')} bytes "
                f"(razão {res.get('razao', 0):.2f}x, {res.get('mib_s', 0):.1f} MiB/s, "
                f"{res.get('tempo_ms', 0):.0f} ms, inflate zlib)"
                if not res.get("device") else
                f"{res.get('entrada')} -> {res.get('saida')}: "
                f"{res.get('entrada_bytes')} -> {res.get('saida_bytes')} bytes "
                f"(razão {res.get('razao', 0):.2f}x, {res.get('mib_s', 0):.1f} MiB/s, "
                f"{res.get('tempo_ms', 0):.0f} ms, device {res.get('device')}"
                + (f", codec {res.get('codec')} nível {res.get('nivel', 0)} "
                   f"filtro {res.get('filtro', 'none')}" if res.get("codec") else ""))

    def _cancelar_fila(self) -> None:
        if not self._executando:
            return
        self._cancelar.set()
        self.status.set("Cancelando…")
        rid = self._rid_atual
        if rid:
            def pedir():
                try:
                    from . import daemon_client
                    daemon_client.cancelar(rid)
                except Exception:
                    pass
            threading.Thread(target=pedir, daemon=True).start()

    # ------------------------------------------------------------- bombear
    def _append_log(self, texto: str) -> None:
        if not texto:
            return
        self.txt.configure(state="normal")
        self.txt.insert("end", texto)
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def _bombear(self) -> None:
        try:
            while True:
                msg = self._fila_ui.get_nowait()
                tipo = msg[0]
                if tipo == "log":
                    self._append_log(msg[1])
                elif tipo == "daemon":
                    info = msg[1] or {}
                    self.daemon_txt.set(f"Daemon: ativo (pid {info.get('pid', '?')})")
                elif tipo == "job_status":
                    job = self.jobs_por_iid.get(msg[1])
                    if job is not None:
                        job["status"] = msg[2]
                        self._atualizar(job)
                elif tipo == "progresso":
                    self.pbar["value"] = max(0.0, min(100.0, msg[2]))
                elif tipo == "job_done":
                    _, iid, status, raz, tempo, res = msg
                    job = self.jobs_por_iid.get(iid)
                    if job is not None:
                        job["status"] = status
                        job["razao"] = raz
                        job["tempo"] = tempo
                        job["resultado"] = res
                        self._atualizar(job)
                    self.pbar["value"] = 100.0 if status == "Concluído" else self.pbar["value"]
                elif tipo == "fim_fila":
                    self._executando = False
                    self.btn_exec.configure(state="normal")
                    self.btn_add.configure(state="normal")
                    self.btn_remover.configure(state="normal")
                    self.btn_limpar.configure(state="normal")
                    self.btn_cancel.configure(state="disabled")
                    if self._cancelar.is_set():
                        self.status.set("Fila cancelada.")
                    else:
                        self.status.set("Fila concluída.")
        except queue.Empty:
            pass
        try:
            if not self._fechando and self.root.winfo_exists():
                self.root.after(40, self._bombear)
        except Exception:
            pass

    def _fechar(self) -> None:
        self._fechando = True
        self._cancelar.set()
        try:
            self.root.destroy()
        except Exception:
            pass

    def mainloop(self) -> None:
        self.root.mainloop()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        import tkinter as tk
    except Exception as e:  # pragma: no cover
        print(f"tkinter indisponível: {e}", file=sys.stderr)
        return 1
    if "--check" in argv:
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()
        root.destroy()
        print("tkinter ok")
        return 0
    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
