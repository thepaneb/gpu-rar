"""Interface gráfica fina (tkinter) que consome o CLI do gpu-rar.

A GUI só usa a biblioteca padrão (tkinter + subprocess): ela não importa
torch nem as bibliotecas nativas no processo da interface. Cada operação é
executada como um subprocesso ``python -m gpurar compress|decompress ...``,
o que mantém a interface leve (~70 ms de import do tkinter) e isolada de
falhas/uso de memória do backend pesado.

Uso: ``python -m gpurar gui`` (ou ``python -m gpurar gui --check``).
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

__all__ = ["App", "main"]


class App:
    """Janela principal: comprimir/descomprimir .gpurar chamando o CLI."""

    def __init__(self, root=None):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox

        self.tk = tk
        self.ttk = ttk
        self.filedialog = filedialog
        self.messagebox = messagebox
        self.root = root if root is not None else tk.Tk()
        self.root.title("gpu-rar")
        self.root.geometry("760x520")
        self.root.minsize(620, 420)

        self.proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._fila: queue.Queue = queue.Queue()

        self.modo = tk.StringVar(value="compress")
        self.entrada = tk.StringVar()
        self.saida = tk.StringVar()
        self.device = tk.StringVar(value="auto")
        self.streams = tk.IntVar(value=1)
        self.chunk = tk.StringVar(value="1.0")
        self.status = tk.StringVar(value="Pronto.")

        self._montar()
        self.entrada.trace_add("write", lambda *_: self._sugerir_saida())
        self.root.after(40, self._bombear)

    # ------------------------------------------------------------------ UI
    def _montar(self) -> None:
        tk, ttk = self.tk, self.ttk
        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(self.root, padding=10)
        frm.pack(fill="both", expand=True)
        frm.columnconfigure(1, weight=1)

        ttk.Label(frm, text="gpu-rar — compressão (.gpurar)",
                  font=("Segoe UI", 13, "bold")).grid(row=0, column=0, columnspan=3,
                                                      sticky="w", pady=(0, 8))
        ops = ttk.Frame(frm)
        ops.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 6))
        ttk.Radiobutton(ops, text="Comprimir para .gpurar", value="compress",
                        variable=self.modo, command=self._sugerir_saida).pack(side="left", padx=(0, 16))
        ttk.Radiobutton(ops, text="Descomprimir .gpurar", value="decompress",
                        variable=self.modo, command=self._sugerir_saida).pack(side="left")

        ttk.Label(frm, text="Entrada:").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.entrada).grid(row=2, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="Escolher…", command=self._escolher_entrada).grid(row=2, column=2, **pad)

        ttk.Label(frm, text="Saída:").grid(row=3, column=0, sticky="w", **pad)
        ttk.Entry(frm, textvariable=self.saida).grid(row=3, column=1, sticky="ew", **pad)
        ttk.Button(frm, text="Escolher…", command=self._escolher_saida).grid(row=3, column=2, **pad)

        opt = ttk.LabelFrame(frm, text="Opções", padding=6)
        opt.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        ttk.Label(opt, text="Dispositivo:").pack(side="left", padx=(0, 4))
        ttk.Combobox(opt, textvariable=self.device, values=("auto", "cpu", "cuda"),
                     width=6, state="readonly").pack(side="left", padx=(0, 16))
        ttk.Label(opt, text="Streams CUDA:").pack(side="left", padx=(0, 4))
        ttk.Spinbox(opt, from_=1, to=8, textvariable=self.streams,
                    width=4).pack(side="left", padx=(0, 16))
        ttk.Label(opt, text="Chunk (MiB):").pack(side="left", padx=(0, 4))
        ttk.Entry(opt, textvariable=self.chunk, width=6).pack(side="left")

        botoes = ttk.Frame(frm)
        botoes.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        self.btn_exec = ttk.Button(botoes, text="Executar", command=self._executar)
        self.btn_exec.pack(side="left")
        self.btn_cancel = ttk.Button(botoes, text="Cancelar", command=self._cancelar,
                                     state="disabled")
        self.btn_cancel.pack(side="left", padx=(8, 0))
        ttk.Button(botoes, text="Limpar log",
                   command=lambda: self._set_log("")).pack(side="left", padx=(8, 0))
        self.pbar = ttk.Progressbar(botoes, mode="indeterminate", length=180)
        self.pbar.pack(side="right")

        ttk.Label(frm, textvariable=self.status).grid(row=6, column=0, columnspan=3,
                                                      sticky="w", pady=(2, 4))
        logfrm = ttk.Frame(frm)
        logfrm.grid(row=7, column=0, columnspan=3, sticky="nsew")
        frm.rowconfigure(7, weight=1)
        self.txt = tk.Text(logfrm, height=12, wrap="word", state="disabled")
        sb = ttk.Scrollbar(logfrm, orient="vertical", command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ------------------------------------------------------------- ações
    def _escolher_entrada(self) -> None:
        if self.modo.get() == "decompress":
            ft = [("gpu-rar", "*.gpurar"), ("Todos", "*.*")]
        else:
            ft = [("Todos", "*.*")]
        caminho = self.filedialog.askopenfilename(title="Arquivo de entrada", filetypes=ft)
        if caminho:
            self.entrada.set(caminho)
            self._sugerir_saida()

    def _escolher_saida(self) -> None:
        if self.modo.get() == "compress":
            caminho = self.filedialog.asksaveasfilename(
                title="Salvar .gpurar", defaultextension=".gpurar",
                filetypes=[("gpu-rar", "*.gpurar"), ("Todos", "*.*")])
        else:
            caminho = self.filedialog.asksaveasfilename(title="Salvar arquivo descomprimido")
        if caminho:
            self.saida.set(caminho)

    def _sugerir_saida(self) -> None:
        ent = self.entrada.get().strip()
        if not ent:
            return
        p = Path(ent)
        if self.modo.get() == "compress":
            self.saida.set(str(p.with_name(p.name + ".gpurar")))
        elif p.suffix == ".gpurar":
            self.saida.set(str(p.with_suffix("")))
        else:
            self.saida.set(str(p.with_name(p.name + ".out")))

    def _set_log(self, texto: str) -> None:
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        if texto:
            self.txt.insert("end", texto)
        self.txt.configure(state="disabled")
        self.txt.see("end")

    def _append_log(self, linha: str) -> None:
        self.txt.configure(state="normal")
        self.txt.insert("end", linha)
        self.txt.see("end")
        self.txt.configure(state="disabled")

    def _comando(self) -> list[str]:
        cmd = [sys.executable, "-m", "gpurar", self.modo.get(), self.entrada.get().strip(),
               "--progresso"]
        if self.saida.get().strip():
            cmd += ["-o", self.saida.get().strip()]
        if self.modo.get() == "compress":
            cmd += ["--device", self.device.get(), "--streams", str(int(self.streams.get())),
                    "--chunk-mib", str(self.chunk.get()).strip() or "1.0"]
        else:
            cmd += ["--device", self.device.get(), "--streams", str(int(self.streams.get()))]
        return cmd

    def _executar(self) -> None:
        ent = self.entrada.get().strip()
        if not ent or not Path(ent).is_file():
            self.messagebox.showwarning("gpu-rar", "Escolha um arquivo de entrada válido.")
            return
        if self.proc is not None:
            return
        cmd = self._comando()
        self._set_log("$ " + " ".join(cmd) + "\n")
        self.status.set("Executando…")
        self.btn_exec.configure(state="disabled")
        self.btn_cancel.configure(state="normal")
        self.pbar.configure(mode="indeterminate")
        self.pbar.start(12)
        self._thread = threading.Thread(target=self._rodar, args=(cmd,), daemon=True)
        self._thread.start()

    def _rodar(self, cmd: list[str]) -> None:
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                encoding="utf-8", errors="replace", bufsize=1, creationflags=flags)
        except Exception as e:  # pragma: no cover - depende do ambiente
            self._fila.put(("fim", -1, f"falha ao iniciar: {e}\n"))
            return
        saida_txt: list[str] = []
        assert self.proc.stdout is not None
        for linha in self.proc.stdout:
            if linha.startswith("{") and '"progresso"' in linha:
                try:
                    ev = json.loads(linha)
                    if ev.get("evento") == "progresso":
                        self._fila.put(("progresso", float(ev.get("pct", 0.0))))
                        continue
                except Exception:
                    pass
            saida_txt.append(linha)
            self._fila.put(("linha", linha))
        rc = self.proc.wait()
        self._fila.put(("fim", rc, "".join(saida_txt)))

    def _bombear(self) -> None:
        """Drena a fila da thread de trabalho na thread principal do Tk."""
        try:
            while True:
                msg = self._fila.get_nowait()
                if msg[0] == "linha":
                    self._append_log(msg[1])
                elif msg[0] == "progresso":
                    pct = max(0.0, min(100.0, float(msg[1])))
                    if str(self.pbar.cget("mode")) != "determinate":
                        self.pbar.stop()
                        self.pbar.configure(mode="determinate", maximum=100)
                    self.pbar["value"] = pct
                else:
                    _, rc, texto = msg
                    self._terminar(rc, texto)
        except queue.Empty:
            pass
        try:
            if self.root.winfo_exists():
                self.root.after(40, self._bombear)
        except Exception:
            pass

    def _terminar(self, rc: int, texto: str) -> None:
        self.pbar.stop()
        self.btn_exec.configure(state="normal")
        self.btn_cancel.configure(state="disabled")
        self.proc = None
        if rc == 0:
            self.status.set("Concluído.")
        else:
            self.status.set(f"Falhou (código {rc}).")
            if texto and texto not in self.txt.get("1.0", "end"):
                self._append_log(texto)

    def _cancelar(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.status.set("Cancelando…")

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
