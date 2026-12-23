/* gpu-rar desktop — frontend HTML/CSS/JS (sem bundler) sobre Tauri v2. */
(() => {
  "use strict";

  const T = window.__TAURI__ || {};
  const invoke = T.core && T.core.invoke ? T.core.invoke.bind(T.core) : null;
  const listen = T.event && T.event.listen ? T.event.listen.bind(T.event) : null;

  const LS_CFG = "gpurar.desktop.config.v1";
  const LS_HIST = "gpurar.desktop.history.v1";
  const LS_TEMA = "gpurar.desktop.tema";

  const OPS = {
    gpurar_compress: "Comprimir .gpurar",
    gpurar_decompress: "Descomprimir .gpurar",
    deflate_compress: "Comprimir Deflate",
    deflate_decompress: "Descomprimir Deflate",
    zip: "Criar ZIP",
    unzip: "Extrair ZIP",
    tar: "Criar TAR",
    untar: "Extrair TAR",
    uncab: "Extrair CAB",
    un7z: "Extrair 7z",
    neural_compress: "Comprimir (neural, exp.)",
    neural_decompress: "Descomprimir (neural)",
    codec_compress: "Comprimir codec",
    codec_decompress: "Descomprimir codec",
    container_compress: "Comprimir contêiner",
    container_decompress: "Descomprimir contêiner",
  };
  const OPS_CURTO = {
    gpurar_compress: ".gpurar ↓",
    gpurar_decompress: ".gpurar ↑",
    deflate_compress: "Deflate ↓",
    deflate_decompress: "Deflate ↑",
    zip: "ZIP ↓",
    unzip: "ZIP ↑",
    tar: "TAR ↓",
    untar: "TAR ↑",
    uncab: "CAB ↑",
    codec_compress: "codec ↓",
    codec_decompress: "codec ↑",
    container_compress: "contêiner ↓",
    container_decompress: "contêiner ↑",
  };
  const EXT_CONTAINER = {
    gzip: "gz", gz: "gz", bzip2: "bz2", bz2: "bz2", xz: "xz", lzma: "lzma",
    zstd: "zst", zst: "zst", brotli: "br", br: "br", lz4: "lz4",
    lzfse: "lzfse", z: "Z", zpaq: "zpaq", lzh: "lzh", lha: "lzh", tar: "tar",
  };
  const FORMATOS = ["auto", "tar", "gzip", "bzip2", "xz", "lzma", "zstd",
    "brotli", "lz4", "lzfse", "z", "zpaq", "lzh"];
  const EXT_CONT = new Set(Object.values(EXT_CONTAINER)
    .filter((e) => e !== "tar").map((e) => e.toLowerCase()));

  const PERFIS = {
    rapido: { motor: "auto", algoritmo: 3, nivel: 0, filtro: "none", parsing: "guloso", podar: 3, iteracoes: 1, workers: 0, chunk: 1, limite: 1024, metodo: "auto", formato: "auto", frame: false },
    equilibrado: { motor: "auto", algoritmo: 17, nivel: 3, filtro: "none", parsing: "guloso", podar: 3, iteracoes: 3, workers: 0, chunk: 1, limite: 1024, metodo: "auto", formato: "auto", frame: false },
    maximo: { motor: "auto", algoritmo: 20, nivel: 9, filtro: "none", parsing: "guloso", podar: 3, iteracoes: 3, workers: 0, chunk: 1, limite: 1024, metodo: "deflate", formato: "auto", frame: false },
    zip: { motor: "auto", algoritmo: 2, nivel: 0, filtro: "none", parsing: "guloso", podar: 3, iteracoes: 1, workers: 0, chunk: 1, limite: 1024, metodo: "auto", formato: "auto", frame: false },
  };

  const estado = {
    fila: [],
    executando: false,
    cancelando: false,
    atualId: null,
    cfg: { perfil: "equilibrado", ...PERFIS.equilibrado },
    historico: [],
    info: null,
    seq: 1,
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    status: $("status-cli"), banner: $("banner-erro"), btnTema: $("btn-tema"),
    modo: $("modo-adicao"), btnAdicionar: $("btn-adicionar"), btnLimpar: $("btn-limpar"),
    fila: $("fila"), filaVazia: $("fila-vazia"), resumo: $("barra-resumo"),
    resumoTexto: $("resumo-texto"), resumoAtual: $("resumo-atual"), resumoBarra: $("resumo-barra"),
    btnIniciar: $("btn-iniciar"), btnCancelar: $("btn-cancelar"), dica: $("dica-fila"),
    log: $("log"), btnLimparLog: $("btn-limpar-log"),
    historico: $("historico"), histVazio: $("historico-vazio"), btnLimparHist: $("btn-limpar-historico"),
    overlay: $("drag-overlay"), toast: $("toast"),
    perfil: $("cfg-perfil"), motor: $("cfg-motor"), algoritmo: $("cfg-algoritmo"),
    nivel: $("cfg-nivel"), filtro: $("cfg-filtro"),
    parsing: $("cfg-parsing"), podar: $("cfg-podar"), iteracoes: $("cfg-iteracoes"),
    workers: $("cfg-workers"), chunk: $("cfg-chunk"), limite: $("cfg-limite"), metodo: $("cfg-metodo"),
    formato: $("cfg-formato"), frame: $("cfg-frame"), variante: $("cfg-variante"),
  };

  // ------------------------------------------------------------------ utils
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmtBytes = (n) => {
    n = Number(n || 0);
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
    if (n < 1024 ** 3) return `${(n / 1024 / 1024).toFixed(2)} MiB`;
    return `${(n / 1024 ** 3).toFixed(2)} GiB`;
  };
  const fmtMs = (v) => (v == null ? "—" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Number(v).toFixed(0)} ms`);
  const baseNome = (p) => {
    const i = Math.max(p.lastIndexOf("\\"), p.lastIndexOf("/"));
    return i >= 0 ? p.slice(i + 1) : p;
  };
  const dirBase = (p) => {
    const i = Math.max(p.lastIndexOf("\\"), p.lastIndexOf("/"));
    return i >= 0 ? [p.slice(0, i), p.slice(i + 1)] : ["", p];
  };
  const sepDe = (p) => (p.includes("\\") ? "\\" : "/");
  const juntar = (dir, nome) => (dir ? dir.replace(/[\\/]+$/, "") + sepDe(dir) + nome : nome);
  const extDe = (nome) => {
    const i = nome.lastIndexOf(".");
    return i >= 0 ? nome.slice(i).toLowerCase() : "";
  };
  const semExt = (nome) => {
    const i = nome.lastIndexOf(".");
    return i > 0 ? nome.slice(0, i) : nome;
  };
  const extContainer = (fmt) => {
    let f = String(fmt || "auto").toLowerCase();
    if (f === "auto" || !f) f = "zstd";
    return EXT_CONTAINER[f] || "bin";
  };
  const TAR_SUFIXOS = [".tar.lzfse", ".tar.lzma", ".tar.bz2", ".tar.gz", ".tar.xz",
    ".tar.zst", ".tar.lz4", ".tar.br", ".tbz2", ".tgz", ".tbz", ".txz", ".tzst", ".tar"];
  const semSufixoTar = (base) => {
    const low = base.toLowerCase();
    for (const s of TAR_SUFIXOS) {
      if (low.endsWith(s)) return base.slice(0, -s.length) || base;
    }
    return semExt(base) || `${base}_extraido`;
  };
  const saidaPadrao = (op, entradas, cfg = estado.cfg) => {
    const arq = entradas[0] || "";
    const [dir, base] = dirBase(arq);
    const fmt = (cfg && cfg.formato) || "auto";
    switch (op) {
      case "gpurar_compress": return `${arq}.gpurar`;
      case "gpurar_decompress": return extDe(base) === ".gpurar" ? juntar(dir, semExt(base)) : `${arq}.out`;
      case "deflate_compress": return `${arq}.deflate`;
      case "deflate_decompress": return [".deflate", ".z", ".raw"].includes(extDe(base)) ? juntar(dir, semExt(base)) : `${arq}.out`;
      case "zip": return juntar(dir, `${semExt(base)}.zip`);
      case "unzip": return juntar(dir, semExt(base));
      case "tar": {
        const f = String(fmt).toLowerCase();
        return f === "auto" || f === "" || f === "tar" ? `${arq}.tar` : `${arq}.tar.${extContainer(f)}`;
      }
      case "untar": return juntar(dir, semSufixoTar(base));
      case "uncab": return juntar(dir, semExt(base));
      case "un7z": return juntar(dir, semExt(base));
      case "neural_compress": return `${arq}.neur1`;
      case "neural_decompress": return lower.endsWith(".neur1") ? juntar(dir, semExt(base)) : `${arq}.out`;
      case "codec_compress": return `${arq}${cfg && cfg.frame ? ".frame" : ".codec"}`;
      case "codec_decompress": {
        const e = extDe(base);
        return (e === ".frame" || e === ".codec") ? juntar(dir, semExt(base)) : `${arq}.out`;
      }
      case "container_compress": return `${arq}.${extContainer(fmt)}`;
      case "container_decompress": {
        const e = extDe(base);
        return (e && EXT_CONT.has(e.slice(1))) ? juntar(dir, semExt(base)) : `${arq}.out`;
      }
      default: return `${arq}.out`;
    }
  };
  const opAutomatica = (caminho) => {
    const base = baseNome(caminho);
    const lower = base.toLowerCase();
    if (lower === ".gpurar" || lower.endsWith(".gpurar")) return "gpurar_decompress";
    if (lower.endsWith(".cab")) return "uncab";
    if (lower.endsWith(".7z")) return "un7z";
    if (lower.endsWith(".neur1")) return "neural_decompress";
    if (TAR_SUFIXOS.slice(0, -1).some((s) => lower.endsWith(s)) || lower.endsWith(".tar")) return "untar";
    if (base.endsWith(".Z")) return "container_decompress";
    const e = extDe(base);
    if (e === ".deflate" || e === ".z" || e === ".raw") return "deflate_decompress";
    if (e === ".zip") return "unzip";
    if (e === ".frame" || e === ".codec") return "codec_decompress";
    if (EXT_CONT.has(e.slice(1))) return "container_decompress";
    return "gpurar_compress";
  };
  const agoraHora = () => new Date().toLocaleTimeString("pt-BR", { hour12: false });
  let toastTimer = null;
  function toast(msg, tipo = "") {
    el.toast.textContent = msg;
    el.toast.className = `toast visivel ${tipo}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.className = "toast"; }, 3600);
  }
  function log(msg, cls = "") {
    const linha = `[${agoraHora()}] ${msg}`;
    el.log.textContent += (el.log.textContent ? "\n" : "") + linha;
    el.log.scrollTop = el.log.scrollHeight;
  }
  function salvarCfg() { try { localStorage.setItem(LS_CFG, JSON.stringify(estado.cfg)); } catch (_) {} }
  function salvarHist() { try { localStorage.setItem(LS_HIST, JSON.stringify(estado.historico.slice(0, 40))); } catch (_) {} }

  function carregarCfg() {
    try {
      const raw = localStorage.getItem(LS_CFG);
      if (raw) {
        const c = JSON.parse(raw);
        if (c && typeof c === "object") {
          estado.cfg = { ...estado.cfg, ...c };
          if (!estado.cfg.perfil) estado.cfg.perfil = "personalizado";
        }
      }
    } catch (_) {}
    try {
      const h = JSON.parse(localStorage.getItem(LS_HIST) || "[]");
      if (Array.isArray(h)) estado.historico = h.slice(0, 40);
    } catch (_) {}
    try {
      const tema = localStorage.getItem(LS_TEMA) || "dark";
      document.documentElement.dataset.theme = tema === "light" ? "light" : "dark";
    } catch (_) {}
  }

  // ------------------------------------------------------------- opções UI
  function cfgParaControles() {
    const c = estado.cfg;
    el.perfil.value = PERFIS[c.perfil] ? c.perfil : "personalizado";
    el.motor.value = c.motor;
    el.algoritmo.value = String(c.algoritmo);
    el.nivel.value = String(c.nivel ?? 0);
    el.filtro.value = c.filtro || "none";
    el.parsing.value = c.parsing;
    el.podar.value = String(c.podar);
    el.iteracoes.value = String(c.iteracoes);
    el.workers.value = String(c.workers);
    el.chunk.value = String(c.chunk);
    el.limite.value = String(c.limite);
    el.metodo.value = c.metodo;
    el.formato.value = FORMATOS.includes(c.formato) ? c.formato : "auto";
    el.frame.checked = Boolean(c.frame);
    el.variante.value = c.variante || "equilibrado";
  }
  function aplicaPerfil(nome) {
    if (nome === "personalizado" || !PERFIS[nome]) {
      estado.cfg.perfil = "personalizado";
    } else {
      estado.cfg = { perfil: nome, ...PERFIS[nome] };
    }
    cfgParaControles();
    salvarCfg();
  }
  function lerControles() {
    const c = {
      motor: el.motor.value,
      algoritmo: Number(el.algoritmo.value),
      nivel: Number(el.nivel.value),
      filtro: el.filtro.value,
      parsing: el.parsing.value,
      podar: Number(el.podar.value),
      iteracoes: Number(el.iteracoes.value),
      workers: Number(el.workers.value),
      chunk: Number(el.chunk.value),
      limite: Number(el.limite.value),
      metodo: el.metodo.value,
      formato: el.formato.value,
      frame: Boolean(el.frame.checked),
      variante: el.variante.value,
    };
    if (!FORMATOS.includes(c.formato)) return false;
    if (!Number.isFinite(c.nivel) || c.nivel < 0 || c.nivel > 31) return false;
    if (!["none", "delta", "bcj", "shuffle"].includes(c.filtro)) return false;
    if (!Number.isFinite(c.podar) || c.podar < 0 || c.podar > 258) return false;
    if (!Number.isFinite(c.iteracoes) || c.iteracoes < 1 || c.iteracoes > 32) return false;
    if (!Number.isFinite(c.workers) || c.workers < 0 || c.workers > 64) return false;
    if (!Number.isFinite(c.chunk) || c.chunk < 0.1 || c.chunk > 16) return false;
    if (!Number.isFinite(c.limite) || c.limite < 1 || c.limite > 65536) return false;
    estado.cfg = { ...estado.cfg, ...c, perfil: "personalizado" };
    el.perfil.value = "personalizado";
    salvarCfg();
    return true;
  }
  function ligarOpcoes() {
    el.perfil.addEventListener("change", () => aplicaPerfil(el.perfil.value));
    for (const x of [el.motor, el.algoritmo, el.nivel, el.filtro, el.parsing, el.podar, el.iteracoes, el.workers, el.chunk, el.limite, el.metodo, el.formato, el.frame, el.variante]) {
      x.addEventListener("change", () => {
        if (!lerControles()) {
          toast("Valor inválido nas opções — ajuste os campos", "erro");
          cfgParaControles();
        }
      });
    }
    el.btnTema.addEventListener("click", () => {
      const atual = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = atual;
      try { localStorage.setItem(LS_TEMA, atual); } catch (_) {}
    });
  }

  // ------------------------------------------------------------------ fila
  function adicionarCaminhos(caminhos) {
    const validos = (caminhos || []).filter((p) => typeof p === "string" && p.trim().length > 0);
    if (!validos.length) return;
    const modo = el.modo.value;
    for (const caminho of validos) {
      if (modo === "zip" || modo === "tar") {
        // um único job ZIP/TAR agrupa os arquivos adicionados
        const existente = estado.fila.find((it) => it.operacao === modo && it.status === "pendente");
        if (existente) {
          existente.entradas.push(caminho);
          if (!existente.saida) existente.saida = saidaPadrao(modo, existente.entradas, estado.cfg);
        } else {
          estado.fila.push(criarItem(modo, [caminho]));
        }
        continue;
      }
      const op = modo === "auto" ? opAutomatica(caminho) : modo;
      estado.fila.push(criarItem(op, [caminho]));
    }
    renderFila();
    atualizarBotoes();
    toast(`${validos.length} arquivo(s) adicionado(s) à fila`, "ok");
  }
  function criarItem(op, entradas) {
    return {
      id: `j${Date.now().toString(36)}-${estado.seq++}`,
      operacao: op,
      entradas: entradas.slice(),
      saida: saidaPadrao(op, entradas, estado.cfg),
      status: "pendente",
      resultado: null,
      erro: null,
      tempoMs: null,
      razao: null,
      motor: null,
      pct: 0,
      feito: 0,
      total: 0,
    };
  }
  function removerItem(id) {
    if (estado.executando && estado.atualId === id) return;
    estado.fila = estado.fila.filter((it) => it.id !== id);
    renderFila();
    atualizarBotoes();
  }
  function badgeTexto(status) {
    return { pendente: "Pendente", executando: "Executando…", ok: "Concluído", erro: "Erro", cancelado: "Cancelado" }[status] || status;
  }
  function renderFila() {
    el.filaVazia.classList.toggle("hidden", estado.fila.length > 0);
    el.fila.innerHTML = estado.fila.map((it) => {
      const nome = it.entradas.length === 1 ? baseNome(it.entradas[0]) : `${it.entradas.length} arquivos (${baseNome(it.entradas[0])}, …)`;
      const grupo = it.operacao === "tar" ? "TAR" : (it.operacao === "zip" ? "ZIP" : "arquivo");
      const entradaTxt = it.entradas.length === 1 ? it.entradas[0] : `${it.entradas.length} arquivos para agrupar no ${grupo}`;
      const ehExec = estado.executando;
      const infos = [];
      if (it.status === "ok" || it.status === "erro") {
        if (it.razao != null) infos.push(`${Number(it.razao).toFixed(2)}×`);
        if (it.tempoMs != null) infos.push(fmtMs(it.tempoMs));
        if (it.motor) infos.push(String(it.motor).replace("nativo_", "").replace("_core_", " "));
        if (it.resultado) {
          if (it.resultado.formato && ["codec", "container", "tar", "untar"].includes(it.resultado.comando)) {
            infos.push(String(it.resultado.formato));
          }
          if (it.resultado.entrada_bytes != null && it.resultado.saida_bytes != null) {
            infos.push(`${fmtBytes(it.resultado.entrada_bytes)} → ${fmtBytes(it.resultado.saida_bytes)}`);
          }
          if (it.resultado.n_arquivos != null) infos.push(`${it.resultado.n_arquivos} arquivo(s)`);
        }
      }
      return `
        <div class="fila-item item-${esc(it.status)}" data-id="${esc(it.id)}">
          <div class="item-top">
            <span class="item-op" title="${esc(OPS[it.operacao] || it.operacao)}">${esc(OPS_CURTO[it.operacao] || it.operacao)}</span>
            <span class="item-nome" title="${esc(it.entradas.join("\n"))}">${esc(nome)}</span>
            <span class="item-badge badge-${esc(it.status)}">${esc(badgeTexto(it.status))}</span>
            <button class="btn btn-ghost btn-icon btn-remover" data-id="${esc(it.id)}" title="Remover da fila" ${ehExec || it.status === "executando" ? "disabled" : ""}>✕</button>
          </div>
          <div class="item-entrada" title="${esc(entradaTxt)}">${esc(entradaTxt)}</div>
          <div class="item-paths">
            <div class="item-saida-wrap">
              <span class="muted small">Saída</span>
              <input class="item-saida" data-id="${esc(it.id)}" value="${esc(it.saida || "")}" placeholder="caminho de saída" ${ehExec ? "disabled" : ""} />
            </div>
            <button class="btn btn-ghost btn-sm btn-escolher-saida" data-id="${esc(it.id)}" ${ehExec ? "disabled" : ""}>Escolher…</button>
          </div>
          <div class="item-progress"><div class="item-progress-fill" style="width:${Number(it.pct) || 0}%"></div></div>
          ${it.status === "executando" ? `<div class="item-progresso-txt muted">${Number(it.pct) || 0}%${it.total ? ` · ${fmtBytes(it.feito)} / ${fmtBytes(it.total)}` : (it.feito ? ` · ${fmtBytes(it.feito)}` : "")}</div>` : ""}
          ${infos.length ? `<div class="item-info">${infos.map((x) => `<span>${esc(x)}</span>`).join("")}</div>` : ""}
          ${it.status === "erro" && it.erro ? `<div class="item-erro-msg">${esc(it.erro)}</div>` : ""}
        </div>`;
    }).join("");
    el.fila.querySelectorAll(".btn-remover").forEach((b) => b.addEventListener("click", () => removerItem(b.dataset.id)));
    el.fila.querySelectorAll(".item-saida").forEach((inp) => {
      inp.addEventListener("change", () => {
        const it = estado.fila.find((x) => x.id === inp.dataset.id);
        if (it) { it.saida = inp.value.trim(); }
      });
    });
    el.fila.querySelectorAll(".btn-escolher-saida").forEach((b) => b.addEventListener("click", async () => {
      const it = estado.fila.find((x) => x.id === b.dataset.id);
      if (!it || !invoke) return;
      try {
        const escolhido = await invoke("escolher_salvar", { nomeSugerido: baseNome(it.saida || "") });
        if (escolhido) { it.saida = escolhido; renderFila(); }
      } catch (e) { toast(String(e), "erro"); }
    }));
  }

  function atualizarBotoes() {
    const pendentes = estado.fila.filter((it) => it.status === "pendente").length;
    const total = estado.fila.length;
    el.btnIniciar.disabled = estado.executando || pendentes === 0;
    el.btnCancelar.disabled = !estado.executando;
    el.btnLimpar.disabled = estado.executando || total === 0;
    el.btnAdicionar.disabled = estado.executando;
    if (estado.executando) {
      el.dica.textContent = estado.cancelando ? "Cancelando a tarefa atual…" : "Processando a fila — você pode cancelar a qualquer momento.";
    } else if (total === 0) {
      el.dica.textContent = "Adicione arquivos para habilitar o processamento.";
    } else if (pendentes === 0) {
      el.dica.textContent = "Todas as tarefas da fila foram processadas.";
    } else {
      el.dica.textContent = `${pendentes} tarefa(s) pendente(s) na fila.`;
    }
    atualizarResumo();
  }
  function atualizarResumo() {
    const total = estado.fila.length;
    if (total === 0) {
      el.resumo.classList.add("hidden");
      return;
    }
    el.resumo.classList.remove("hidden");
    const feitos = estado.fila.filter((it) => ["ok", "erro", "cancelado"].includes(it.status) && it.id !== estado.atualId).length;
    const pct = total ? Math.round((feitos / total) * 100) : 0;
    el.resumoTexto.textContent = `${feitos} de ${total} tarefa(s) concluída(s)`;
    const atual = estado.fila.find((it) => it.id === estado.atualId);
    el.resumoAtual.textContent = atual ? `Agora: ${baseNome(atual.entradas[0] || "")}` : "";
    el.resumoBarra.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  }

  // ------------------------------------------------------------- execução
  function specDoItem(it) {
    const c = estado.cfg;
    return {
      id: it.id,
      operacao: it.operacao,
      entradas: it.entradas,
      saida: it.saida || null,
      motor: c.motor,
      parsing: c.parsing,
      podar: Number(c.podar),
      iteracoes: Number(c.iteracoes),
      workers: Number(c.workers),
      chunk_mib: Number(c.chunk),
      algoritmo: Number(c.algoritmo),
      nivel: Number(c.nivel),
      filtro: c.filtro,
      metodo: c.metodo,
      limite_mib: Number(c.limite),
      formato: c.formato || "auto",
      frame: Boolean(c.frame),
      variante: c.variante || "equilibrado",
    };
  }
  function mensagemErroResultado(res) {
    if (!res) return "falha desconhecida ao executar";
    const r = res.resultado;
    if (r && typeof r === "object" && r.erro) return String(r.erro);
    if (res.stderr && res.stderr.trim()) return res.stderr.trim().split(/\r?\n/).slice(-3).join(" | ");
    if (res.stdout && res.stdout.trim()) return res.stdout.trim().split(/\r?\n/).slice(-2).join(" | ");
    return `processo terminou com código ${res.codigo}`;
  }
  function registrarHistorico(it, status, erro) {
    const res = it.resultado || null;
    estado.historico.unshift({
      ts: Date.now(),
      operacao: it.operacao,
      entrada: it.entradas.length === 1 ? baseNome(it.entradas[0]) : `${it.entradas.length} arquivos`,
      entrada_path: it.entradas[0] || "",
      saida: it.saida || "",
      status,
      erro: erro || "",
      razao: res ? res.razao : null,
      tempo_ms: res ? res.tempo_ms : null,
      motor: res ? res.motor : it.motor || null,
      entrada_bytes: res ? res.entrada_bytes : null,
      saida_bytes: res ? res.saida_bytes : null,
    });
    estado.historico = estado.historico.slice(0, 40);
    salvarHist();
    renderHistorico();
  }
  async function iniciarFila() {
    if (estado.executando) return;
    if (!invoke) { toast("Abra o aplicativo pelo Tauri (gpurar-desktop) para executar", "erro"); return; }
    const pendentes = estado.fila.filter((it) => it.status === "pendente");
    if (!pendentes.length) { toast("Nenhuma tarefa pendente na fila"); return; }
    estado.executando = true;
    estado.cancelando = false;
    for (const it of pendentes) {
      it.status = "executando"; it.erro = null; it.resultado = null; it.razao = null; it.tempoMs = null; it.motor = null;
      it.pct = 0; it.feito = 0; it.total = 0;
      estado.atualId = it.id;
      renderFila(); atualizarBotoes();
      log(`▶ ${OPS[it.operacao]}: ${baseNome(it.entradas[0] || "")}${it.entradas.length > 1 ? ` (+${it.entradas.length - 1})` : ""}`);
      let res;
      try {
        res = await invoke("executar_job", { job: specDoItem(it) });
      } catch (e) {
        res = { sucesso: false, cancelado: false, codigo: -1, stdout: "", stderr: "", resultado: null, erroBackend: String(e) };
      }
      if (res.cancelado) {
        it.status = "cancelado"; it.erro = "Cancelado pelo usuário";
        estado.atualId = null;
        renderFila(); atualizarResumo();
        log("■ Tarefa cancelada pelo usuário");
        registrarHistorico(it, "erro", "cancelado");
        break;
      }
      const ok = Boolean(res.sucesso && !res.erroBackend);
      if (ok) {
        const r = res.resultado || {};
        it.status = "ok"; it.resultado = r; it.razao = r.razao ?? null; it.tempoMs = r.tempo_ms ?? null; it.motor = r.motor || null;
        log(`✓ ${baseNome(it.entradas[0] || "")}: razão ${r.razao != null ? Number(r.razao).toFixed(2) + "x" : "—"}, ${fmtMs(it.tempoMs)}, motor ${r.motor || "—"}`);
        registrarHistorico(it, "ok");
      } else {
        const erro = res.erroBackend || mensagemErroResultado(res);
        it.status = "erro"; it.erro = erro; it.resultado = res.resultado || null;
        if (res.resultado && res.resultado.motor) it.motor = res.resultado.motor;
        log(`✗ ${baseNome(it.entradas[0] || "")}: ${erro}`);
        registrarHistorico(it, "erro", erro);
      }
      estado.atualId = null;
      renderFila(); atualizarBotoes();
    }
    estado.executando = false;
    estado.cancelando = false;
    estado.atualId = null;
    renderFila(); atualizarBotoes();
    const erros = pendentes.filter((it) => it.status === "erro").length;
    if (erros === 0) toast("Fila concluída com sucesso", "ok");
    else toast(`Fila concluída com ${erros} erro(s)`, "erro");
  }
  async function cancelarFila() {
    if (!estado.executando || !invoke) return;
    estado.cancelando = true;
    atualizarBotoes();
    try {
      await invoke("cancelar_execucao");
      log("Solicitação de cancelamento enviada…");
    } catch (e) {
      toast(String(e), "erro");
    }
  }

  // --------------------------------------------------------------- histórico
  function renderHistorico() {
    const h = estado.historico;
    el.histVazio.classList.toggle("hidden", h.length > 0);
    el.historico.innerHTML = h.map((x) => {
      const hora = new Date(x.ts).toLocaleString("pt-BR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
      const badge = x.status === "ok" ? "badge-ok" : "badge-erro";
      const meta = [];
      if (x.razao != null) meta.push(`${Number(x.razao).toFixed(2)}×`);
      if (x.tempo_ms != null) meta.push(fmtMs(x.tempo_ms));
      if (x.motor) meta.push(String(x.motor).replace("nativo_", "").replace("_core_", " "));
      if (x.entrada_bytes != null && x.saida_bytes != null) meta.push(`${fmtBytes(x.entrada_bytes)} → ${fmtBytes(x.saida_bytes)}`);
      return `
        <div class="hist-item" title="${esc(x.entrada_path || x.entrada)}">
          <div class="hist-top">
            <span class="hist-op">${esc(OPS_CURTO[x.operacao] || x.operacao)}</span>
            <span class="item-badge ${badge}">${x.status === "ok" ? "OK" : "Erro"}</span>
            <span class="hist-hora">${esc(hora)}</span>
          </div>
          <div class="hist-nome">${esc(x.entrada)}${x.status === "ok" ? "" : " — falhou"}</div>
          ${meta.length ? `<div class="hist-meta">${meta.map((m) => `<span>${esc(m)}</span>`).join("")}</div>` : ""}
          ${x.status !== "ok" && x.erro ? `<div class="hist-erro">${esc(x.erro)}</div>` : ""}
        </div>`;
    }).join("");
  }

  // --------------------------------------------------------------- backend
  async function verificarBackend() {
    if (!invoke) {
      el.status.textContent = "Tauri indisponível (abra pelo app)";
      el.status.className = "chip chip-err";
      return;
    }
    try {
      const info = await invoke("estado_app");
      estado.info = info;
      if (!info.encontrado) {
        el.status.textContent = "CLI nativa não encontrada";
        el.status.className = "chip chip-err";
        el.banner.hidden = false;
        el.banner.textContent = `${info.erro || "CLI nativa (gpurar-native) não encontrada."} Use GPURAR_NATIVE_BIN ou compile com tools/build_cli_rust.ps1 / tools/build_native_unix.sh.`;
        log(`✗ ${info.erro || "CLI nativa não encontrada"}`, "erro");
      } else {
        el.status.textContent = `${info.versao || "gpurar-native"}${info.cuda_dll ? " · CUDA disponível" : " · CPU"}`;
        el.status.className = `chip ${info.cuda_dll ? "chip-ok" : "chip-muted"}`;
        el.status.title = `Binário: ${info.bin}`;
        log(`Núcleo nativo: ${info.bin} · ${info.versao} · ${info.cuda_dll ? "gpurar_cuda presente" : "sem gpurar_cuda"}`);
      }
    } catch (e) {
      el.status.textContent = "erro ao verificar núcleo";
      el.status.className = "chip chip-err";
      log(`✗ falha ao consultar estado: ${e}`);
    }
  }

  function ligarAcoes() {
    el.btnAdicionar.addEventListener("click", async () => {
      if (!invoke) { toast("Abra o aplicativo pelo Tauri para escolher arquivos", "erro"); return; }
      try {
        const arquivos = await invoke("escolher_arquivos");
        adicionarCaminhos(arquivos || []);
      } catch (e) { toast(String(e), "erro"); }
    });
    el.btnLimpar.addEventListener("click", () => {
      if (estado.executando) return;
      estado.fila = [];
      renderFila(); atualizarBotoes();
    });
    el.btnIniciar.addEventListener("click", iniciarFila);
    el.btnCancelar.addEventListener("click", cancelarFila);
    el.btnLimparLog.addEventListener("click", () => { el.log.textContent = ""; });
    el.btnLimparHist.addEventListener("click", () => {
      estado.historico = []; salvarHist(); renderHistorico(); toast("Histórico limpo");
    });
    el.modo.addEventListener("change", () => {
      const m = el.modo.value;
      if (m !== "auto") {
        const agrupa = m === "zip" || m === "tar";
        toast(`Próximos arquivos: ${OPS[m]}${agrupa ? ` (agrupados em um ${m === "zip" ? "ZIP" : "TAR"})` : ""}`);
      }
    });
  }

  function ligarProgressoEventos() {
    if (!listen) return;
    listen("job-progresso", (ev) => {
      const p = ev && ev.payload !== undefined ? ev.payload : ev;
      if (!p || !p.id) return;
      const it = estado.fila.find((x) => x.id === p.id);
      if (!it) return;
      it.pct = Number(p.pct) || 0;
      it.feito = Number(p.feito) || 0;
      it.total = Number(p.total) || 0;
      const node = el.fila.querySelector(`.fila-item[data-id="${it.id}"]`);
      if (!node) return;
      const fill = node.querySelector(".item-progress-fill");
      if (fill) fill.style.width = `${Math.max(0, Math.min(100, it.pct))}%`;
      const txt = node.querySelector(".item-progresso-txt");
      if (txt) {
        txt.textContent = `${it.pct}%` +
          (it.total ? ` · ${fmtBytes(it.feito)} / ${fmtBytes(it.total)}` : (it.feito ? ` · ${fmtBytes(it.feito)}` : ""));
      }
    }).catch(() => {});
  }

  function ligarDragDrop() {
    if (!listen) return;
    const mostrar = () => el.overlay.classList.add("ativo");
    const esconder = () => el.overlay.classList.remove("ativo");
    listen("tauri://drag-enter", () => mostrar()).catch(() => {});
    listen("tauri://drag-over", () => mostrar()).catch(() => {});
    listen("tauri://drag-leave", () => esconder()).catch(() => {});
    listen("tauri://drag-drop", (ev) => {
      esconder();
      const p = ev && ev.payload !== undefined ? ev.payload : ev;
      const caminhos = Array.isArray(p) ? p : (p && Array.isArray(p.paths) ? p.paths : []);
      adicionarCaminhos(caminhos);
    }).catch(() => {});
    // fallback HTML5 (quando o evento nativo não intercepta)
    window.addEventListener("dragover", (e) => { e.preventDefault(); });
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      esconder();
      const arquivos = Array.from(e.dataTransfer?.files || []);
      const caminhos = arquivos.map((f) => f.path).filter(Boolean);
      if (caminhos.length) adicionarCaminhos(caminhos);
    });
  }

  function init() {
    carregarCfg();
    cfgParaControles();
    ligarOpcoes();
    ligarAcoes();
    ligarProgressoEventos();
    ligarDragDrop();
    renderFila();
    renderHistorico();
    atualizarBotoes();
    log("gpu-rar desktop pronto — núcleo nativo sem Python/torch");
    verificarBackend();
  }
  init();
})();
