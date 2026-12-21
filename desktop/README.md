# gpu-rar desktop (Tauri v2)

GUI de produto leve (Rust + WebView2/WebKit) que fala diretamente com a CLI
nativa `gpurar-native` — **sem Python/torch** no processo da interface.

## Recursos

- **Fila de arquivos** com arrastar-e-soltar (Tauri drag-drop) e seletor de
  arquivos (`rfd`), operação automática pela extensão (`.gpurar`, `.deflate`,
  `.zip`, `.tar[.gz/.bz2/.xz/.zst/.br/.lz4/.lzfse/.lzma]`, `.codec`/`.frame`,
  contêineres `.gz/.bz2/.xz/.lzma/.zst/.br/.lz4/.lzfse/.Z/.zpaq/.lzh`) ou
  modo explícito: comprimir/descomprimir `.gpurar`, Deflate, TAR/untar, codec
  (payload ou frame LZ4/Snappy), contêiner standalone, criar ZIP agrupando
  arquivos, extrair ZIP; saída editável por item e botão "Escolher…".
- **Perfis** persistentes: Rápido, Equilibrado (padrão), Máxima compressão
  (Deflate ótimo) e ZIP rápido, além de opções avançadas: motor
  (`auto`/`cpu`/`cuda`), algoritmo (todos os IDs implementados de 1 a 30,
  inclusive LZFX/LZVN/LZRW/LZP/Huffman), nível, filtro
  (`none`/`delta`/`bcj`/`shuffle`), formato de contêiner/TAR (`auto`, `tar`,
  `gzip`, `bzip2`, `xz`, `lzma`, `zstd`, `brotli`, `lz4`, `lzfse`, `z`, `zpaq`,
  `lzh`) e checkbox de frame LZ4/Snappy para operações de codec, parsing
  (`guloso`/`otimo`), podar, iterações, workers, chunk (MiB), método ZIP e
  limite de extração (MiB, anti zip bomb).
- **Execução sequencial cancelável com progresso por chunk**: backend Rust
  executa `gpurar-native --progresso --json`, lê os eventos JSON de progresso
  no stderr e emite `job-progresso` para o frontend (barra e percentual/bytes
  de cada item em tempo real), devolve o resultado (razão, tempo, motor,
  bytes) e o botão Cancelar encerra o processo filho em execução. `workers=0`
  na GUI usa até 8 threads por chunk no Deflate (DP ótimo/CPU).
- **Histórico local** (últimas 40 tarefas, `localStorage`) com status, razão,
  tempo, motor e erro; tema claro/escuro persistente.
- **Bandeja do sistema**: menu "Mostrar janela"/"Sair"; fechar a janela (X)
  esconde para a bandeja (use Sair na bandeja para encerrar).
- Interface HTML/CSS/JS sem bundler/npm (arquivos estáticos embutidos no
  binário via `frontendDist: "../ui"`).

## Estrutura

```
desktop/
  ui/                     frontend estático (index.html, styles.css, app.js)
  src-tauri/
    Cargo.toml            binário gpurar-desktop (tauri 2, rfd, serde_json)
    build.rs              tauri-build
    tauri.conf.json       janela 1220x820, dragDropEnabled, withGlobalTauri
    capabilities/default.json
    icons/                32x32.png, 128x128.png, icon.ico
    src/main.rs           comandos Tauri, execução/cancelamento, bandeja
    src/jobs.rs           JobSpec -> args da CLI nativa + testes unitários
```

## Build e execução (Windows)

```powershell
# compila núcleo/CLI nativos se faltarem, compila o Tauri em release e
# monta dist\gpurar-desktop\ (GUI + gpurar-native.exe + gpurar_core.dll + gpurar_cuda.dll)
powershell -ExecutionPolicy Bypass -File tools\build_desktop.ps1
dist\gpurar-desktop\gpurar-desktop.exe

# equivalente manual
cargo build --release --manifest-path desktop\src-tauri\Cargo.toml
desktop\src-tauri\target\release\gpurar-desktop.exe

# testes do backend (montagem de args, validação e round-trip .gpurar via CLI)
cargo test --release --manifest-path desktop\src-tauri\Cargo.toml

# smoke de inicialização (grava ms até o setup e encerra)
$env:GPURAR_STARTUP_LOG = "$env:TEMP\gpurar_startup.txt"
desktop\src-tauri\target\release\gpurar-desktop.exe
```

A CLI nativa é procurada em `$GPURAR_NATIVE_BIN`, ao lado do executável (e em
`native/`/`resources/`), nos ancestrais (layout do repositório) e no diretório
atual. O status do núcleo (versão e presença de `gpurar_cuda.dll`) aparece no
topo da janela.

## Instaladores e recursos embutidos

`tools/build_desktop.ps1` copia `gpurar-native.exe`, `gpurar_core.dll` e
`gpurar_cuda.dll` para `desktop/src-tauri/resources/` antes do build; o
`tauri.conf.json` embute `resources/*` no bundle e o backend procura a CLI/DLLs
em `resource_dir()`/`resources/` (além de `GPURAR_NATIVE_BIN`, ao lado do exe e
ancestrais).

- Bundle Tauri NSIS: `npx --yes @tauri-apps/cli@2.13.1 build --bundles nsis`
  (executar em `desktop/`) → `target/release/bundle/nsis/gpu-rar_0.2.0_x64-setup.exe`
  (~1,60 MB, instalado testado em pasta temporária com `resources/`).
- Bundle Tauri MSI (WiX): `--bundles msi` → `.../bundle/msi/*.msi` (~2,37 MB).
- Instalador Inno Setup do pacote nativo `dist/gpurar-desktop/`:
  `powershell -ExecutionPolicy Bypass -File tools/compilar_instalador.ps1 -Tipo desktop`
  (opcional `-BaixarInno`) → `dist/gpurar-desktop-setup-0.2.0.exe` (~3,42 MB).
- Release completa: `powershell -ExecutionPolicy Bypass -File tools/gerar_release.ps1`
  → `dist/release/v0.2.0/` com wheel, zips, bundles, instaladores, changelog
  e SHA256SUMS; o workflow `.github/workflows/release.yml` publica em tags `v*`.

## Medições locais (Windows, Ryzen 7 5700X, RTX 3060)

- Binário `gpurar-desktop.exe`: **3,46 MB** (release, LTO/strip), sem torch.
- Pacote `dist/gpurar-desktop/` (GUI + `gpurar-native.exe` + `gpurar_core.dll`
  + `gpurar_cuda.dll`): ~5,0 MB.
- Startup medido (spawn → hook `setup`, 5 execuções): **~0,51 s** em cache
  quente (min 0,41 s, max 0,56 s) e ~0,98 s a frio (min 0,90 s, max 1,30 s) —
  dominado pelo WebView2/Tauri (não pelo núcleo nativo); acima da meta inicial
  de ≲300 ms (estimativa para WebView; PySide/Qt nativo seria mais rápido no
  arranque, ao custo de UI mais trabalhosa).

## Notas de segurança/robustez

- O backend valida operação, motor, parsing, podar (≥0), iterações (≥1),
  workers (≥0), chunk (0–16 MiB), algoritmo (1/2), método ZIP e limite
  (≥1 MiB) antes de executar; `deflate_decompress` força CPU quando o motor
  `cuda` é selecionado (inflate em stream única é sempre CPU).
- Nenhum shell é usado: processos são criados diretamente via
  `std::process::Command` com argumentos separados (sem interpolação).
- O Tauri está configurado com `withGlobalTauri` e CSP `null` apenas para os
  assets locais embutidos (`../ui`), sem carregar conteúdo remoto.
