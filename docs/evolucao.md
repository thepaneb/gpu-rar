# Evolução do gpu-rar: plataformas, binários, CLI e GUI

Análise feita em 20/12/2026 na máquina de referência (Windows x64, Ryzen 7
5700X, RTX 3060 12 GB, Python 3.14.11, torch 2.14.1+cu130). Números medidos
nesta máquina estão marcados como **[medido]**; estimativas/faixas típicas de
mercado estão marcadas como **[estimado]**.

## 1. Resumo executivo

- O **núcleo** já é forte: encoder Deflate guloso **8–9 ms/MiB** na GPU
  (108–127 MiB/s), parsing ótimo (DP) **46–59 ms/MiB** com razão 5,72 / 9,83
  / 8,82 / 3,60 (3–17% acima do zlib6), inflate CUDA em batch **ler_zip_gpu
  8,6–10,2 ms** para 8 MiB (2048 entradas, ~4× o `zipfile` CPU), rANS nativo
  ~0,9–2,9 GiB/s, formato `.gpurar` com streams CUDA.
- O maior ponto de evolução **não é o algoritmo**: é o **acoplamento a
  Python + PyTorch**. Só importar `torch` custa **1,96 s [medido]**, o que
  domina o startup de qualquer CLI/GUI e infla o tamanho de um binário
  empacotado (PyInstaller/Nuitka com torch+CUDA passa de ~1,5–2,5 GB
  [estimado]).
- Estratégia recomendada: **manter o Python/torch como oráculo de benchmark
  e prototipagem**, mas extrair um **núcleo nativo portátil (C++/CUDA + C++ CPU)**
  com API C para as funções de compressão/descompressão, e construir em cima
  dele: (a) **CLI nativa leve** (Rust ou C++), (b) **GUI fina** (tkinter hoje;
  Tauri/Qt depois) que só fala com o CLI/daemon, (c) **binários por
  plataforma** gerados em CI (`.exe`/`.dll` no Windows, ELF/`.so` no Linux,
  Mach-O/`.dylib` no macOS).

## 2. Estado atual e pontos de evolução

### 2.1 O que já existe

| componente | estado | evidência |
|---|---|---|
| `.gpurar` (BWT+MTF+RLE+Huffman, streams CUDA) | pronto, testado | 8 MiB GPU: 0,88–1,46 s comp / 0,40–0,81 s decomp; 7,6–19,6× / 5,0–7,9× a CPU |
| Deflate/ZIP encoder (guloso + ótimo DP) | pronto, testado vs zlib | 8–9 ms/MiB guloso; 46–59 ms/MiB ótimo; `ler_zip_gpu` 8,6–10,2 ms |
| Inflate CUDA (1 thread/stream) | pronto, testado vs zlib níveis 1/6/9 | DLL 3,5–5,6 ms; DLL+parse 8,6–10,2 ms (8 MiB / 2048 entradas) |
| rANS CUDA nativo (DLL) | pronto, testado | 0,9–2,9 GiB/s comp / 1,1–2,2 GiB/s decomp (8 MiB) |
| CLI Python | `compress`, `decompress`, `deflate`, `inflate`, `zip`, `unzip`, `bench`, `gui`; `--json` | `--help` **102 ms [medido]**; `deflate`/`inflate` com `--parsing/--podar/--iteracoes/--workers`; `zip/unzip` com extração segura |
| GUI | tkinter com fila de arquivos e ZIP consumindo o daemon (progresso/cancelar) | `python -m gpurar gui`; `--check` = **207 ms [medido]** |
| daemon | `gpurar daemon` JSON-RPC NDJSON (TCP 127.0.0.1 ou `--stdio`), reusa CUDA/torch | progresso incremental, `cancelar` cooperativo, `shutdown`, descoberta por arquivo; testado em `test_daemon.py` |
| build nativo | Windows: 5 scripts `.ps1`; Unix: `tools/build_native_unix.sh`; CI matriz 3 SOs | DLLs Windows geradas; `.so/.dylib` via script/CI |
| carregador nativo | resolve `.dll`/`.so`/`.dylib` por plataforma | `gpurar/_libpath.py` |

### 2.2 Dívidas e pontos de evolução (priorizados)

1. **Dependência de torch no caminho quente** (impacto alto, esforço alto).
   Todo o `.gpurar`/alg2 e o benchmark dependem de `torch`; o startup de
   qualquer comando que comprima é ≥2 s e a distribuição exige instalar
   torch (com CUDA ~2–3 GB). O Deflate/ZIP já tem grande parte do trabalho em
   DLLs nativas (`lz77_native`, `deflate_pack`, `lz77_cpu`, `inflate_native`);
   falta um **encoder `.gpurar` nativo** (BWT+MTF+RLE+Huffman em CUDA/C++)
   para um binário sem Python/torch.
2. **Paridade CPU/GPU e fallback**: caminho CPU nativo existe só para LZ77
   (`lz77_cpu.cpp`); tokens/pack em CPU ainda usam torch. Um `deflate_cpu`
   nativo completo (incluindo Huffman canônico) eliminaria torch também no
   modo CPU.
3. **Empacotamento e binários por plataforma**: faltam wheels/instaladores
   assinados, versão portátil, CI com runners de GPU (hoje CI só valida CPU;
   builds CUDA exigem runner com nvcc/CCCL). macOS não tem CUDA: precisa de
   caminho CPU/MPS (kernels torch em MPS precisam ser validados) e binários
   `.dylib` universais (x86_64 + arm64).
4. **CLI**: já cobre `.gpurar` (`compress`/`decompress`), `deflate`/`inflate`
   (RFC 1951), `zip`/`unzip` (com proteção contra path traversal), `bench`,
   `gui` e `--json` em todos os comandos de arquivo. Faltam: progresso
   incremental/stdio para operações longas, modo batch, `--json` no `bench`
   e perfis de opções salvas.
5. **GUI**: a tkinter atual já consome o daemon, tem fila de arquivos,
   operações `.gpurar`/Deflate/ZIP (criar/extrair), opções do encoder,
   progresso incremental e cancelamento cooperativo; o visual ainda é básico.
   Para produto, migrar para Tauri (Rust + WebView2) ou Qt nativo mantendo o
   mesmo protocolo JSON-RPC do daemon. Faltam perfis/histórico persistentes e
   edição de opções por job.
6. **Servidor/daemon local**: implementado `gpurar daemon` (NDJSON via TCP em
   127.0.0.1 ou `--stdio`), com descoberta por arquivo (host/port/pid),
   `ping`/`info`, comandos de arquivo, progresso incremental, `cancelar`
   cooperativo e `shutdown`; operações serializadas por lock e contexto
   CUDA/torch/bibliotecas nativas reutilizados entre requisições. Faltam:
   autenticação/token (se um dia escutar além de localhost), prioridades e
   persistência de fila/histórico.
7. **Rede de segurança**: limites de memória/entrada em `inflate`/ZIP
   (proteção contra zip bombs), fuzzing do inflate/parse ZIP, CRC/verificação
   de integridade no `.gpurar` (já tem CRC32 por chunk), formatos
   versionados e compatibilidade retroativa testada.
8. **Qualidade de CI**: o workflow proposto (`.github/workflows/ci.yml`)
   roda CPU nos 3 SOs; falta job CUDA em runner com nvcc/CCCL (ou container
   `nvidia/cuda:*`) e testes de `inflate` contra corpus (zip64, data
   descriptors, ZIPs aninhados).

## 3. Binários por plataforma

### 3.1 Matriz de suporte

| plataforma | CPU | GPU | libs nativas | observações |
|---|---|---|---|---|
| Windows x64 | torch CPU / `lz77_cpu.dll` | CUDA 13.x (DLLs atuais, `sm_86` default) | `.dll` | **completo hoje**; precisa driver NVIDIA e `cudart` (redist) no PATH ou empacotado |
| Windows ARM64 | C++ compila | sem CUDA (driver/Xe?) | `.dll` (ARM) | caminho CPU nativo portável; torch ARM disponível |
| Linux x64 | torch CPU / `lz77_cpu.so` | CUDA (nvcc + CCCL) | `.so` | `tools/build_native_unix.sh`; CI ubuntu valida CPU; CUDA em runner com nvcc |
| macOS Intel/ARM | torch CPU / `lz77_cpu.dylib` | **sem CUDA**; MPS opcional | `.dylib` (universal) | precisa validar kernels torch em MPS; propagandas de GPU desabilitadas |
| Linux ARM64 | torch CPU / `lz77_cpu.so` | CUDA em Grace/Jetson | `.so` | cross-compile ou runner ARM |

### 3.2 Como gerar/entregar binários

- **Windows (Fases 1–4)**: 7 DLLs nativas (`gpurar_core`, `gpurar_cuda`,
  `lz77_native`, `lz77_cpu`, `deflate_pack`, `inflate_native`, `rans_native`)
  + CLI Rust (`gpurar-native.exe`) + desktop Tauri (`desktop/`) + wheel,
  portáteis e instaladores (NSIS/MSI/Inno Setup). Scripts em
  `tools/build_*.ps1`, `tools/gerar_release.ps1`; `native/*.dll` e binários
  gerados são ignorados pelo git.
- **Unix**: `tools/build_native_unix.sh` compila `lz77_cpu`, `gpurar_core`,
  CLI Rust (cargo) e módulos CUDA (`gpurar_cuda`, `lz77_native`,
  `deflate_pack`, `inflate_native`, `rans_native`) se houver `nvcc`+CCCL;
  `tools/gerar_release_unix.sh` gera wheel da plataforma e tarball da CLI +
  bibliotecas. Validado no CI Linux/macOS (execução e testes das 15 suítes).
- **CI**: `.github/workflows/ci.yml` roda em `windows-latest`,
  `ubuntu-latest` e `macos-latest`, compila os nativos CPU, roda as 15 suítes
  e publica artefatos (`native/*.dll|exe|so|dylib` e `native/gpurar-native`);
  `cuda.yml` (workflow_dispatch, runner self-hosted GPU) compila/testa CUDA;
  `fuzz.yml` roda fuzz noturno com seeds; `release.yml` publica GitHub Release
  em tags `v*`.
- **Distribuição Python**: `requirements.txt` + wheel/pacote. Um
  `pyproject.toml` simples (`entry_points: gpurar = gpurar.cli:main`) permite
  `pip install .` e o comando `gpurar`; para incluir as libs nativas, copiá-las
  para dentro do pacote (ou manter `native/` ao lado do pacote e ajustar
  `_libpath.py` para procurar também em `site-packages/native`).
- **Binário único**: evitar PyInstaller/Nuitka com torch+CUDA (centenas de MB
  a ~2 GB, extração lenta, antivírus). Se o objetivo é binário único real,
  extrair o **núcleo nativo C++/CUDA** com API C e expor via CLI nativa
  (Rust/C++) sem Python; distribuir como `.exe` + `.dll` (Windows), AppImage
  (Linux), `.dmg`/`.app` (macOS, CPU/MPS).
- **Instalador Windows**: Inno Setup/WiX com `gpurar.exe` (ou Python embutido
  `python.exe` + venv) + DLLs; para GPU, exigir driver CUDA e opcionalmente
  empacotar `cudart64_13.dll` (já usado nos tools).

## 4. CLI e GUI

### 4.1 CLI atual (depois da refatoração)

- `python -m gpurar compress <arquivo> [-o saida] [--device auto|cpu|cuda]
  [--chunk-mib 1] [--streams K] [--json]`
- `python -m gpurar decompress <arquivo.gpurar> [...] [--json]`
- `python -m gpurar deflate <arquivo> [-o saida] [--device] [--chunk-mib]
  [--parsing guloso|otimo] [--podar 3] [--iteracoes 3] [--workers 0]
  [--cadeia 128] [--json]` e `python -m gpurar inflate <arquivo.deflate>
  [-o saida] [--json]` (inflate por zlib RFC 1951)
- `python -m gpurar zip <arquivos...> [-o saida.zip] [--metodo auto|deflate|stored]
  [--parsing ...] [--podar ...] [--iteracoes ...] [--workers ...] [--json]`
  e `python -m gpurar unzip <arquivo.zip> [-o pasta] [--device auto|cpu|cuda]
  [--json]` (extração rejeita caminhos absolutos/`..`)
- `python -m gpurar bench ...`, `python -m gpurar gui [--check]` e
  `python -m gpurar daemon [--host 127.0.0.1 --port 0 --discovery arquivo
  --stdio --precarregar]`
- Daemon (`gpurar/daemon.py` + `gpurar/daemon_client.py`): protocolo JSON-RPC
  em NDJSON — requisição `{"id":..., "comando":..., "params":{...},
  "progresso":true}`; respostas `evento="progresso"` (feito/total/pct) e
  `evento="resultado"` (ok + campos do resultado). Comandos: ping/info,
  compress/decompress/deflate/inflate/zip/unzip, cancelar (id alvo, sem
  esperar o lock), shutdown. TCP escuta só 127.0.0.1 com porta livre e grava
  `%TEMP%/gpurar-daemon.json` (host/port/pid); `--stdio` fala o mesmo NDJSON
  por stdin/stdout. Operações reutilizam o mesmo processo/contexto CUDA.
- Imports pesados preguiçosos: `--help` em **102 ms [medido]** (era 1922 ms);
  `gui --check` em 207 ms; `import gpurar.gui` em 67 ms. Erros com `--json`
  devolvem `{"ok": false, "erro": ...}` e código de saída 1.
- **`--progresso`** (compress/decompress/deflate): emite linhas JSON
  `{"evento":"progresso","comando":...,"feito":...,"total":...,"pct":...}`
  no **stderr** a cada chunk (stdout continua com o resultado único em
  `--json`). A GUI passa `--progresso` e usa os eventos para a barra
  determinada; callbacks `progresso(feito, total)` foram adicionados a
  `deflate.comprimir_deflate` e `arquivo.comprimir`/`descomprimir`.
- Pacote: `pyproject.toml` (setuptools) + `setup.py`/`MANIFEST.in`: wheel
  específico da plataforma (`py3-none-win_amd64`, ~1,15 MB no Windows) com as
  7 DLLs e `gpurar-native.exe` dentro de `gpurar/native/`; `_libpath` acha em
  `$GPURAR_NATIVE_DIR`, `native/` do repo ou `gpurar/native/` do pacote.
  `pip wheel --no-build-isolation --no-deps .` e instalação isolada testados.
- **Portátil Windows** (`tools/empacotar_windows.ps1`): monta
  `dist/gpurar-portatil/` com runtime Python base + site-packages do `.venv`
  + wheel + `gpurar-native.exe` + `gpurar.cmd`/`gpurar-gui.cmd` (`python -s`);
  ~3,3 GB com torch/CUDA, `-SemDeps` leve (~237 MB), `-Zip` opcional;
  testado com GPU (`cuda True`) e roundtrip. `tools/gpurar.iss` permanece como
  template Inno Setup do portátil Python.
- **Desktop nativo e releases (Fases 4B–4C)**: GUI Tauri em `desktop/`
  (fila, perfis, histórico, bandeja, progresso por chunk via `--progresso`,
  cancelamento), `tools/build_desktop.ps1`, bundles Tauri NSIS/MSI com
  `resources/` embutidos, instalador Inno Setup do desktop
  (`tools/gpurar-desktop.iss` + `tools/compilar_instalador.ps1`),
  `tools/gerar_release*.ps1|sh`, `tools/assinar_windows.ps1` (template) e
  `.github/workflows/release.yml`. Pendências: certificado real de assinatura,
  instalador do portátil Python compilado e execução real dos workflows de
  release/CUDA em runner próprio.

### 4.2 GUI atual

- `gpurar/gui.py` (tkinter, biblioteca padrão): **fila de arquivos**
  (operações `.gpurar` comprimir/descomprimir, Deflate comprimir/descomprimir,
  criar ZIP com múltiplos arquivos, extrair ZIP), opções (dispositivo, parsing,
  podar, iterações, workers, chunk MiB, streams), barra de progresso
  alimentada pelos eventos do daemon, log, cancelar (cooperativo via daemon)
  e edição da saída com duplo clique.
- **Não importa torch**: fala com o `gpurar daemon` via
  `gpurar.daemon_client` (garante/inicia o daemon em background, envia os
  jobs sequencialmente e reutiliza o contexto CUDA/torch entre eles; se o
  daemon cair, tenta reiniciar uma vez). O custo de startup do torch é pago
  uma única vez no daemon (~2 s) e não por arquivo.

### 4.3 Avaliação de stacks (performance + custo)

Medições de startup nesta máquina **[medido]** (mediana de 5–10 execuções):

| processo | startup |
|---|---|
| Python 3.14 vazio | **48,5 ms** |
| `import numpy` | **139 ms** |
| `import tkinter` | **70,5 ms** |
| `import torch` | **1963 ms** |
| CLI `gpurar --help` (depois de lazy imports) | **102 ms** |
| GUI `gpurar gui --check` | **207 ms** |
| Node.js vazio | **51 ms** |
| Rust vazio (binário 124 KB) | **6,7 ms** |

Comparação de stacks para CLI e GUI:

| stack | startup típico | pacote/RAM | integração com o núcleo | veredito |
|---|---|---|---|---|
| **Python CLI (atual, lazy)** | 50 ms sem torch; ~2 s com torch | venv ~0,3–3 GB (torch) | direta (mesmo processo) | **melhor custo-benefício hoje**; ótimo para dev/benchmark; pesado para usuário final |
| **Rust/C++ CLI nativo** (dlopen/API C nas DLLs) | **~5–15 ms** | 0,1–5 MB | requer núcleo nativo (C++/CUDA), sem torch | **mais performático** para produto final (startup e memória); esforço alto até extrair alg2/Deflate CPU nativo |
| Go CLI | ~5–10 ms [estimado] | ~2–5 MB | via cgo/dlopen | bom, mas ecossistema GPU/CUDA mais pobre que Rust/C++ |
| .NET CLI (AOT) | ~20–50 ms [estimado] | ~15–30 MB | P/Invoke nas DLLs | bom no Windows, custo maior em Linux/macOS |
| **Electron** (GUI) | ~150–400 ms [estimado] | 100–250 MB RAM; >100 MB | Node + IPC | pior relação peso/RAM; só se já houver app web |
| **Tauri** (Rust + WebView2/WebKit) | ~80–250 ms [estimado] | ~5–15 MB; WebView do SO | Rust chama API C/DLLs ou CLI | **melhor GUI “de produto”** (leve, rápida, cross-platform); exige toolchain Rust/web |
| **Qt nativo (C++)** | ~30–100 ms [estimado] | ~15–40 MB | direta (C++/DLLs) | **mais performático** e maduro; maior custo de UI |
| **PySide6/PyQt6** | ~250–500 ms [estimado] | ~80–200 MB | Python direto | conveniente, mas carrega Qt + Python; pesado para distribuir |
| **tkinter** (atual) | **~70 ms de import; 207 ms no check** | embutido no Python (~poucos MB) | via daemon JSON-RPC | **mais leve e rápido para começar**, visual básico; ótima GUI fina |
| GUI web local (servidor + browser) | ~2 s (servidor com torch) | browser já aberto | HTTP/JSON-RPC | zero instalação de UI; bom para uso técnico |

Para **throughput de arquivos grandes**, todos empatam: o custo dominante é o
núcleo (CUDA/C++) — a diferença de stack aparece em **startup, memória e
tamanho do pacote**, decisiva em arquivos pequenos/uso interativo.

**Recomendação por perfil**:
- Uso técnico/desenvolvimento: **Python CLI + tkinter atual** (já funciona,
  zero dependência extra, 102–207 ms de startup sem torch).
- Produto desktop: **CLI nativa em Rust** + **GUI Tauri** (ou Qt nativo se
  quiser máximo desempenho e equipe C++), ambos falando com um **daemon/API
  local** ou diretamente com as DLLs nativas; macOS sem CUDA usando núcleo
  CPU (e MPS opcional).
- Se a prioridade for Windows apenas: .NET/WinUI ou C++/Qt com as DLLs atuais
  é o caminho mais curto para um `.exe` nativo.

## 5. Roadmap sugerido

**Fase 0 — agora** (barato, feito nesta rodada)
- CLI com imports preguiçosos, subcomando `gui`, GUI tkinter fina consumindo
  o CLI; `_libpath` portátil; `build_native_unix.sh`; CI matriz 3 SOs;
  `requirements.txt`; esta análise.

**Fase 1 — distribuição Python utilizável** *(concluída; wheel atual ~1,15 MB
com 7 DLLs + `gpurar-native.exe`: `pyproject.toml`/`setup.py`/`MANIFEST.in`,
entry point `gpurar`, CLI `deflate`/`inflate`/`zip`/`unzip`/`compress`/
`decompress`/`gui` com `--json` e `--progresso` (eventos JSON no stderr),
extração ZIP segura, `tests/test_cli.py`, portátil Windows
`tools/empacotar_windows.ps1` testado com GPU (~3,3 GB com torch/CUDA;
`-SemDeps` ~237 MB/`-Zip`) e templates Inno Setup `tools/gpurar.iss` e
`tools/gpurar-desktop.iss`)*
- Feito na 4C: releases por tag (`.github/workflows/release.yml`), wheel/
  tarballs Linux/macOS, instalador Inno Setup do desktop compilado e template
  de assinatura (`tools/assinar_windows.ps1`). Falta: certificado real de
  assinatura e compilar o instalador do portátil Python (`tools/gpurar.iss`).

**Fase 2 — GUI de produto e daemon** *(concluída: `gpurar daemon` JSON-RPC
TCP/stdio reutilizando CUDA/torch, progresso incremental, cancelar
cooperativo, shutdown e descoberta; GUI tkinter com fila de arquivos, ZIP,
progresso, cancelar e log consumindo o daemon, `tests/test_daemon.py`; GUI de
produto Tauri v2 entregue na 4B com fila drag-and-drop, perfis/histórico
persistentes, bandeja, progresso por chunk e cancelamento)*
- Falta (opcional): autenticação/token se o daemon escutar além de localhost e
  testes de carga com múltiplos clientes.

**Fase 3 — núcleo nativo portátil, binários leves** *(concluída no essencial
+ fuzz/hardening; opcionais levados ao backlog da Fase 4 —
`native/gpurar_core.cpp` (~200 KB, C++ puro) com `.gpurar` alg1/alg2
byte-idêntico ao Python (BWT/MTF/RLE/Huffman/CRC32) **e** Deflate RFC 1951
(dinâmico/fixo/stored + inflate próprio, validado contra zlib);
`native/gpurar_cuda.cu` → `gpurar_cuda.{dll,so,dylib}` (~563 KB, sem torch)
acelera alg1/alg2 em kernels CUDA próprios (BWT prefix-doubling com CUB
radix sort, MTF em blocos, RLE, unique/inv, Huffman encode/decode, BWT decode
LF+pointer doubling), **byte-idêntico ao CPU**, com fallback CPU automático
para chunks > 8 MiB/erro CUDA — 62–91 MiB/s comp e 75–90 MiB/s decomp em
processo (6,9–9,3× o core CPU), 2,4–2,7× na CLI com init CUDA;
`native/cli_rust/` gera `gpurar-native.exe`/`gpurar-native` (~245 KB,
**startup 6,6 ms [medido]**) multiplataforma — `LoadLibraryA` no Windows,
`dlopen`/`dlsym` no Unix/Linux/macOS — sem Python/torch com `compress`/
`decompress`/`deflate`/`inflate`/`zip`/`unzip`/`--motor auto|cpu|cuda`/
`--json`; medido em 4 MiB: `.gpurar` CPU 7,0–9,5 MiB/s comp, 7,1–10,6 MiB/s
decomp; Deflate 9,4–47,2 MiB/s comp (0,2–5,5% abaixo do zlib6), inflate
128–255 MiB/s; ZIP +5–10 ms; testado em `tests/test_core_nativo.py`;
`build_native_unix.sh` gera core, CLI Rust (cargo), kernels CUDA e
`gpurar_cuda` (nvcc+CCCL); wheel Windows ~1,15 MB com 7 DLLs +
`gpurar-native.exe` em `gpurar/native/`, e `dist/gpurar-portatil/` leva
`gpurar-native.exe` na raiz e em `native/` (testado com CUDA e com
`-SemDeps` ~237 MB); `cargo check` para Linux x86_64 e macOS aarch64 passa)*
- Hardening/fuzz entregue (`tests/test_fuzz_nativo.py`, suíte de fuzz): mutações/
  truncamentos/lixo em `.gpurar`, Deflate, CUDA (CPU×CUDA concordam) e CLI
  Rust; bombas de expansão rejeitadas (zip bomb declarada e subdeclarada,
  limite total, `.gpurar`/inflate `--limite-mib`); núcleo com limite de chunk
  de 16 MiB, saída padrão 1 GiB (tetos/APIs `*_limit`) e checagem do total RLE
  antes de alocar; CLI `--limite-mib` (default 1024) e `--chunk-mib <= 16`.
- Movido para o backlog da Fase 4 (4D/4C): build CUDA em CI (exige
  toolkit/driver) e empacotamento automatizado de wheel/portátil para
  Linux/macOS (hoje o CI publica `.so`/`.dylib` + `gpurar-native` como
  artefatos).

**Fase 4 — produto e caminho GPU nativo completo** *(4A, 4B, 4C e 4D
concluídas)*

Objetivo: fechar a distância entre "núcleo/CLI nativos prontos" e um produto
utilizável por usuário final — GPU também no Deflate/ZIP sem Python/torch,
GUI de produto leve e distribuição/releases assinados. Trilhas propostas,
em ordem recomendada:

- **4A — Deflate/ZIP CUDA nativo no core e na CLI Rust (concluída)** *(feito
  no ciclo 2026-12-20)*
  - `native/gpurar_cuda.cu` agora é linkado junto com `lz77_native.cu`,
    `deflate_pack.cu`, `inflate_native.cu` e `lz77_cpu.cpp` no
    `gpurar_cuda.{dll,so,dylib}` (`tools/build_gpurar_cuda.ps1` /
    `build_native_unix.sh`), sem torch/numpy no processo. Exporta
    `gpurar_cuda_deflate_compress_gpu` (LZ77 guloso CUDA ou Pareto CUDA + DP
    ótimo de CPU com `podar`/`iteracoes`; escolha dinâmico/fixo/stored;
    bit-packing CUDA) e `gpurar_cuda_inflate_gpu`/`gpurar_inflate_batch`.
    O host em C++ porta fielmente `gpurar/deflate.py`: a saída é
    **byte-idêntica ao caminho CUDA do Python** em guloso e ótimo (texto,
    json, logs, dna, zeros, aleatório, vazio, 1 byte), validada por zlib e
    em `tests/test_cuda_deflate.py`.
  - Núcleo CPU: `gpurar_core_deflate_compress_ex` com `parsing=0/1`,
    `podar`, `iteracoes`, `workers` (DP ótimo via `lz77_cpu.cpp` linkado no
    core) — `tools/build_gpurar_core.ps1` e `build_native_unix.sh` ajustados.
  - CLI Rust: `--parsing guloso|otimo`, `--podar`, `--iteracoes`,
    `--workers`, `--motor auto|cpu|cuda` para `deflate`/`zip`/`unzip` além de
    `.gpurar`, `--limite-mib` no caminho CUDA (limite de saída do `.gpurar`),
    validação de `podar>=0`/`iteracoes>=1`/`workers>=0`.
  - Decisões medidas: `inflate` em stream única continua **CPU** (o kernel
    CUDA é 1 thread/stream: ~5–8 MiB/s contra 190–304 MiB/s do CPU; `--motor
    cuda` explícito no `inflate` é rejeitado com mensagem clara). O inflate
    CUDA é usado **em lote** no `unzip` quando há ≥64 entradas e média ≤64 KiB
    (kernel 6,3 ms para 2048×4 KiB = 8,3× o CPU; 1024×16 KiB = 4,7×; para
    poucas entradas grandes o CPU vence e o JSON informa o motor efetivo CPU).
    `--motor auto`: `.gpurar` ≥1 MiB comp / ≥256 KiB decomp; `deflate`/`zip`
    ≥16 MiB (amortiza o init CUDA de ~120–150 ms); `unzip` em lote ≥8 MiB.
  - Resultados (detalhes em `docs/resultados.md`): DLL em processo, 8 MiB
    guloso: GPU 119–136 MiB/s vs CPU 9,5–63 MiB/s (1,9–14,3×); ótimo 4 MiB:
    GPU 9,7–16,8 MiB/s vs CPU 1,4–2,2 MiB/s (4,6–9,4×; razões 5,724/9,991/
    8,790/3,603). CLI em processo novo, 32 MiB guloso: GPU 53–72 MiB/s
    (447–606 ms) vs CPU 7,4–36,7 MiB/s (1,6–9,4×). Fuzz: 54 streams mutados
    no inflate CUDA sem crash; trilha de hardening/fuzz da CLI estendida.
  - Entregue depois na 4D: `--progresso` no CLI nativo (e barra por chunk na
    GUI) e `workers>1` real no DP ótimo/CUDA e no Deflate CPU. Permanecem como
    evolução opcional: otimização de sort/radix do BWT, redução do init CUDA
    (hoje ~120–150 ms por processo) e paralelismo no matching guloso CUDA.

- **4B — GUI de produto: Tauri v2 (concluída)** *(feito no ciclo
  2026-12-20; `desktop/`, ver `desktop/README.md`)*
  - App Tauri v2 em `desktop/src-tauri/` (Rust; `tauri 2.13`, `tray-icon`,
    `rfd`, `serde_json`) + frontend estático em `desktop/ui/` sem npm/bundler
    embutido via `frontendDist: "../ui"` (`withGlobalTauri: true`). Backend
    fala direto com `gpurar-native` (sem Python/torch/daemon): `jobs.rs`
    localiza o binário (`GPURAR_NATIVE_BIN`, ao lado do exe, `native/`,
    `resources/`, ancestrais do repo, cwd), valida e monta argumentos de todas
    as operações, executa em processo filho `CREATE_NO_WINDOW`, lê
    stdout/stderr em threads e devolve o JSON do resultado. `main.rs` expõe
    comandos `executar_job`, `cancelar_execucao` (kill do processo filho),
    `estado_app` (versão + presença de `gpurar_cuda`), `escolher_arquivos`,
    `escolher_pasta`, `escolher_salvar`; bandeja do sistema (Mostrar/Sair,
    clique esquerdo mostra; X oculta para a bandeja).
  - Frontend: fila com drag-and-drop nativo (`tauri://drag-drop`), botão de
    arquivos (`rfd`), operação automática por extensão ou explícita (criar
    ZIP agrupa arquivos), saída editável + "Escolher…", perfis persistentes
    (Rápido, Equilibrado, Máxima compressão Deflate ótimo, ZIP rápido,
    Personalizado), opções avançadas (motor, algoritmo `.gpurar`, parsing,
    podar, iterações, workers, chunk, método ZIP, limite de extração),
    progresso da fila, cancelamento, registro, histórico local de 40 tarefas
    (`localStorage`), tema claro/escuro, toasts e avisos de CLI ausente.
  - Build/empacotamento: `tools/build_desktop.ps1` chama builds nativos se
    faltarem, `cargo build --release` e monta `dist/gpurar-desktop/`
    (`gpurar-desktop.exe` + `gpurar-native.exe` + `gpurar_core.dll` +
    `gpurar_cuda.dll` + LEIA-ME). `cargo test --release` (3 testes): montagem
    de args de todas as operações, rejeição de parâmetros inválidos e
    round-trip `.gpurar` via CLI nativa em pasta temporária.
  - Medições: `gpurar-desktop.exe` **3,46 MB** (release, LTO/strip, sem
    torch); pacote `dist/gpurar-desktop/` **5,0 MB** (meta ≲20 MB atendida).
    Startup spawn → hook `setup` (Windows, 5 execuções): mediana **0,51 s**
    (min 0,41 s, max 0,56 s) em cache quente e ~0,98 s a frio — dominado pelo
    WebView2/Tauri, **acima** da meta inicial de ≲300 ms (que era estimativa;
    o núcleo nativo isolado abre em ~7 ms e o tkinter atual em ~207 ms).
    Smoke de inicialização rodado no exe do repo e no de `dist/` (processo
    vivo, setup concluído).
  - Pendências/limites: empacotamento Tauri (MSI/NSIS via `cargo tauri`) e
    recursos embutidos (`gpurar-native` + DLLs) ficam para 4C; progresso é por
    tarefa/fila (não há eventos percentuais por chunk no CLI nativo); não há
    testes E2E clicando na UI (apenas `cargo test` do backend + smoke de
    inicialização + checagem estática de IDs do frontend); rfd/WebKit em
    Linux/macOS não foi exercitado localmente (só Windows).

- **4C — Distribuição e releases (concluída)** *(feito no ciclo 2026-12-20)*
  - **Recursos Tauri embutidos**: `desktop/src-tauri/tauri.conf.json` inclui
    `resources/*`; `tools/build_desktop.ps1` copia `gpurar-native` +
    `gpurar_core` + `gpurar_cuda` para `desktop/src-tauri/resources/` antes do
    build (binários ignorados no git; placeholder `LEIA-ME.txt` versionado);
    `desktop/src-tauri/src/jobs.rs`/`main.rs` registram `resource_dir()` do
    Tauri e procuram a CLI/DLLs também em `resources/` (bundle NSIS/MSI
    instalado funciona com `resources/gpurar-native.exe`).
  - **Scripts de release**: `tools/gerar_release.ps1` (Windows) gera em
    `dist/release/v<versao>/`: wheel da plataforma, `gpurar-native-*-win-x64.zip`
    (CLI + DLLs), `gpurar-desktop-*-win-x64.zip`, bundles Tauri **NSIS** e
    **MSI** via `npx @tauri-apps/cli@2.13.1 build --bundles nsis,msi`,
    instalador Inno Setup, `CHANGELOG.md` e `SHA256SUMS.txt`; aceita
    `-SemMeta` (CI agrega depois), `-PularTauri`, `-PularInno`, `-BaixarInno`.
    `tools/gerar_release_unix.sh` (Linux/macOS) gera wheel da plataforma,
    tarball `gpurar-native-<versao>-<os>-<arch>.tar.gz` (CLI + `.so`/`.dylib` +
    `gpurar_cuda` se existir), changelog e checksums (POSIX `sha256sum`/
    `shasum`, sem `find -printf`).
  - **Inno Setup**: `tools/gpurar-desktop.iss` (instalador do desktop nativo
    com português do Brasil + inglês, atalhos GUI/CLI, tarefa de atalho na
    área de trabalho) compilado por `tools/compilar_instalador.ps1` (procura
    ISCC em `ISCC_EXE`, PATH, Program Files, `tools/_inno`, temp; com
    `-BaixarInno` baixa o Inno Setup 7.1.1 do GitHub e instala
    `/CURRENTUSER` em pasta temporária sem admin). `tools/gpurar.iss` continua
    como template do portátil Python (não compilado localmente).
  - **Assinatura (template)**: `tools/assinar_windows.ps1` assina PE
    (`sign /sha1 ... /fd SHA256 /tr ... /td SHA256`) quando
    `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD` estão definidos; o
    `gerar_release.ps1` chama antes dos checksums. Sem certificado, a release
    sai não assinada sem falhar.
  - **Workflow** `.github/workflows/release.yml`: dispara em push de tags `v*`
    ou `workflow_dispatch` (input `tag`). Jobs `windows` (MSVC + core/CLI +
    Inno Setup via choco + `gerar_release.ps1` + verificação de artefatos),
    `linux` e `macos` (Rust + `build_native_unix.sh` +
    `gerar_release_unix.sh` com `SEM_META=1`); job `publish` baixa todos os
    artifacts, gera `CHANGELOG.md` (git log desde a tag anterior) e
    `SHA256SUMS.txt` global e cria o GitHub Release com
    `softprops/action-gh-release@v2` (`tag_name`, `target_commitish`). O CI de
    release compila só CPU (sem CUDA redist); `gpurar_cuda.dll` entra quando
    gerado localmente com CUDA antes do release (nota documentada).
  - **Validação local (Windows)**: `tools/gerar_release.ps1` executado de
    ponta a ponta → `dist/release/v0.2.0/` com wheel 1,15 MB, CLI zip 0,69 MB,
    desktop zip 2,00 MB, NSIS setup 1,60 MB, MSI 2,37 MB, Inno setup 3,42 MB,
    CHANGELOG.md e SHA256SUMS.txt; YAML de `ci.yml` e `release.yml` validado
    com PyYAML; checksums conferidos por SHA-256; instalador Inno instalado
    silenciosamente em pasta temporária (arquivos + startup ok); bundle NSIS
    Tauri instalado silenciosamente (`resources/gpurar-native.exe` +
    `gpurar_core.dll` + `gpurar_cuda.dll` presentes, exe inicia com setup ok);
    `cargo test --release` do desktop continua passando.
  - Não validado localmente: execução real do workflow no GitHub Actions
    (Linux/macOS jobs), assinatura com certificado real, instalador do
    portátil Python (`tools/gpurar.iss`, ~3,3 GB com deps).

- **4D — Backlog e performance (concluída)** *(feito no ciclo 2026-12-20)*
  - **`--progresso` nativo**: exports `*_progresso` no core/CUDA com callback C
    `void (*)(uint64_t feito, uint64_t total, void* user)` chamado por
    chunk/bloco (`gpurar_compress_progresso`, `gpurar_decompress_limit_progresso`,
    `deflate_compress_ex_progresso`, `deflate_decompress_limit_progresso`,
    `gpurar_cuda_deflate_compress_gpu_progresso`). CLI Rust: `--progresso`
    emite no stderr o mesmo formato do CLI Python
    (`{"evento":"progresso","comando":...,"feito":...,"total":...,"pct":...}`)
    para compress/decompress/deflate/inflate/zip/unzip (callbacks por
    chunk/bloco; inflate stream única com `total=0/pct=0` por bloco; ZIP por
    entrada e unzip por arquivo escrito); stdout `--json` não é poluído. GUI
    Tauri: o backend sempre passa `--progresso` à CLI, lê o stderr linha a
    linha e emite evento Tauri `job-progresso` (`{id,feito,total,pct}`); o
    frontend atualiza a barra e o texto de percentual/bytes de cada item em
    tempo real.
  - **`workers>1` real**: no core CPU, `deflate_compress_cpp` gera tokens em
    lotes de chunks com `std::thread` (thread_local em `lz77_tokens_greedy`/
    `lz77_cpu`), emite blocos e progresso em ordem na thread principal;
    `workers=0` = automático até 8 threads, `1` = serial, `>1` = explícito.
    No CUDA DLL (`deflate_gpu_compress`), parsing ótimo com `workers=0/>1`:
    Pareto GPU em série por lote → DP de CPU em threads por chunk → tokens/
    pack/emissão em série na thread principal. Saída **byte-idêntica** ao
    serial em todas as combinações (testado em `tests/test_progresso_workers.py`,
    inclusive contra o caminho CUDA do Python em `test_cuda_deflate.py`).
    Ganhos em 4 MiB (Ryzen 7 5700X, chunk 1 MiB): CPU guloso w4 1,5–2,3×;
    CPU ótimo w4 3,2–3,35× (w8 similar); DP ótimo CUDA w4 1,38–1,66×; guloso
    CUDA permanece sequencial (matching GPU é o gargalo e usa buffers
    estáticos do kernel). `taskset`/hyperthreading: 4 e 8 threads empatam
    (8 threads lógicos = 4 núcleos físicos no 5700X).
  - **CI CUDA + fuzz contínuo**: `.github/workflows/cuda.yml` (somente
    `workflow_dispatch`, `runs-on: [self-hosted, windows, gpu]`) compila
    core/CLI/CUDA e roda `test_core_nativo`, `test_cuda_deflate`,
    `test_progresso_workers` e `test_fuzz_nativo`; `tools/build_gpurar_cuda.ps1`
    foi generalizado para autodetectar CUDA Toolkit padrão (`CUDA_PATH`,
    `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*` ou `nvcc` no PATH)
    quando o CUDA redist local não existe. `.github/workflows/fuzz.yml` roda
    noturno (cron `23 3 * * *`) e manual em Linux com matriz de 4 seeds
    (`GPURAR_FUZZ_SEED` em `tests/test_fuzz_nativo.py`), compilando core/CLI
    CPU e executando o fuzz determinístico.
  - **Testes**: nova suíte `tests/test_progresso_workers.py` (14 checagens) no
    CI; total **11 suítes verdes**; `cargo test --release` do desktop ok;
    YAML de `ci.yml`, `release.yml`, `cuda.yml` e `fuzz.yml` validado com
    PyYAML.
  - Limites: workflow `cuda.yml` não executado localmente (exige runner
    self-hosted com GPU); a autodetecção de CUDA Toolkit padrão não pôde ser
    exercitada nesta máquina (só o CUDA redist local); o fuzz noturno usa
    libFuzzer/ASan ainda como evolução futura (hoje fuzz determinístico
    Python). `--workers` não paraleliza o matching guloso CUDA.

**Fase 5 — qualidade contínua e distribuição ampliada (opcional, concluída)**
*(feito no ciclo 2026-12-20)*

- **libFuzzer/ASan dos decoders C++**: `native/fuzz_target.cpp` inclui
  `gpurar_core.cpp` no mesmo TU e exercita, para cada entrada, `.gpurar` com
  limites de saída 1 MiB e 64 B, Deflate cru (1 MiB e 64 B) e `decode_payload`
  direto (alg1/alg2, comprimento esperado derivado dos 2 primeiros bytes, sem
  framing/CRC); exceções são absorvidas e erros de memória são detectados pelo
  ASan. Modo standalone (`-DGPURAR_FUZZ_STANDALONE`, PRNG xorshift determinístico
  + casos vazios estruturados) e modo libFuzzer (`LLVMFuzzerTestOneInput`).
  `tools/build_fuzz_asan.ps1` compila com MSVC `/fsanitize=address` e roda o
  lote (testado localmente: seeds 12648430 com 3000 iterações e 42 com 1500,
  sem erros). `.github/workflows/fuzz.yml` ganhou o job `asan` (clang++
  `-fsanitize=fuzzer,address`: ASan standalone 5000 iterações + libFuzzer 45 s
  com corpus semeado por `.gpurar`/Deflate reais gerados pelo CLI) além da
  matriz de seeds do fuzz Python.
- **Instalador do portátil Python compilado**: `tools/gerar_release.ps1` aceita
  `-ComPortatil` e, após o desktop, executa `empacotar_windows.ps1 -SemDeps`
  (Python embutido + wheel + CLI nativa, ~237 MB de pasta) e
  `compilar_instalador.ps1 -Tipo portatil` (`tools/gpurar.iss`), copiando
  `gpurar-setup-0.2.0.exe` (**34,97 MB**) para a pasta de release.
  `.github/workflows/release.yml` passa `-ComPortatil` e verifica o artefato.
  Testado localmente: instalação silenciosa em pasta temporária ok;
  `gpurar.cmd --version` → `gpurar 0.2.0`; `gpurar-native.exe --version` →
  `gpurar-native 0.2.0 (core 0.2.0)`; desinstalação limpa.
- **Validação do pipeline de assinatura**: `tools/testar_assinatura.ps1` cria
  certificado code-signing self-signed temporário em `CurrentUser\My`, exporta
  PFX (base64/senha) para as variáveis de ambiente de `tools/assinar_windows.ps1`,
  assina uma cópia de `gpurar-desktop.exe` via `signtool` (Windows Kits), valida
  `SignerCertificate`/Subject/Thumbprint com `Get-AuthenticodeSignature`
  (Status `UnknownError` esperado para self-signed, sem tocar na raiz confiável
  para evitar prompt) e remove certificado/arquivos temporários. Saída local:
  `Successfully signed` + `Subject=CN=gpu-rar teste local`. O workflow usa os
  mesmos secrets (`WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD`) antes dos
  checksums.
- **Lint de workflows**: `.github/actionlint.yaml` declara `self-hosted-runner`
  label `gpu`; **actionlint 1.7.12** passou com 0 erros em `ci.yml`,
  `release.yml`, `cuda.yml` e `fuzz.yml`; job `lint` adicionado ao `fuzz.yml`
  (docker `rhysd/actionlint`); PyYAML confirma os 4 workflows.
- **Validação local final**: `tools/gerar_release.ps1 -ComPortatil` gerou
  `dist/release/v0.2.0/` com 9 arquivos (wheel 1,15 MB, CLI zip 0,69 MB,
  desktop zip 2,00 MB, NSIS 1,60 MB, MSI 2,37 MB, Inno desktop 3,42 MB,
  Inno portátil 34,97 MB, CHANGELOG.md, SHA256SUMS.txt); SHA-256 de todos os
  arquivos conferido; instalação silenciosa do instalador portátil ok;
  assinatura testada com certificado temporário; ASan standalone ok; 11 suítes
  Python + 3 testes Rust do desktop + diretório `desktop/` verdes.
- **Pendências externas assumidas**: workflows `release.yml`/`cuda.yml`/parte
  `asan`/`lint` do `fuzz.yml` ainda não executados no GitHub Actions real
  (runner self-hosted GPU e secrets de CA exigem infraestrutura externa);
  certificado de CA real para assinatura; portátil com dependências completas
  (torch/CUDA, ~3,3 GB) pode ser gerado localmente com
  `empacotar_windows.ps1` + `compilar_instalador.ps1 -Tipo portatil` (a release
  automática inclui o `-SemDeps` de 34,97 MB).

**Fase 6 - codecs livres e de patentes expiradas (Ondas 0, 1, 2, 3, 4 e 5
concluídas; plano completo em `docs/codecs-livres.md`)**
- **Onda 0 (concluída em 2026-12-20; `tests/test_codecs.py`, 12ª suíte)**:
  `native/gpurar_codec_api.h` com IDs 0–31, struct `gpurar_codec_info` e
  mini-header de payload de 16 bytes (`versao, codec_id, nivel, filtro, flags,
  reservado[3], tamanho_original`); registro/catálogo com 31 entradas;
  implementados **rle (12, PackBits)**, **lzss (13, janela 4 KiB/match 3–18)**,
  **lzw (14, 9–16 bits MSB, clear=256/end=257)**, **lzrw (15, LZRW1-like)**,
  **lzp (16, hash 4 B/64K, min 8)**, **huffman (29, canônico estático por
  bytes)** e **deflate (30, RFC 1951 raw)** em `native/gpurar_codecs_impl.h`
  (incluído no core/CUDA); filtros reversíveis **delta**, **bcj_x86** (variante
  própria com skip de 5 B) e **shuffle4**; API C `codec_total/info/id_por_nome/
  comprimir/descomprimir` + `gpurar_compress_ex_progresso`; CLI Rust
  `codecs [--json]`, `compress --algoritmo <nome|id>`, `--nivel`,
  `--filtro none|delta|bcj|shuffle`; alg1/alg2 byte-idênticos preservados;
  codecs novos em CPU com fallback CPU quando `gpurar_cuda` está presente
  (`--motor cuda`). Harness de referência em Python puro (RLE/LZSS/LZW/LZRW/
  LZP/Huffman/filtros + zlib raw Deflate) valida os dois sentidos, truncamentos,
  `max_out`, CLI, JSON e progresso; `fuzz_target.cpp` exercita os 7 codecs com
  mini-header sintetizado (ASan standalone ok); `THIRD_PARTY_NOTICES.md` criado
  (nenhum código de terceiros vendorizado); `test_codecs.py` adicionado a
  `ci.yml` e `cuda.yml`. Resultados em `docs/resultados.md` (4 MiB misto, CLI,
  mediana de 7, CPU). Decisões: Onda 0 primeiro, estratégia híbrida, somente
  Faixa A por enquanto.
- **Onda 1 (concluída em CPU/frames + GPU em lote funcional em 2026-12-21;
  `tests/test_codecs_lz.py`, 13ª suíte)**: `native/gpurar_codecs_lz_impl.h`
  implementa LZ4 block raw
  (níveis 0..12; 0/1 fast, 2..12 HC), Snappy raw block, LZF (stream liblzf),
  FastLZ níveis 1/2 (incluindo far do nível 2), LZAV v7.2 (header MIT
  vendorizado em `native/third_party/lzav.h`, mref=5/formato 4), LZJB próprio,
  LZFX (alias de streams 100% LZF) e Lizard/LZ5 níveis 10..19 (codewords LZ4,
  blocos de 128 KiB, 5 streams; observação: nesse modo o nibble baixo do token
  é o literal e o alto é match-4). Frames padrão via
  `gpurar_core_codec_frame_comprimir/descomprimir` e CLI
  `gpurar-native codec <compress|decompress> ... --frame`: LZ4 frame (FLG
  0x6C/BD 0x40, content size/checksums xxh32; decoder aceita blocos
  dependentes e frames concatenados; legacy obsoleto fora) e Snappy framing
  (chunks 0x00/0x01 com CRC32C mascarado); `--nivel` validado por codec
  (LZ4 0..12, FastLZ 1..2, Lizard 10..19; 0=default), `--frame` só em
  `codec`/LZ4/Snappy. Testes: referências Python puras (LZ4 block/frame,
  Snappy raw/framing, LZF, FastLZ 1/2, LZJB, Lizard 10..19) nos dois sentidos,
  filtros/níveis/truncamentos/`max_out`, CLI `.gpurar`/`codec`/JSON/progresso
  e validação local extra contra lz4, python-snappy, liblzf, FastLZ e Lizard
  de referência. Resultados em `docs/resultados.md` (4 MiB misto, CLI, mediana
  de 7, CPU). **GPU em lote (LZ4/Snappy/LZF/LZFX)**: implementada em
  `native/gpurar_cuda.cu` (matching LZ77 CUDA por chunk + conversores de
  matches para streams LZ4/Snappy/LZF no host; descompressão paralela por
  posição com parser de tokens + pointer jumping O(log N) com parada adaptativa
  e gather, em lotes de até 64 chunks/16 MiB; filtros no core) e integrada ao
  `.gpurar` no build CUDA; `gpu=1` no registro de 3/4/5/9. Otimizações desta
  rodada: reuso de buffers de matches na compressão (~146→161 MiB/s no LZ4) e
  troca da descompressão de 1 thread/chunk (~72 MiB/s) por expansão paralela
  (~199 MiB/s no LZ4, ~173 no Snappy, ~178 no LZF; +2,8–2,9×). Ainda é mais
  lenta que o CPU nesta máquina (4 MiB, chunk 1 MiB: LZ4 comp 160 vs 328 MiB/s,
  decomp 199 vs 262; Snappy 157 vs 381, decomp 173 vs 256; LZF 145 vs 265,
  decomp 178 vs 262; com chunks de 64 KiB a descompressão GPU fica ~1,2–1,35×
  do CPU); por isso `--motor auto` mantém CPU e `--motor cuda` força a GPU. O
  stream GPU é válido mas não é byte-idêntico ao CPU (matching max_len=258,
  cadeia 64). Lizard níveis 20..49 (LIZv1/Huffman) e LZ4 legacy frame não
  incluídos.
- **Onda 2 (concluída em 2026-12-21: Zstd/LZFSE/LZVN/Density + complemento
  LZHAM/Lizard 20..49; `tests/test_codecs_modern.py`, 14ª suíte)**:
  `native/gpurar_codecs_modern_impl.h` e fontes vendorizados em
  `native/third_party/`: **Zstd 1.5.7** (`zstd/`, BSD-3-Clause + `PATENTS`,
  frame RFC 8878, níveis 1..19/0=3), **LZFSE/LZVN** da Apple (`lzfse/`,
  BSD-3-Clause, EOS validado; wrapper `gpurar_lzvn_decode.c` expõe
  `lzvn_decode_buffer`), **Density 0.14.2** (`density/`, BSD-3-Clause,
  níveis 1=Chameleon/2=Cheetah/3=Lion, 0=Cheetah), **Lizard 2.2.0**
  (`lizard/`, BSD-2-Clause; níveis 20..49 LIZv1/Huffman vendorizados,
  10..19 próprios preservados) e **LZHAM 1.0.1** (`lzham/`, domínio público;
  níveis 1..5 = FASTEST..UBER, 0=3; dicionário 1 MiB; build ANSI
  `LZHAM_ANSI_CPLUSPLUS=1` single-thread; dois ajustes mínimos de
  portabilidade: remoção de `#warning` para MSVC e `_msize` no MSVC).
  Registro IDs 17/24/25/26/27 implementados e Lizard 10..49 (`gpu=0`,
  CPU-only), mini-header/filtros/API C preservados;
  `THIRD_PARTY_NOTICES.md` atualizado. Robustez Density: validação de header
  antes do vendor, slack de 4 KiB na saída (ASan pegou overflow de 4 B na
  cauda do decoder 0.14.2) e verificação de roundtrip com fallback
  Lion→Cheetah→Chameleon (Lion do vendor não reconstruía o próprio stream em
  certos blocos grandes/mistos; corpo registra o algoritmo efetivo e
  mini-header o nível pedido). Testes: interface C/registry, roundtrip em
  vazio/1 B/8 B/repetitivo/texto/estruturado/aleatório/BCJ, níveis,
  filtros delta/bcj/shuffle, `max_out` menor, 9 truncamentos por codec,
  corrupções estruturais, regressão do fallback Lion, Zstd nos dois sentidos
  com `zstandard` Python (opcional; localmente presente) e CLI `.gpurar`/
  `codec`/JSON/progresso/erros; `fuzz_target.cpp` ampliado para 20 codecs
  (Ondas 0+1+2, incluindo LZHAM e seeds Lizard nível 35) e rodado com ASan
  ok. Também validados Lizard 10..49 e LZHAM: níveis, filtros, truncamentos,
  `max_out`, corrupções (LZHAM truncado/byte extra → rejeitados via
  adler32/consumo; Lizard nível inválido) e roundtrip nos dois sentidos com
  DLL de referência completa do Lizard 2.2.0 (níveis 10..49, localmente).
  Benchmark (4 MiB misto, CLI, CPU, chunk 1 MiB, mediana de 7;
  `docs/resultados.md`): Zstd 1/3/19 202,7/173,1, 191,5/173,6 e
  68,7/175,0 MiB/s (razão 13,58×), LZFSE 107,5/170,1 (13,34×), LZVN
  102,4/173,1 (12,33×), Density Chameleon 151,3/165,8 (1,77×), Cheetah
  162,5/160,8 (6,84×), Lion 125,9/142,8 (9,10×, com fallback Cheetah em 1
  dos 4 chunks e verificação incluída no tempo); complemento no mesmo
  dataset: LZHAM 1/3/5 11,8/161,1, 11,5/159,0 e 11,5/160,1 MiB/s (13,46×;
  compressão lenta single-thread, descompressão ~160 MiB/s), Lizard nv17
  186,1/154,6 (13,33×), nv20 208,3/178,7 (13,55×), nv29 82,1/179,9
  (13,55×), nv30 209,6/177,4 (13,52×), nv35 130,1/178,9 (13,55×) e nv49
  85,2/179,7 (13,54×). Limitações assumidas: codecs modernos CPU-only;
  LZHAM ANSI single-thread com dicionário 1 MiB/table rate fixos; verificação
  de roundtrip encarece a compressão Density (~20-40%); release local não
  regenerada; Python CLI/daemon/GUI ainda não expõem os codecs novos
  (Onda 5).
- **Onda 3 (concluída em 2026-12-21: Brotli, LZMA, LZMA2/xz, bzip2, PPMd e
  ZPAQ; `tests/test_codecs_alto.py`, 15ª suíte)**: `native/gpurar_codecs_alto_impl.h`
  + fontes vendorizados em `native/third_party/`: **Brotli 1.1.0** (`brotli/`,
  MIT), **LZMA SDK/7-Zip 24.09** (`lzma/`, domínio público: LzmaEnc/LzmaDec/
  Lzma2Enc/Lzma2Dec/LzFind/Ppmd8*/7zCrc*/XzCrc64*/Sha256*/CpuArch, compilado
  com `Z7_ST`), **bzip2 1.0.8** (`bzip2/`, BSD-like; `huffman.c`→
  `bz_huffman.c` para evitar colisão de `.obj`) e **libzpaq 7.15** (`zpaq/`,
  Unlicense/domínio público + divsufsort MIT; `NOJIT`). Registro IDs 18
  brotli (1..11/0=6), 19 lzma (LZMA-alone 13 B, 1..9/0=6), 20 lzma2 (LZMA2 +
  container `.xz` próprio de 1 bloco/chunk, CRC64 no encode; checks None/
  CRC32/CRC64/SHA256 no decode; 1..9/0=6), 21 bzip2 (1..9/0=9), 22 ppmd
  (var.I/Ppmd8 com header interno de 3 B; 1..5/0=3) e 23 zpaq (bloco nível 2
  libzpaq; 1..5/0=3), todos `gpu=0` (CPU-only), com filtros/API C preservados.
  Robustez: Brotli streaming rejeita truncado/extra; bzip2 streaming valida
  `BZ_STREAM_END`/`avail_in==0`/sentinela; LZMA valida props/dict (<=64 MiB)/
  tamanho/consumo; xz valida CRC/padding/index/footer/checks/tamanho, aceita
  multi-bloco e filtros internos Delta/BCJ x86 (com start offset) antes do
  LZMA2 via `Bra.c`/`Bra86.c`/`Delta.c`/`XzCrc64..`, rejeitando outros; PPMd
  valida header/fim/consumo/memória (<=64 MiB); ZPAQ captura `error()` como
  exceção, limita memória declarada (512 MiB), valida tamanho/SHA1 e a
  assinatura de 13 B de cada bloco (Reader próprio + posição lógica),
  rejeitando lixo/bytes extras e aceitando blocos concatenados. Testes:
  roundtrip/formato em todas as amostras, níveis/rejeições, filtros, `max_out`,
  11 truncamentos por codec, corrupções (LZMA/brotli/bzip2/PPMd/ZPAQ/xz), byte
  extra rejeitado nos 6 codecs (inclusive ZPAQ e streams das referências),
  xz multi-bloco e filtros Delta/BCJ x86 (+start offset 16) e rejeição de ARM,
  ZPAQ multi-bloco (inclusive corpo >64 KiB), interop nos dois sentidos em todas as amostras com
  `lzma`/`bz2` da stdlib (xz com checks None/CRC32/CRC64/SHA256) e `brotli`
  opcional (localmente presente), CLI `.gpurar`/`codec`/JSON/progresso/erros;
  `fuzz_target.cpp` ampliado para 26 codecs (Ondas 0+1+2+3) e rodado com ASan
  ok. Benchmark (mesmo dataset 4 MiB misto, CLI, CPU, chunk 1 MiB, mediana de
  7; `docs/resultados.md`): brotli nv6 140,5/144,4 (razao 13,60x); brotli nv11
  6,5/145,3 (razao 13,60x); lzma nv6 38,0/115,5 (razao 13,38x); lzma2 nv6
  38,1/147,8 (razao 13,53x); bzip2 nv9 6,7/79,3 (razao 13,25x); ppmd nv3
  37,7/34,0 (razao 13,11x); zpaq nv3 17,0/13,9 (razao 13,50x). Limitações:
  CPU-only; xz encoder emite 1 bloco LZMA2 puro por chunk com CRC64 (decoder
  lê Delta/BCJ x86, encoder não emite filtros internos do xz; filtros do
  projeto vêm do core); PPMd var.I com header próprio; ZPAQ em interpretador
  `NOJIT`; Python CLI/daemon/GUI ainda não expõem os codecs novos (Onda 5);
  release local não regenerada.
- **Onda 4 (concluída em 2026-12-21: formatos legados e contêineres;
  `tests/test_formatos.py`, 16ª suíte)**: vendorizado `lhasa 0.4.0`
  (`native/third_party/lhasa/`, ISC) para o decoder do codec **28 lzh**
  (`-lh0-..-lh7-`, `-lhx-`, `-lk7-`, `-lz4-`, `-lz5-`, `-lzs-`,
  `-pm0-..-pm2-`); encoder próprio `-lh5-` (LZ77 16 KiB + Huffman por bloco)
  com fallback `-lh0-`, arquivo LHA level 0 de um arquivo (`dados`, CRC16,
  terminador NUL). Novo `native/gpurar_container_api.h` + implementação em
  `native/gpurar_codecs_onda4_impl.h`: contêineres standalone IDs 1..11 (gzip,
  bzip2, xz, lzma, zstd, brotli, lz4 frame, lzfse, .Z, zpaq, lzh) com
  detecção por magic, `container_comprimir/descomprimir` e `max_out`;
  `.Z`/LZW compress próprio (9..16 bits, block/non-block no decode), wrapper
  gzip RFC 1952 (CRC32/ISIZE/FHCRC, flags e membros concatenados), bzip2/gzip/
  Zstd com streams concatenados e xz multi-bloco (um stream). LZH valida
  cabeçalho/CRC16/tamanho, exige arquivo regular único e rejeita extras
  não-padding (aceita NUL/0x1A do PMarc). ZIP leitura métodos 12 (bzip2), 14
  (LZMA) e 93 (Zstd) em `gpurar/zipmod.py` (`ler_zip`/`ler_zip_gpu`, com
  fallback nativo do codec 17) e na CLI Rust `unzip`. CLI Rust ganhou
  `container <compress|decompress>` (`--formato auto|nome`), `tar`/`untar`
  ustar com codecs e extração segura (sem traversal/symlink/PAX/GNU longname;
  valida checksum/blocos finais e `--limite-mib`). Testes: LZH contra 8
  fixtures históricas do lhasa (CRC32/tamanho), `.Z` contra encoder Python de
  referência e `gzip -dc`, contêineres contra gzip/bz2/lzma/xz/zstandard/
  brotli/lz4 Python (opcionais), ZIP 12/14/93 no Python e Rust, tar/untar +
  tarfile Python + casos maliciosos/limites, CLI JSON/erros e `.gpurar`/
  `codec` lzh. `fuzz_target.cpp` ampliado para 27 codecs + 11 contêineres.
  Limitações: CPU-only; `.Z` sem checksum; encoder LZH só LH5/LH0 de arquivo
  único; xz standalone um stream (multi-bloco; encode 1 bloco LZMA2/chunk
  CRC64); LZFSE/Zstd sem checksum externo podem não detectar alterações que
  formem stream válido; tar não preserva uid/gid/permissões/mtime na extração;
  CAB/7z não entregues (LZX/MS-XCA Faixa B fora; 7z adiado); Python
  CLI/daemon/GUI ainda não expõem os codecs/contêineres novos (Onda 5);
  release local não regenerada.
- **Onda 5 (concluída em 2026-12-21: produto e hardening;
  `tests/test_produto.py`, 17ª suíte)**: `gpurar/codecs.py` (wrapper ctypes do
  catálogo/API C para codecs/frames/contêineres, `.gpurar` nativo, perfis
  `rapido`=LZ4/3/0, `equilibrado`=Zstd/17/3, `maximo`=LZMA2/20/9, validação e
  `info_gpurar`), `gpurar_core_cancelar`/`gpurar_cuda_cancelar` + flag atômica
  entre chunks para cancelamento cooperativo nativo. CLI Python ganhou
  `codecs`, `codec`, `container`, opções `--algoritmo/--nivel/--filtro/
  --perfil/--motor`, `--limite-mib` em decompress/inflate/unzip, progresso em
  zip/unzip e relatório `codec/nivel/filtro/perfil`; daemon ganhou os mesmos
  comandos/parâmetros e cancelamento nativo; GUI Tk ganhou seletores de
  perfil/algoritmo/nível/filtro/limite e histórico com codec; GUI Tauri
  remapeou perfis (LZ4/Zstd/LZMA2), ampliou o seletor de códigos (1..30) e
  adicionou nível/filtro; CLI Rust ganhou `compress --perfil` com overrides.
  Empacotamento validado: wheel 3.128.673 B e sdist 5.102.576 B (MANIFEST com
  headers/C/vendorizados), release local regenerada. Benchmark comparativo
  in-process (4 MiB, mediana de 7) contra `gzip`/`bz2`/`lzma`/`zstandard`/
  `brotli`/`lz4.frame` em `docs/resultados.md`. Limitações: codecs novos
  CPU-only no wrapper; perfis fixos; CAB/7z adiados; kernels CUDA modernos
  pendentes de decisão futura.
- **Backlog de hardening (concluído em 2026-12-21;
  `tests/test_hardening.py`, 18ª suíte)**: paridade Python do `tar`/`untar`
  ustar da CLI Rust via `gpurar/tarmod.py` (`escrever_tar`,
  `extrair_tar_seguro`, `pasta_untar_padrao`) e subcomandos `tar`/`untar` na
  CLI Python, daemon JSON-RPC e GUI Tk; escrita ustar com checksum e dois
  blocos finais; extração segura rejeita traversal, caminhos absolutos,
  symlink/hardlink/dispositivo/PAX/GNU longname, checksum inválido,
  truncamento e lixo após o trailer, aplicando `--limite-mib`; formatos
  tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse com `auto` por extensão/magic e
  progresso JSON. `native/fuzz_target.cpp` passou a gerar sementes válidas dos
  11 contêineres standalone e mutações/truncamentos delas no ASan/libFuzzer.
  CI (`ci.yml`/`cuda.yml`) passou a rodar `test_hardening.py`; **18 suítes
  Python verdes**.
- **Onda CUDA moderna 1 — LZVN (25) em lote (concluída em 2026-12-21)**:
  `native/gpurar_cuda.cu` ganhou `dev_parse_lzvn_tokens` (parser LZVN com
  semântica do vendor: `sml_l`/`lrg_l`, `sml_d`/`med_d`/`lrg_d`/`pre_d`,
  `sml_m`/`lrg_m`, `nop`, EOS de 8 bytes exato, distância anterior e
  validação de limites) reutilizando `k_fill_lz_parents`/`k_jump_lz`/
  `k_gather_lz` (saída byte-idêntica); compressão em lote usa o matcher LZ77
  CUDA (`min_len=4`, `max_len=258`, janela 65535, cadeia 64) e o emissor
  `codec_lzvn_body_from_matches` (literais embutidos, `sml_d`/`lrg_d`,
  `pre_d`/`sml_m`/`lrg_m`, EOS). Otimizações do lote: descompressão com
  pointer jumping de 4 passos (4^r), buffers de dispositivo persistentes e
  grupos de até 256 chunks; compressão de chunks <=64 KiB por
  `k_encode_lzvn_chunks` (1 thread/bloco, hash de 8192 buckets `uint16_t`
  em shared memory, matches 4..258, janela 65535) numa chamada, e chunks
  maiores pelo pipeline LZ77+CUB. Hooks em `gpurar_core.cpp`, CLI Rust
  `suporta_gpu_lz` e registro `gpu=1` no ID 25; `gpurar/codecs.py` passou a
  aliasar símbolos `gpurar_cuda_*` para `gpurar_core_*` corrigindo
  `usar_cuda=True`. Benchmark in-process (4 MiB misto, mediana de 7, API C):
  compressão GPU 235-240/158/150-154 MiB/s e CPU 139-141/147/146-147 (chunks
  32 KiB/64 KiB/1 MiB); descompressão GPU 282-290/281-286/259-267 e CPU
  328-341/327-341/331; stream GPU ~5-9% maior em chunks pequenos (matcher
  hash) e ~0,2-0,3% em 1 MiB; compressão GPU supera o CPU, descompressão
  fica ~10-20% atrás. Testes CUDA em `test_codecs_modern.py` (32/64/128 KiB),
  wrapper em `test_produto.py`; demais codecs modernos
  (Zstd/Brotli/LZMA/LZHAM/PPMd/ZPAQ/Density) seguem CPU-only por serem
  sequenciais em range/entropia/modelo/estado.
- **Onda CUDA moderna 2 — filtros e CRC em GPU (concluída em 2026-12-21)**:
  kernels em `native/gpurar_cuda.cu` para delta (CUB `InclusiveSum<uint8_t>`
  no decode), shuffle4 (tiles em shared memory) e BCJ x86 (compactação de
  candidatos E8/E9 com CUB scan + seleção gulosa no host + kernel de
  transformação), além de CRC32 (zlib) e CRC64 (CRC-64/XZ) paralelos por
  segmentos de 512 B com combinação GF(2) (matriz fixa + combine na cauda).
  API C `gpurar_cuda_filtro_gpu`/`gpurar_cuda_crc32_gpu`/
  `gpurar_cuda_crc64_gpu`; hooks por `GPURAR_CUDA_BUILD` em
  `codec_aplicar_filtro_otimizado`/`reverter` (codecs modernos, >=256 KiB),
  `gpurar_xz_digest` (CRC32/CRC64 >=256 KiB) e `crc32_buf` (CRC32 >=256 KiB,
  chunks `.gpurar` grandes/API `crc32`). SHA-256 fica no CPU (sequencial).
  Benchmark 4 MiB: delta 1474→1585 MiB/s, BCJ 1325→1558, shuffle 1995→1618
  (CPU mais rápido em buffer host); CRC32 541→2500-4630 MiB/s (4,5-8,6x),
  CRC64 548→2926 (5,3x); `.gpurar` LZVN chunk 1 MiB descomprime a
  405-413 MiB/s com CRC32 GPU (CPU 311 na mesma rodada). Testes novos em
  `test_codecs_modern.py` (filtros + CRC32/CRC64 vs referências) e
  `test_produto.py` (wrapper CUDA com Zstd filtros, xz CRC64/LZMA2 + stdlib
  `lzma`, xz+BCJ, `.gpurar` 1 MiB); 18 suítes verdes. Limitações: filtros
  em host limitados por H2D/D2H (só com CUDA opt-in); BCJ cai no CPU acima
  de ~12,5% de candidatos; entradas >2 GiB (filtro) / >4 GiB (CRC) caem no
  CPU.
- **Onda CUDA moderna 3 — fusão de filtros e CRC no lote LZ (concluída em
  2026-12-21)**: compressão LZVN <=64 KiB aplica o filtro no dispositivo
  (`filtro_aplicar_chunks_dev`, delta por kernel com reset por chunk, BCJ
  ciente de fronteiras e shuffle por chunk) e codifica direto do buffer
  filtrado, sem H2D/D2H extra; descompressão de todos os codecs LZ em lote
  reverte o filtro no dispositivo antes do D2H (delta uniforme com
  `cub::DeviceScan::InclusiveSum` + correção por job; BCJ layout batch com
  offsets/tamanhos no dispositivo; shuffle/misto por job). CRC32 de todos os
  chunks em lote via `crc32_chunks_gpu_host`/`k_crc32_segs_desc` (um H2D,
  um kernel, um D2H, combinação GF2 por chunk) na compressão e na
  verificação da descompressão. Benchmark 4 MiB: dataset padrão 32 KiB GPU
  324 MiB/s comp e 461-502 decomp (CPU 112/305); dataset filtrado 32 KiB GPU
  280-372 comp e 332-460 decomp (CPU 86-126/251-317); em 1 MiB filtrado a
  descompressão GPU ficou 196-239 MiB/s contra 255-322 do CPU (parser/
  pointer jumping domina). Testes atualizados em `test_codecs_modern.py`
  (filtros fundidos + CPU->GPU revert), `test_codecs_lz.py` e
  `test_produto.py`; 18 suítes verdes. Limitações: fusão de filtro na
  compressão só LZVN <=64 KiB; shuffle/misto na descompressão usa kernel
  por job; BCJ cai no CPU com >~12,5% de E8/E9; SHA-256 segue CPU.
- **Onda CUDA moderna 4 — fusão de filtro na compressão de todos os codecs
  LZ em lote (concluída em 2026-12-21)**: `gpurar_compress_cpp` entrega
  entrada original + filtro ao lote CUDA para LZ4/Snappy/LZF/LZFX/LZVN;
  `filtro_aplicar_chunks_dev` filtra por chunk no dispositivo e
  `gpurar_lz77_greedy_dev` (lz77_native.cu) casa sobre o buffer de
  dispositivo sem H2D por chunk; os bytes filtrados voltam em uma única
  cópia D2H para montar literais/stream (LZVN <=64 KiB codifica direto no
  dispositivo, sem cópia). Testes novos em `test_codecs_lz.py` (12 casos
  LZ4/Snappy/LZF/LZFX x delta/BCJ/shuffle com validação por referência
  Python). Benchmark 4 MiB filtrado chunk 32 KiB (CPU x GPU): esses quatro
  codecs ficam ~5-8x mais lentos na GPU (matcher LZ77+CUB por chunk domina;
  fusão removeu o filtro host), enquanto LZVN <=64 KiB fica 3-4x mais rápido
  (259-347 MiB/s contra 70-91). 18 suítes verdes.
- **Onda CUDA moderna 5 — matcher/encoder sequencial em GPU para
  LZ4/Snappy/LZF/LZFX <=64 KiB (concluída em 2026-12-21)**:
  `k_encode_lz_chunks<ALG>` substitui o pipeline CUB por um encoder
  sequencial por chunk no dispositivo (1 thread/bloco, hash 8192 buckets
  `uint16_t` em shared, hash4, matches >=4) com emissores LZ4 block, Snappy
  block e LZF/LZFX completos, mantendo filtros fundidos e cópia única de
  saída. Em 32 KiB a compressão GPU superou o CPU nos quatro codecs (lz4
  326-350, snappy 305-331, lzf 351-390, lzfx 304-391 vs CPU 184-304 MiB/s;
  lzvn 274-354 vs 107-124); em 64 KiB LZF/LZFX/LZVN seguem rápidos e
  LZ4/Snappy ficam ~1,2-1,5x atrás; chunks >64 KiB continuam no CUB.
  Streams ~3-10% maiores que o CPU (Snappy ~igual). 18 suítes verdes.
- **Onda CUDA moderna 6 — otimização de 64 KiB e razão do encoder
  sequencial (concluída em 2026-12-21)**: `k_encode_lz_chunks_split`
  (2 threads/bloco, 8192 buckets por metade) para Snappy/LZF/LZFX >32 KiB;
  metades concatenadas no host (Snappy com varint único) por os tags serem
  auto-delimitados; LZ4 em 64 KiB segue 1 thread com tabela de 16384
  buckets; LZF/LZFX com hash3/matches >=3. Em 64 KiB: snappy 246-262 MiB/s
  (CPU 232-288), lzf 236-277 (CPU 171-199), lzfx 252-295 (CPU 174-207),
  lzvn 182-198 (CPU 86-111), lz4 184-188 (CPU 186-235). Em 32 KiB GPU
  segue 1,1-3,8x à frente. Testes de `test_codecs_lz.py` cobrem 32 e
  64 KiB x 4 codecs x 4 filtros (32 casos); 18 suítes verdes.
- **Onda CUDA moderna 7 — razão do encoder sequencial GPU (concluída em
  2026-12-21)**: atualização da tabela hash dentro dos matches (passo 4)
  em LZ4/Snappy/LZF/LZFX/LZVN; fim do limite de 258 bytes em LZ4 e LZVN
  (matches longos em token único); LZVN com 16384 buckets em 64 KiB.
  Streams GPU vs CPU (~4 MiB, none/delta): lz4 -4,4%/-3,2% (32 KiB) e
  -4,1%/-2,0% (64 KiB); snappy -2,0%/-1,0% e 0,0%/+1,7%; lzf/lzfx
  -3,0%/-2,9% e -0,9%/-2,3%; lzvn +0,1%/+2,9% e +0,1%/+3,1%. Em 32 KiB
  GPU 1,2-3,2x à frente; em 64 KiB LZF/LZFX/LZVN ~1,5-2x à frente e
  LZ4/Snappy ~1,2-1,5x atrás. Testes de filtros LZVN em 32/64 KiB em
  `test_codecs_modern.py`; 18 suítes verdes.
- **Onda CUDA moderna 8 — velocidade em 64 KiB (concluída em 2026-12-21)**:
  LZ4 64 KiB com split em 2 warps, tabela da 2ª metade pré-preenchida em
  paralelo (`atomicMax` em 4096 buckets) e merge no host (prefixo de A +
  token combinado + resto de B); Snappy/LZF/LZFX com metades em warps
  distintos (threads 0 e 32). 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/shuffle):
  lz4 270->277 / 225->295 / 229->247; snappy 326->282 / 259->281 /
  277->301; lzf 230->362 / 196->311 / 190->289; lzfx 212->313 / 202->290 /
  198->291; lzvn 115->191 / 111->186 / 114->181. Streams 64 KiB (none/delta)
  vs CPU: lz4 -3,6%/-1,6%, snappy 0,0%/+1,7%, lzf/lzfx -0,9%/-2,3%, lzvn
  +0,1%/+3,1%. 19 casos de borda do LZ4 split em `test_codecs_lz.py`;
  18 suítes verdes.
- **Onda CUDA moderna 9 — velocidade do LZVN 64 KiB (concluída em
  2026-12-21)**: LZVN 64 KiB com split em 2 warps (threads 0 e 32), tabelas
  de 4096 buckets por metade e tabela da 2ª metade pré-preenchida em
  paralelo com as últimas posições da 1ª (`atomicMax` em `uint32`); host
  concatena stream de A sem EOS de 8 bytes + stream de B (válido porque
  literais não usam `d_prev` e o 1º match explícito de B o sobrescreve).
  Velocidade 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/shuffle): lzvn 132->281 /
  100->282 / 112->255 (subiu de ~181-191; 2,1-2,8x o CPU). Tamanhos 64 KiB
  (none/delta) vs CPU: lzvn +0,6%/+3,7%. 16 casos de borda (1..131073 B) e
  filtros em `test_codecs_modern.py`; 18 suítes verdes.
- **Onda CUDA moderna 10 — descompressão em lote (concluída em 2026-12-21)**:
  tokenização no host em paralelo (até 8 threads) para grupos <=32 chunks,
  reutilizando `dev_parse_*` como `__host__ __device__` + upload assíncrono
  de tokens; índice de tokens por bucket de 64 B no `k_fill_lz_parents`;
  `k_jump_lz` salta raízes; reversão shuffle4 em lote num único launch
  (`k_filtro_shuffle4_dec_jobs`); D2H direto por job em grupos pequenos.
  Benchmark intercalado old -> new (4 MiB, 5 codecs x 4 filtros): 32 KiB
  429->462 MiB/s (+8%), 64 KiB 392->412 (+5%), 1 MiB 256->411 (+61%).
  Destaques 1 MiB: lz4 none 360->452, lz4 shuffle 263->423, snappy shuffle
  237->444, lzf shuffle 191->409, lzfx shuffle 186->392, lzvn none 257->411.
  18 suítes verdes.
- **Produto Python — codecs modernos/contêineres no CLI/daemon/GUI Tk
  (concluída em 2026-12-21)**: `codec`/`container` da CLI Python com
  `--device/--motor` (`auto`/`cpu`/`cuda`, `usar_cuda` no wrapper, resultado
  com `device`/`motor`); GUI Tk com operações Comprimir/Descomprimir (codec)
  payload/frame e Comprimir/Descomprimir (contêiner), seletor Formato
  contêiner/TAR (auto/tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse/z/zpaq/
  lzh), checkbox Frame LZ4/Snappy, algoritmos do catálogo, propagação de
  formato/nível/limite/device para codec/container/tar/untar e sugestões de
  extensão/log. Testes novos em `test_produto.py`; 18 suítes verdes.
- **Desktop Tauri — codecs modernos, contêineres e TAR (concluída em
  2026-12-21)**: `jobs.rs` ganhou operações `codec_compress/decompress`
  (payload/frame LZ4/Snappy, algoritmo/nível/filtro/limite),
  `container_compress/decompress` (`--formato`) e `tar`/`untar`
  (`--formato`, `--nivel`, `--limite-mib`) com validações de
  formato/frame/algoritmo; o frontend ganhou essas operações no modo de
  adição/agrupamento TAR, lista completa de algoritmos (inclui LZFX 9, LZRW
  15, LZP 16, LZVN 25, Huffman 29), seletor de formato contêiner/TAR,
  checkbox de frame, sugestão de extensão por operação/formato,
  reconhecimento automático por extensão e log com formato/motor.
  `cargo test --release` 3 ok (incluindo roundtrip real via CLI para codec,
  container e tar/untar), `node --check` ok e release local regenerada.
- **Assinatura Authenticode e instaladores Windows (concluída em
  2026-12-21)**: release regenerada sem pular Tauri/Inno, gerando Tauri
  NSIS (2,57 MB), Tauri MSI/WiX (4,27 MB) e Inno Setup 7.1.1 (4,38 MB) além
  de wheel/ZIPs/CHANGELOG/SHA256SUMS. Pipeline `tools/assinar_windows.ps1`
  validado com `tools/testar_assinatura.ps1` em cópias de NSIS, MSI, Inno e
  `gpurar-desktop.exe` usando certificado self-signed temporário (signtool
  SHA256+timestamp, verificação por `Get-AuthenticodeSignature`, remoção do
  certificado). Sem certificado de CA no ambiente a release sai sem
  assinatura; com `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD` o passo
  [6/7] de `tools/gerar_release.ps1` assina os `.exe`/`.msi`.
- **CAB (MS-CAB) NONE/MSZIP — leitura (concluída em 2026-12-21)**: `uncab`
  (Python `gpurar/cab.py` + Rust CLI) extrai cabinets NONE/MSZIP, rejeita
  Quantum/LZX/multi-volume com erro claro, valida assinatura/versão/offsets/
  tamanhos/nomes seguros e aplica `--limite-mib`. GUI Tk + desktop Tauri
  mapeiam "Extrair CAB". `tests/test_cab.py` cobre roundtrip, reserve, erros,
  `ops.op_uncab` e CLIs Python/Rust.
- **Leitor 7z faseado (2026-12-22, fase 1/2)**: `native/un7z.c` + arquivos LZMA SDK
  24.09 (domínio público) vendorizados (`7zDec/7zArcIn/7zAlloc/7zBuf/7zStream/7zFile/Bcj2/Ppmd7*`)
  para listagem/extração segura (`--limite-mib`, rejeita traversal). Wrapper
  `gpurar/sevenzip.py`, `ops.op_un7z`, CLI Python `un7z`, GUI Tk e desktop
  (Tauri/JS/HTML) com opção "Extrair 7z". Suporte fase 1: Copy/LZMA/LZMA2/BCJ/
  Delta/PPMd7; 7z criptografado/codec não suportado rejeitado com erro claro.
  `tools/build_un7z.ps1`; teste `tests/test_7z.py` (fixture embutida + rejeição
  de criptografado). Sem integração no core DLL nesta fase.
- **Experimento neural sem perda (NEUR1, 2026-12-21, brincadeira de pesquisa)**:
  `gpurar/neural.py` + CLI `neural` + `tests/test_neural.py` (commit `7f6a59e`).
  Preditor MLP 2 camadas (emb 24, hidden 64, ctx 16, residual+LayerNorm) +
  Adam manual online por byte + range coder 32-bit (E1/E2/E3), determinístico.
  Duas variantes no header (VER4): neural puro (`mix=False`, default) e mixer
  adaptativo ordem-0/1/2 (`--mix`). Roundtrip bit a bit ok. Medições rápidas
  (2 KB, CPU): texto repetitivo 9,95x, log 6,78x, JSON com mix 11,05x, código
  3,83x, aleatório 0,89x (expande, esperado); zlib segue muito melhor em
  ratio/velocidade (referência ~33x no texto). Limites: ~0,2-0,5 KB/s em
  Python, sem integração no `.gpurar`/core nativo.
  **Roadmap do experimento**: (1) núcleo C++/Rust com probabilidades em ponto
  fixo e determinismo cross-platform; (2) mixer com pesos aprendidos (estilo
  context mixing/PAQ) + especialistas (ordem-n/hash/match); (3) quantização
  int8/float16 controlada; (4) integração como codec experimental do `.gpurar`
  (header de modelo/versão) atrás de rANS; (5) pré-treino pequeno + adaptação
  online (LoRA/deltas compactos) para texto/código; (6) só avaliar GPU quando o
  modelo/lote justificar.
- **Escopo**: incorporar todos os algoritmos/formatos de compressão sem perdas
  não proprietários ou com patentes expiradas, em três faixas: **A** (domínio
  público, patente expirada ou licença permissiva: LZ77/LZ78/LZSS, LZW
  expirado em 2003-2004, LZRW, LZP, LZJB, LZ4, Snappy, LZF, FastLZ, LZAV,
  LZFX, Lizard/LZ5, Density, Zstd com patent grant, Brotli MIT, LZMA/LZMA2 em
  domínio público, bzip2/BWT, LZFSE/LZVN, PPMd, ZPAQ/PAQ, LZHAM, ANS/rANS/tANS/
  FSE, Huffman/range/aritmético, LZH/LHA, filtros BCJ/delta, contêiner 7z),
  **B** (decisão explícita: LZO clean-room, LZX/MSZIP/MS-XCA (XPRESS/LZNT1)
  decoders legados, contêineres lzop/lzip) e **C** (excluídos: RAR/RAR5, ACE,
  UHARC, Deflate64, LZS/Stac e qualquer patente ativa).
- **Arquitetura**: preservar alg1/alg2 byte-idênticos; tabela de IDs `alg` 0–255
  (0 stored, 1/2 atuais, 3+ codecs novos, 32–47 legado opcional, 128+ privado);
  `native/gpurar_codec_api.h` + módulo `gpurar_codecs` sob demanda (núcleo
  leve); mini-header de parâmetros por chunk; streams/frames independentes por
  chunk para `workers>1`/GPU; CLI Rust/Python/daemon/GUI com `--algoritmo`,
  `codecs` e perfis rápido/equilibrado/máximo; limites anti-bomba e fuzz/ASan
  obrigatórios por decoder.
- **Ondas**: 0 fundação (RLE, LZSS, LZRW, LZP, LZW/LZC, Huffman/range, filtros);
  1 LZ rápidos (LZ4, Snappy, LZF, FastLZ, LZAV, LZJB, LZFX, Lizard, LZO);
  2 modernos/entropia (FSE/tANS/rANS, Zstd, LZFSE/LZVN, LZHAM, Density);
  3 alto razão (LZMA/LZMA2 + xz, bzip2, Brotli, PPMd, ZPAQ/PAQ);
  4 legado/contêineres (`.Z`, LZH, CAB/MS-XCA opcional, 7z, tar + codecs,
  detecção por magic); 5 produto/hardening (CLI/GUI, benchmarks, fuzz, release).
  Esforço total estimado ~20–40 semanas de um desenvolvedor; gates por onda e
  CPU primeiro (GPU opcional e byte-idêntica).
- **Decisões tomadas (2026-12-20)**: Onda 0 primeiro; estratégia híbrida
  (próprio nos simples/GPU + referência permissiva vendorizada nos complexos);
  somente Faixa A por enquanto (LZO clean-room e decoders LZX/MS-XCA ficam fora;
  contêineres legados só serão reavaliados na Onda 4). Próximo passo: Onda 1
  (LZ rápidos: LZ4, Snappy, LZF, FastLZ, LZAV, LZJB, LZFX, Lizard).

## 6. Arquivos relacionados

- Núcleo Python/oráculo: `gpurar/arquivo.py`, `gpurar/deflate.py`,
  `gpurar/kernels.py`, `gpurar/lz77.py`, `gpurar/lz77_cpu.py`,
  `gpurar/pack.py`, `gpurar/inflate.py`, `gpurar/zipmod.py`, `gpurar/tarmod.py`;
  CLI Python: `gpurar/cli.py`; operações: `gpurar/ops.py`; catálogo nativo Python: `gpurar/codecs.py`; daemon/cliente:
  `gpurar/daemon.py`, `gpurar/daemon_client.py`; GUI tkinter: `gpurar/gui.py`;
  libs portáteis: `gpurar/_libpath.py`.
- Núcleo nativo sem torch: `native/gpurar_core.cpp` (`.gpurar` + Deflate/ZIP
  + APIs de progresso/limite), `native/gpurar_codec_api.h` e
  `native/gpurar_codecs_impl.h` (registro/API e codecs da Onda 0),
  `native/gpurar_codecs_lz_impl.h` (codecs/frames da Onda 1),
  `native/gpurar_codecs_modern_impl.h` (codecs da Onda 2: Zstd, LZFSE,
  LZVN, Density e wrappers/validações),
  `native/third_party/lzav.h` (LZAV v7.2 MIT vendorizado),
  `native/third_party/zstd/` (Zstd 1.5.7 BSD-3 + PATENTS vendorizado),
  `native/third_party/lzfse/` (LZFSE/LZVN Apple BSD-3 vendorizado +
  `gpurar_lzvn_decode.c`),
  `native/third_party/density/` (Density 0.14.2 BSD-3 vendorizado),
  `native/third_party/lizard/` (Lizard 2.2.0 BSD-2 vendorizado: níveis
  20..49 LIZv1/Huffman; `entropy/` incluído),
  `native/third_party/lzham/` (LZHAM 1.0.1 domínio público vendorizado:
  `include/`, `lzhamcomp/`, `lzhamdecomp/`, `lzhamlib/`),
  `native/gpurar_codecs_alto_impl.h` (codecs da Onda 3: Brotli, LZMA,
  LZMA2/xz, bzip2, PPMd, ZPAQ e container xz/header PPMd próprios),
  `native/third_party/brotli/` (Brotli 1.1.0 MIT vendorizado),
  `native/third_party/bzip2/` (bzip2 1.0.8 BSD-like vendorizado),
  `native/third_party/lzma/` (LZMA SDK/7-Zip 24.09 domínio público vendorizado),
  `native/third_party/zpaq/` (libzpaq 7.15 Unlicense/domínio público vendorizado),
  `native/gpurar_container_api.h` e `native/gpurar_codecs_onda4_impl.h`
  (Onda 4: contêineres standalone, .Z, gzip e LZH/LHA), `native/third_party/lhasa/`
  (lhasa 0.4.0 ISC vendorizado),
  `native/gpurar_cuda.cu` (alg2 + Deflate/ZIP CUDA + DP paralelo),
  `native/lz77_native.cu`, `native/deflate_pack.cu`, `native/inflate_native.cu`,
  `native/lz77_cpu.cpp`, `native/fuzz_target.cpp` (alvo libFuzzer/ASan); CLI
  Rust: `native/cli_rust/src/main.rs` (`codecs`, `--algoritmo nome|id`,
  `--nivel`, `--filtro`, `--motor`, `--progresso`, `--limite-mib`,
  `--parsing/--podar/--iteracoes/--workers`, `container`, `tar`, `untar`,
  `--formato`, `--perfil`, leitura ZIP 12/14/93); `gpurar/codecs.py`,
  `gpurar/ops.py`, `gpurar/cli.py`, `gpurar/daemon.py`, `gpurar/gui.py` e
  `desktop/ui|src-tauri/src/jobs.rs` atualizados na Onda 5; `gpurar/tarmod.py`
  e `tar`/`untar` Python/daemon/GUI adicionados no backlog de hardening;
  `native/gpurar_cuda.cu` ganhou LZVN em lote (Onda CUDA moderna 1).
- Desktop Tauri v2: `desktop/` (`desktop/README.md`, `desktop/ui/`,
  `desktop/src-tauri/src/main.rs`, `jobs.rs`, `tauri.conf.json`, `icons/`).
- Build e distribuição: `tools/build_gpurar_core.ps1`,
  `tools/build_gpurar_cuda.ps1`, `tools/build_cli_rust.ps1|sh`,
  `tools/build_native_unix.sh`, `tools/build_desktop.ps1`,
  `tools/empacotar_windows.ps1`, `tools/gerar_release.ps1`,
  `tools/gerar_release_unix.sh`, `tools/compilar_instalador.ps1`,
  `tools/gpurar-desktop.iss`, `tools/gpurar.iss`,
  `tools/assinar_windows.ps1`, `tools/testar_assinatura.ps1`,
  `tools/build_fuzz_asan.ps1`, `tools/build_fuzz_asan.sh`, `setup.py`, `pyproject.toml`, `MANIFEST.in`.
- CI/workflows: `.github/workflows/ci.yml`, `release.yml`, `cuda.yml`,
  `fuzz.yml` (fuzz Python, ASan/libFuzzer e lint), `.github/actionlint.yaml`.
- Testes (18 suítes): `tests/test_roundtrip.py`, `test_arquivo.py`,
  `test_mtf_par.py`, `test_native.py`, `test_zip_deflate.py`, `test_cli.py`,
  `test_daemon.py`, `test_core_nativo.py`, `test_cuda_deflate.py`,
  `test_progresso_workers.py`, `test_fuzz_nativo.py`, `test_codecs.py`,
  `test_codecs_lz.py`, `test_codecs_modern.py`, `test_codecs_alto.py`,
  `test_formatos.py`, `test_produto.py`, `test_hardening.py`; fixtures LZH históricas em
  `tests/fixtures/lhasa/`; backend desktop: `cargo test --release --manifest-path desktop/src-tauri/Cargo.toml`.
- Catálogo/plano de codecs livres e de patentes expiradas (Fase 6):
  `docs/codecs-livres.md`; avisos de licenças: `THIRD_PARTY_NOTICES.md`.
- Resultados que embasam os números: `docs/resultados.md`,
  `results/*.txt|csv`; artefatos de release locais em `dist/release/v0.2.0/`
  (ignorados pelo git).
