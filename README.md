# gpu-rar

Compressão e descompressão de arquivos acelerada por GPU — protótipo para
comparação **CPU × GPU**.

O projeto implementa etapas clássicas de compressão com primitivas
vetorizadas (PyTorch), de forma que **o mesmo código roda na CPU e na GPU**,
sem diferenças de implementação que contaminem a comparação. Um harness de
benchmark mede tempo, throughput e razão de compressão, e ainda compara com
baselines nativos da CPU (zlib, brotli, zstd, lz4).

## Estrutura

```
gpurar/
  kernels.py     # etapas de compressão vetorizadas (device-agnostic)
  arquivo.py     # formato de arquivo .gpurar (chunks + CRC32 + streams)
  native.py      # wrapper ctypes do kernel CUDA nativo (rANS)
  deflate.py     # encoder Deflate padrão (RFC 1951, dinâmico+stored+lazy)
  zipmod.py      # contêiner ZIP: escrever (nosso Deflate) / ler / ler na GPU
  tarmod.py      # TAR ustar: criação e extração segura (paridade Python/Rust)
  codecs.py      # wrapper ctypes: catalogo/codecs/frames/containers/.gpurar nativo e perfis (Onda 5)
  inflate.py     # wrapper ctypes do inflate CUDA nativo (1 thread por stream)
  lz77.py        # wrapper ctypes do LZ77 guloso CUDA nativo
  lz77_cpu.py    # wrapper ctypes do LZ77 guloso nativo em CPU (C++)
  pack.py        # wrapper ctypes de tokens + bit-packing Deflate nativos
  data.py        # datasets sintéticos determinísticos
  baselines.py   # codecs nativos da CPU para referência
  bench.py       # harness de medição + geração de relatório
  ops.py         # operações de arquivo compartilhadas (CLI + daemon + GUI)
  daemon.py      # daemon local JSON-RPC em NDJSON (TCP 127.0.0.1 ou --stdio)
  daemon_client.py # cliente do daemon (descoberta, ping, executar, cancelar)
  cli.py         # CLI: compress/decompress/deflate/inflate/zip/unzip/bench/gui/daemon
  gui.py         # GUI tkinter com fila de arquivos/ZIP consumindo o daemon
  _libpath.py    # resolve native/*.{dll,so,dylib} por plataforma (env/repo/pacote)
pyproject.toml     # empacotamento (pip install . / wheel) e entry point `gpurar`
setup.py           # build customizado: inclui as DLLs/so/dylib no wheel
MANIFEST.in        # fontes nativas/requirements no sdist
requirements.txt   # dependências Python (torch, numpy, brotli)
native/
  rans_native.cu     # kernel CUDA nativo do rANS (nvcc) + API C
  inflate_native.cu  # inflate Deflate/RFC1951 em CUDA (1 thread por stream)
  lz77_native.cu     # LZ77 guloso + fronteira de Pareto (para o DP) em CUDA
  lz77_cpu.cpp       # LZ77 guloso + DP de parsing otimo em CPU (C++/MSVC)
  fuzz_target.cpp    # alvo libFuzzer/ASan dos decoders .gpurar, Deflate e codecs da Onda 0
  deflate_pack.cu    # tokens (varredura+histogramas) e bit-packing (CUB+atomicOr)
  gpurar_codec_api.h # API/IDs dos codecs da Fase 6 e layout do mini-header (16 B)
  gpurar_codecs_impl.h # codecs livres da Onda 0 (RLE/LZSS/LZW/LZRW/LZP/Huffman/Deflate) + filtros
  gpurar_codecs_lz_impl.h # codecs/frames da Onda 1 (LZ4, Snappy, LZF, FastLZ, LZAV, LZJB, LZFX, Lizard 10..19)
  gpurar_codecs_modern_impl.h # codecs da Onda 2 (Zstd, LZFSE, LZVN, Density, LZHAM) e wrappers/validacoes
  gpurar_codecs_alto_impl.h # codecs da Onda 3 (Brotli, LZMA, LZMA2/xz, bzip2, PPMd, ZPAQ) + container xz proprio
  gpurar_container_api.h # API C dos formatos standalone (Onda 4: gzip/bz2/xz/lzma/zstd/br/lz4/lzfse/.Z/zpaq/lzh)
  gpurar_codecs_onda4_impl.h # LZH/LHA (lhasa + encoder LH5/LH0), .Z, gzip e contêineres standalone
  third_party/lzav.h # LZAV v7.2 vendorizado (MIT) usado pelo codec LZAV
  third_party/zstd/  # Zstd v1.5.7 vendorizado (BSD-3-Clause + PATENTS)
  third_party/lzfse/ # LZFSE/LZVN Apple vendorizados (BSD-3-Clause) + wrapper lzvn_decode_buffer
  third_party/density/ # Density 0.14.2 vendorizado (BSD-3-Clause)
  third_party/lizard/ # Lizard 2.2.0 vendorizado (BSD-2-Clause; niveis 20..49 LIZv1/Huffman + entropy)
  third_party/lzham/  # LZHAM 1.0.1 vendorizado (dominio publico; comp/decomp/lib, build ANSI)
  third_party/brotli/ # Brotli 1.1.0 vendorizado (MIT; c/common, dec, enc, include)
  third_party/bzip2/  # bzip2 1.0.8 vendorizado (BSD-like; huffman.c -> bz_huffman.c)
  third_party/lzma/   # LZMA SDK/7-Zip 24.09 vendorizado (dominio publico; LZMA/LZMA2/Ppmd8/CRC/SHA256)
  third_party/zpaq/   # libzpaq 7.15/ZPAQ vendorizado (Unlicense/dominio publico; NOJIT)
  third_party/lhasa/  # lhasa 0.4.0/LZH-LHA vendorizado (ISC; decoder de arquivos historicos)
  gpurar_core.cpp    # núcleo .gpurar alg1/alg2 + Deflate/ZIP em C++ puro (sem Python/torch)
  gpurar_cuda.cu     # alg1/alg2 + Deflate/ZIP CUDA nativo (sem torch) + hook BWT bzip2 (GPURAR_BZIP2_GPU); fallback CPU
  cli_rust/          # CLI nativa em Rust (Cargo, sem deps) sobre gpurar_core/CUDA dlls
desktop/             # GUI de produto Tauri v2 (Rust + HTML/CSS/JS; desktop/README.md)
tests/
  test_roundtrip.py
  test_arquivo.py
  test_mtf_par.py
  test_native.py
  test_zip_deflate.py
  test_cli.py
  test_daemon.py
  test_core_nativo.py
  test_cuda_deflate.py
  test_progresso_workers.py
  test_fuzz_nativo.py
  test_codecs.py
  test_codecs_lz.py
  test_codecs_modern.py
  test_codecs_alto.py
  test_produto.py
  test_formatos.py
  test_hardening.py
docs/
  algoritmos-gpu.md   # levantamento de algoritmos e estado da arte
  codecs-livres.md    # plano da Fase 6: codecs livres/patentes expiradas (matriz legal, ondas, arquitetura)
  resultados.md       # análise dos resultados do benchmark
  evolucao.md         # análise de evolução: plataformas, binários, CLI/GUI e stacks
tools/
  agregar_resultados.py  # speedups agregados a partir do CSV
  bench_arquivo.py       # benchmark ponta a ponta do formato .gpurar (CPU x GPU)
  bench_rans_native.py   # rANS: torch CPU x torch GPU x kernel CUDA nativo
  rans_sweep.py          # varredura de B (bytes/lane) do rANS nativo
  rans_sweep_k.py        # varredura (K, B): estados intercalados x bytes/lane
  rans_phases.py         # breakdown por fase (timers internos da DLL)
  build_rans_native.ps1  # compila native/rans_native.cu -> native/rans_native.dll
  bench_zip.py           # ZIP/Deflate: encoder vetorizado x zlib x inflate CUDA
  bench_inflate.py       # inflate CUDA v2 dedicado (DLL x wrapper x ler_zip_gpu)
  build_inflate_native.ps1 # compila native/inflate_native.cu -> native/inflate_native.dll
  bench_lz77_native.py   # LZ77 nativo CUDA x LZ77 torch (greedy e encoder)
  prof_deflate.py        # perfil por etapa do encoder Deflate na GPU
  build_lz77_native.ps1  # compila native/lz77_native.cu -> native/lz77_native.dll
  build_lz77_cpu.ps1     # compila native/lz77_cpu.cpp -> native/lz77_cpu.dll (MSVC)
  build_gpurar_core.ps1  # compila native/gpurar_core.cpp -> native/gpurar_core.dll (C++ puro)
  build_gpurar_cuda.ps1  # compila gpurar_cuda.cu + lz77_native/deflate_pack/inflate_native/lz77_cpu -> gpurar_cuda.dll
  build_cli_rust.ps1     # compila native/cli_rust -> native/gpurar-native.exe (Rust, Windows)
  build_cli_rust.sh      # compila native/cli_rust -> native/gpurar-native (Rust, Unix)
  build_native_unix.sh   # build Linux/macOS: core/CLI Rust/CUDA + kernels .so|dylib
  build_desktop.ps1      # compila GUI Tauri v2 -> dist/gpurar-desktop/ (GUI + CLI + DLLs)
  gerar_release.ps1      # release Windows: wheel, zips, Tauri NSIS/MSI, Inno Setup, checksums
  gerar_release_unix.sh  # release Linux/macOS: wheel + tar.gz CLI nativa + checksums
  compilar_instalador.ps1 # compila gpurar-desktop.iss / gpurar.iss (ISCC; -BaixarInno)
  gpurar-desktop.iss     # instalador Inno Setup do desktop nativo
  assinar_windows.ps1    # template Authenticode (secrets WINDOWS_CERT_PFX_BASE64/SENHA)
  testar_assinatura.ps1  # valida a assinatura com certificado self-signed temporário
  build_fuzz_asan.ps1    # compila/roda alvo standalone ASan (MSVC) dos decoders
  build_fuzz_asan.sh     # compila alvos ASan/libFuzzer (clang) incluindo fontes vendorizados (CI Linux)
  empacotar_windows.ps1  # wheel + pasta portátil Windows (Python/site-packages/DLLs)
  gpurar.iss             # template Inno Setup do instalador Windows
  build_deflate_pack.ps1 # compila native/deflate_pack.cu -> native/deflate_pack.dll
  sweep_compressao.py    # varredura de C/lazy/max_lazy/too_far/chunk (razão x tempo)
  bench_opt.py           # parsing ótimo (DP): guloso x ótimo x zlib6
  bench_opt_paralelo.py  # DP paralelo por chunks (GPU e CPU): seq x paralelo
  prof_arquivo.py        # perfil por etapa de comprimir/descomprimir o .gpurar
  mem_diag.py            # pico de memoria por etapa na GPU
  mtf_tuning.py          # inversa paralela do MTF vs serial (varre chunk)
  mtf_chunks.py          # varredura fina de chunk na GPU
  nvcomp_bench.cpp       # benchmark da biblioteca de referência da NVIDIA
  rodar_nvcomp.ps1       # compila e roda o benchmark nvCOMP
  tabela_nvcomp.py       # consolida as medições do nvCOMP em MiB/s
```

## Como rodar

```powershell
# dependências Python (torch com CUDA, numpy, brotli — veja requirements.txt)
pip install -r requirements.txt

# testes de round-trip (CPU e, se disponível, CUDA)
python tests/test_roundtrip.py
python tests/test_arquivo.py
python tests/test_mtf_par.py
python tests/test_native.py      # kernel CUDA nativo (pula se a DLL não foi compilada)
python tests/test_zip_deflate.py # Deflate/ZIP: zlib valida o encoder; inflate CUDA
python tests/test_cli.py         # CLI completa (deflate/inflate/zip/unzip/.gpurar/JSON)
python tests/test_daemon.py      # daemon local JSON-RPC (TCP/stdio, progresso, cancelar)
python tests/test_core_nativo.py # núcleo C++ puro, CUDA alg2 e CLI nativa Rust (sem torch; pula CUDA sem DLL/GPU)
python tests/test_cuda_deflate.py # Deflate/ZIP CUDA nativo (guloso/ótimo) + CLI Rust (pula sem DLL/GPU)
python tests/test_progresso_workers.py # --progresso (eventos JSON) e workers>1 paralelo byte-idêntico
python tests/test_fuzz_nativo.py # fuzz determinístico + hardening (mutações/truncados/zip bombs/limites; GPURAR_FUZZ_SEED)
python tests/test_codecs.py      # Fase 6/Onda 0: registry, RLE/LZSS/LZW/LZRW/LZP/Huffman/Deflate, filtros (referências Python) e CLI
python tests/test_codecs_lz.py   # Fase 6/Onda 1: LZ4/Snappy/LZF/FastLZ/LZAV/LZJB/LZFX/Lizard, frames LZ4/Snappy, CLI codec/--frame
python tests/test_codecs_modern.py # Fase 6/Onda 2: Zstd, LZFSE, LZVN, Density, LZHAM e Lizard 20..49 (niveis, filtros, truncamentos, CLI)
python tests/test_codecs_alto.py   # Fase 6/Onda 3: Brotli, LZMA, LZMA2/xz, bzip2, PPMd, ZPAQ (refs stdlib/brotli, checks xz, CLI)
python tests/test_formatos.py      # Fase 6/Onda 4: LZH (lhasa+LH5), .Z, gzip, containers standalone, tar/untar, ZIP bzip2/LZMA/Zstd
python tests/test_produto.py       # Fase 6/Onda 5: codecs no Python, perfis, CLI/daemon/GUI, progresso/cancelamento/limites, packaging
python tests/test_hardening.py     # backlog de hardening: tar/untar Python/GUI/daemon, seguranca, interop tarfile e packaging
pip install -e .                 # opcional: entry point `gpurar` (também `pip wheel .`)

# núcleo nativo sem Python/torch (.gpurar alg1/alg2 em C++ CPU + CUDA + CLI Rust)
powershell -ExecutionPolicy Bypass -File tools/build_gpurar_core.ps1
powershell -ExecutionPolicy Bypass -File tools/build_gpurar_cuda.ps1   # opcional (nvcc + CUB)
powershell -ExecutionPolicy Bypass -File tools/build_cli_rust.ps1
native\gpurar-native.exe compress arquivo.bin -o arquivo.gpurar
native\gpurar-native.exe decompress arquivo.gpurar -o arquivo.bin --json
native\gpurar-native.exe compress arquivo.bin -o arquivo.gpurar --motor cuda --json
native\gpurar-native.exe deflate arquivo.bin -o arquivo.deflate
native\gpurar-native.exe deflate arquivo.bin -o arquivo.deflate --motor cuda --parsing otimo --podar 3 --iteracoes 3 --json
native\gpurar-native.exe inflate arquivo.deflate -o arquivo.bin
native\gpurar-native.exe zip a.txt b.json -o saida.zip --motor cuda --json
native\gpurar-native.exe unzip saida.zip -o pasta --motor auto --json

# Unix/Linux/macOS: núcleo C++ + CLI Rust + kernels CUDA (se nvcc/CCCL) e
# binário nativo em native/gpurar-native (carrega .so/.dylib via dlopen)
bash tools/build_native_unix.sh
./native/gpurar-native compress arquivo.bin -o arquivo.gpurar --motor auto --json
./native/gpurar-native decompress arquivo.gpurar -o arquivo.bin --json

# kernels CUDA nativos do rANS/LZ77/Deflate: compilar (nvcc + CUB) e medir
# (detalhes de toolchain/archives na seção "Build dos DLLs nativos")
powershell -ExecutionPolicy Bypass -File tools/build_rans_native.ps1
powershell -ExecutionPolicy Bypass -File tools/build_inflate_native.ps1
powershell -ExecutionPolicy Bypass -File tools/build_lz77_native.ps1
powershell -ExecutionPolicy Bypass -File tools/build_lz77_cpu.ps1
powershell -ExecutionPolicy Bypass -File tools/build_deflate_pack.ps1
python tools/bench_rans_native.py --sizes 8 --reps 5
python tools/bench_zip.py --mib 1 --entries 2048 --entry-kib 4 --reps 7
python tools/bench_inflate.py --mib 8 --reps 15
python tools/prof_deflate.py --dataset texto
python tools/bench_opt.py --mib 1 --iteracoes 3
python tools/bench_opt_paralelo.py --mib 8 --reps 2
python tools/sweep_compressao.py --cadeias 32,64,128,256 --chunks 20

# comprimir / descomprimir arquivos (.gpurar)
python -m gpurar compress README.md           # gera README.md.gpurar
python -m gpurar decompress README.md.gpurar  # restaura README.md
python -m gpurar compress big.bin --streams 4 # chunks em 4 CUDA streams concorrentes

# Deflate cru (RFC 1951) e ZIP com o encoder/decoder do projeto
python -m gpurar deflate arq.bin -o arq.deflate --device cuda --parsing otimo --podar 3 --iteracoes 3 --workers 4
python -m gpurar inflate arq.deflate -o arq.bin
python -m gpurar zip a.txt b.txt -o arqs.zip --device cpu
python -m gpurar unzip arqs.zip -o pasta_extraida --device auto
# qualquer comando acima aceita --json (uma linha JSON com ok/razao/tempo_ms/mib_s...)
python -m gpurar codecs                    # catalogo de codecs, conteineres e perfis
python -m gpurar compress big.bin --perfil rapido        # LZ4 (equilibrado=Zstd; maximo=LZMA2)
python -m gpurar compress big.bin --algoritmo lzma2 --nivel 6 --filtro delta
python -m gpurar decompress big.bin.gpurar --limite-mib 256
python -m gpurar codec compress arq.bin -o arq.payload --algoritmo lzh --filtro shuffle
python -m gpurar codec decompress arq.payload -o arq.bin --algoritmo lzh
python -m gpurar container compress arq.bin -o arq.zst --formato zstd
python -m gpurar container decompress arq.zst -o arq.out --formato auto
native\gpurar-native.exe compress arquivo.bin --perfil equilibrado --json
python -m gpurar deflate arq.bin --json
# e --progresso emite eventos JSON de progresso no stderr (feito/total/pct; GUI usa)
python -m gpurar deflate arq.bin --progresso --json

# distribuição: wheel autossuficiente (pacote + DLLs nativas da plataforma)
python -m pip wheel --no-build-isolation --no-deps . -w dist
# portátil Windows (Python embutido + site-packages + DLLs + gpurar.cmd/gpurar-gui.cmd)
powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1          # ~3.3 GB com deps
powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1 -Zip     # gera .zip
powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1 -SemDeps # leve, sem deps

# releases: local (Windows) e publicação por tag no GitHub (release.yml)
powershell -ExecutionPolicy Bypass -File tools\gerar_release.ps1 -Versao 0.2.0 -Tag v0.2.0
#   -> dist\release\v0.2.0\ (wheel, CLI zip, desktop zip, NSIS/MSI, Inno Setup, CHANGELOG, SHA256SUMS)
git tag v0.2.0; git push origin v0.2.0   # dispara .github/workflows/release.yml (Windows/Linux/macOS)

python -m gpurar gui                          # GUI tkinter (fila .gpurar/Deflate/ZIP via daemon; --check)
python -m gpurar daemon                       # daemon local JSON-RPC (TCP 127.0.0.1; reusa CUDA/torch)
python -m gpurar daemon --stdio               # daemon falando NDJSON por stdin/stdout
# (a análise de evolução/binários/CLI/GUI/stacks está em docs/evolucao.md)

# benchmark ponta a ponta do formato (razão e tempo CPU x GPU; varre streams)
python tools/bench_arquivo.py --sizes 8 --devices cuda --streams 1,2,4,8

# benchmark
python -m gpurar --sizes 1,8 --reps 5

# só CPU, só alguns datasets
python -m gpurar --devices cpu --datasets texto,dna --sizes 1

# tudo, incluindo BWT até 16 MiB por bloco
python -m gpurar --sizes 1,8,32 --max-bwt-mib 16 --threads 8
```

A saída fica em `results/resultados.csv` e `results/resumo.md`.

## Build dos DLLs nativos (sem admin)

Os kernels nativos ficam em `native/*.cu` (CUDA) e `native/lz77_cpu.cpp`
(CPU) e viram DLLs carregadas por ctypes em `gpurar/*.py`. Nada disso é
versionado (`native/*.dll` está no `.gitignore`); os scripts compilam sem
precisar instalar o toolkit CUDA completo nem pedir admin.

**Pré-requisitos**

1. Windows x64, PowerShell e o Python do `.venv` com as dependências de
   `requirements.txt` (`torch` CUDA, `numpy`, `brotli`).
2. MSVC com `cl.exe` acessível via `vcvars64.bat` (Visual Studio/Build Tools).
   Os scripts assumem por default
   `C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat`;
   se o seu caminho for outro, passe `-Vcvars "<caminho>\vcvars64.bat"` a
   qualquer script (os de CPU aceitam só esse parâmetro).
3. **Archives `*-archive` do CUDA redistributable** extraídos numa pasta
   (default dos scripts: `C:\Users\gilcl\AppData\Local\Temp\opencode\cuda`;
   passe `-CudaRedist <pasta>` para usar outra). São os zips do canal
   *CUDA redistributable* da NVIDIA (JSON de redistribuíveis do CUDA 13.5,
   arquivos `*-archive.zip`). Layout esperado dentro de `<CudaRedist>`:

   ```
   cuda_nvcc-windows-x86_64-13.5.79-archive\      # bin\nvcc.exe (+ nvvm\bin\cicc)
   cuda_cudart-windows-x86_64-13.5.76-archive\    # include\, lib\x64\
   cuda_crt-windows-x86_64-13.5.79-archive\       # include\
   cuda_cccl-windows-x86_64-13.2.86-archive\      # include\cccl\cub\cub.cuh, include\
   ```

   O `nvvm` vem num archive separado (`libnvvm-windows-x86_64-13.5.79-archive`);
   copie a pasta `nvvm\` dele para dentro de
   `cuda_nvcc-windows-x86_64-13.5.79-archive\nvvm\` (o `nvcc` procura o
   `cicc` ali). Exemplo, se os zips estiverem em `C:\zips`:

   ```powershell
   $CudaRedist = "C:\cuda-redist"
   foreach ($z in "cuda_nvcc-windows-x86_64-13.5.79-archive",
                "libnvvm-windows-x86_64-13.5.79-archive",
                "cuda_cudart-windows-x86_64-13.5.76-archive",
                "cuda_crt-windows-x86_64-13.5.79-archive",
                "cuda_cccl-windows-x86_64-13.2.86-archive") {
       Expand-Archive "C:\zips\$z.zip" -DestinationPath $CudaRedist -Force
   }
   Copy-Item -Recurse "$CudaRedist\libnvvm-windows-x86_64-13.5.79-archive\nvvm" `
                        "$CudaRedist\cuda_nvcc-windows-x86_64-13.5.79-archive\nvvm"
   ```

   Se usar outras versões, ajuste os nomes das pastas nos scripts de build
   ou renomeie as pastas extraídas para os nomes acima. O CCCL (CUB) exige o
   pré-processador padrão do MSVC (`/Zc:preprocessor`, já passado pelos
   scripts) e é usado por `lz77_native.cu` e `deflate_pack.cu`.

**Compilar cada DLL** (testado com nvcc 13.5.79, cudart 13.5.76, crt 13.5.79,
CCCL 13.2.86, MSVC VS 18 Community e GPU `sm_86`):

```powershell
$CudaRedist = "C:\cuda-redist"  # ou deixe o default dos scripts
powershell -ExecutionPolicy Bypass -File tools/build_rans_native.ps1 -CudaRedist $CudaRedist
powershell -ExecutionPolicy Bypass -File tools/build_inflate_native.ps1 -CudaRedist $CudaRedist
powershell -ExecutionPolicy Bypass -File tools/build_lz77_native.ps1 -CudaRedist $CudaRedist
powershell -ExecutionPolicy Bypass -File tools/build_deflate_pack.ps1 -CudaRedist $CudaRedist
powershell -ExecutionPolicy Bypass -File tools/build_lz77_cpu.ps1     # só MSVC (sem CUDA)
```

| script | fonte → DLL | conteúdo | compilador |
|---|---|---|---|
| `build_rans_native.ps1` | `rans_native.cu` → `rans_native.dll` | rANS nativo (K estados/lane) | nvcc + CUB |
| `build_inflate_native.ps1` | `inflate_native.cu` → `inflate_native.dll` | inflate Deflate/RFC1951 (1 thread/stream) | nvcc |
| `build_lz77_native.ps1` | `lz77_native.cu` → `lz77_native.dll` | LZ77 guloso (hash + CUB sort + pointer jumping) e fronteira de Pareto | nvcc + CUB |
| `build_deflate_pack.ps1` | `deflate_pack.cu` → `deflate_pack.dll` | tokens (scan/histogramas) + bit-packing (`atomicOr`) | nvcc + CUB |
| `build_lz77_cpu.ps1` | `lz77_cpu.cpp` → `lz77_cpu.dll` | LZ77 guloso + DP de parsing ótimo em CPU | MSVC `cl /O2 /LD` |

- Os scripts CUDA aceitam `-Arch sm_XX` (default `sm_86`; ajuste para a sua
  GPU) e `-Vcvars <caminho>`; os de CPU aceitam `-Vcvars`.
- As DLLs saem em `native/` (ao lado dos fontes) e são ignoradas pelo git;
  `.lib/.exp/.obj` residuais podem ser apagados (o build de CPU já limpa).
- **Verificação**: `python tests/test_native.py` (rANS) e
  `python tests/test_zip_deflate.py` (LZ77 CUDA/CPU, `deflate_pack`, inflate
  CUDA, DP ótimo e paralelo); os testes pulam automaticamente uma DLL ausente.
  Para conferir o carregamento:
  `python -c "from gpurar import native, inflate, lz77, lz77_cpu, pack; print(native.disponivel(), inflate.disponivel(), lz77.disponivel(), pack.disponivel(), lz77_cpu.disponivel())"`.
- Sem CUDA/toolchain o projeto continua rodando no caminho torch
  (`motor="auto"` cai para `"torch"`); o parsing ótimo precisa ao menos de
  `native/lz77_cpu.dll` (compilável só com MSVC).

**Distribuição**: `python -m pip wheel --no-build-isolation --no-deps . -w dist`
gera um wheel **específico da plataforma** (`gpu_rar-0.2.0-py3-none-win_amd64.whl`,
~1,15 MB) já com as 7 DLLs em `gpurar/native/` (`gpurar_core`, `gpurar_cuda`,
`lz77_native`, `lz77_cpu`, `deflate_pack`, `inflate_native`, `rans_native`) e a
CLI nativa `gpurar-native.exe` (`setup.py` copia os binários de `native/`;
`MANIFEST.in` inclui fontes/requirements no sdist); instalado, as libs são
achadas em `gpurar/native/` (ou por `GPURAR_NATIVE_DIR`). Extraído o wheel, a
CLI roda direto de `gpurar/native/gpurar-native.exe` (testado com `--motor auto`
usando CUDA numa cópia extraída do wheel).
`tools/empacotar_windows.ps1` monta `dist/gpurar-portatil/` com runtime Python
embutido + `site-packages` do `.venv` + DLLs + `gpurar-native.exe` na raiz (e
em `native/`) + launchers `gpurar.cmd`/`gpurar-gui.cmd` (usam `python -s` para
ignorar o user-site da máquina; testado com GPU: `torch 2.14.1+cu130`,
`cuda True`; ~3,3 GB com torch/CUDA; `-SemDeps` para pacote leve ~237 MB, com
CLI nativa testada; `-Zip` compacta). `tools/gpurar.iss` é o template Inno
Setup para gerar `gpurar-setup-0.2.0.exe` a partir dessa pasta (inclui a CLI
nativa automaticamente).

**Núcleo nativo sem Python/torch (Fase 3 — CPU + CUDA alg2, CLI Rust)**:
`native/gpurar_core.cpp` (C++ puro, compilado por `tools/build_gpurar_core.ps1`
em `native/gpurar_core.dll`, ~200 KB; no Unix `build_native_unix.sh` gera
`.so/.dylib`; API C estável) contém:
- `.gpurar` alg1/alg2 (CRC32, BWT prefix-doubling, MTF em blocos, RLE, Huffman
  canônico com streams words/gap/meta) — **byte-idêntico** ao encoder Python
  (alg1/alg2, inclusive vazio/aleatório) e interoperável nos dois sentidos;
- Deflate cru (RFC 1951): encoder com LZ77 guloso (janela 32 KiB, hash-chain)
  escolhendo bloco dinâmico/fixo/stored por custo em bits, e inflate próprio;
  validado contra `zlib` e contra o módulo Python nos dois sentidos.

`native/gpurar_cuda.cu` (`tools/build_gpurar_cuda.ps1` → `native/gpurar_cuda.dll`,
~563 KB, mesmo código host incluído com prefixo `gpurar_cuda_`) acelera o
**alg1/alg2 em CUDA sem torch/Python** com kernels próprios: BWT por
prefix-doubling com chaves u64 + `cub::DeviceRadixSort::SortPairs`; MTF
encode/decode em blocos de 8192 (1 thread/bloco, lista em shared); RLE
encode (flags+scan+scatter) e decode por busca binária; comprimentos
únicos/inv (radix sort int32 + unique + lower_bound); Huffman encode
(histograma, `ExclusiveSum` dos tamanhos, `atomicOr` nas palavras, `atomicMin`
no gap) e decode paralelo por palavra de 32 bits (contagem+scan+fill);
BWT decode (LF mapping com histogramas por tile + pointer doubling + escrita
direta). Resultado **byte-idêntico ao CPU**; chunks > 8 MiB ou falha CUDA caem
no CPU dentro da mesma DLL. Desempenho (DLL em processo, 4 MiB em chunks de
1 MiB, mediana de 7): 43,9–64,2 ms comprimindo (**62–91 MiB/s**) e 44,7–53,5 ms
descomprimindo (**75–90 MiB/s**) em texto/json/logs/dna — **6,9–9,3×** o core
CPU; aleatório 147 ms comp (4,2×) / 12 ms decomp (fallback raw). Na CLI Rust
(processo novo, inclui ~120–150 ms de init CUDA): 4 MiB em **188–200 ms**
(~20–21 MiB/s) contra 482–522 ms do motor CPU (2,4–2,7×), descompressão
185–203 ms contra 354–454 ms (1,8–2,3×).

`native/cli_rust/` (Rust, sem dependências externas; `tools/build_cli_rust.ps1`
no Windows, `tools/build_cli_rust.sh` no Unix — e `tools/build_native_unix.sh`
já compila a CLI quando `cargo` está presente) gera `native/gpurar-native.exe`
(~245 KB, **startup ~6,6 ms**) ou `native/gpurar-native` com
`compress`/`decompress` (`.gpurar`), `deflate`/`inflate`, `zip`/`unzip`
(contêiner escrito/lido em Rust sobre o Deflate do core, extração segura contra
`..`, CRC32 validado, UTF-8), `--json`/`--algoritmo`/`--chunk-mib`/`--metodo`/
`--motor auto|cpu|cuda`/`--parsing`/`--podar`/`--iteracoes`/`--workers`/
`--progresso`. O carregamento das bibliotecas é multiplataforma:
`LoadLibraryA`/`GetProcAddress` no Windows e `dlopen`/`dlsym` no Unix/Linux/macOS
(`gpurar_core.{so,dylib}` e, opcionalmente, `gpurar_cuda.{so,dylib}`, achados ao
lado do executável, em `native/`, no diretório atual ou via `GPURAR_CORE_DLL`/
`GPURAR_CUDA_DLL`; também aceita prefixo `lib`). O `build_native_unix.sh` gera
`gpurar_core.{so,dylib}`, `gpurar-native` e, com nvcc + CCCL, também
`gpurar_cuda.{so,dylib}` (`cargo check --target x86_64-unknown-linux-gnu` e
`--target aarch64-apple-darwin` passam; execução nativa é exercitada no CI
Linux/macOS em `tests/test_core_nativo.py`).
No motor `auto`, `.gpurar` usa CUDA para entrada ≥ 1 MiB comprimindo e
≥ 256 KiB descomprimindo; `--motor cuda` força e `--motor cpu` desliga.
Medido em 4 MiB (parede, inclui startup; mediana de 7): `.gpurar` alg2 CPU
7,0–9,5 MiB/s comprimindo e 7,1–10,6 MiB/s descomprimindo; Deflate nativo
9,4–47,2 MiB/s comprimindo (0,2–5,5% abaixo do zlib6 em razão) e inflate
128–255 MiB/s; ZIP praticamente igual ao Deflate (+5–10 ms). **Hardening/fuzz**
(`tests/test_fuzz_nativo.py`, suíte de fuzz): os decoders nativos rejeitam streams
truncados/mutados/lixo sem travar (pior caso ~4 ms em 140 mutações de
`.gpurar`), o núcleo limita chunk a **16 MiB** e saída total a **1 GiB** por
padrão (4 GiB teto absoluto), com APIs `*_limit` (`gpurar_decompress_limit`,
`deflate_decompress_limit`) usadas pela CLI Rust; `decompress`/`inflate`/
`unzip` aceitam `--limite-mib N` (default 1024) e o `unzip` valida o limite
por entrada e total, além de inflar limitado ao `usize` declarado (bomba
subdeclarada de 4 MiB → ~4 KB abortada em ~9 ms). `--chunk-mib` vai até 16.
Fase 3 concluída no essencial (CPU + CUDA alg2, Deflate/ZIP, CLI Rust
multiplataforma, empacotamento e fuzz/hardening).

**Fase 4A — Deflate/ZIP CUDA nativo na CLI Rust (concluída)**: `gpurar_cuda`
agora linka também `lz77_native.cu`, `deflate_pack.cu`, `inflate_native.cu` e
`lz77_cpu.cpp` e exporta `gpurar_cuda_deflate_compress_gpu` (guloso ou ótimo:
Pareto CUDA + DP CPU, escolha dinâmico/fixo/stored, bit-packing CUDA) e
`gpurar_cuda_inflate_gpu`/`gpurar_inflate_batch`; o encadeamento no host é
C++ puro, **sem torch/numpy**, e a saída é **byte-idêntica ao caminho CUDA do
Python** (validado em `tests/test_cuda_deflate.py`). O núcleo CPU ganhou
`deflate_compress_ex` com `--parsing otimo` (`lz77_cpu.cpp` junto do core).
CLI Rust: `--parsing guloso|otimo`, `--podar`, `--iteracoes`, `--workers`,
`--motor auto|cpu|cuda` para `deflate`/`zip`/`unzip` (e `.gpurar`);
`inflate` em stream única é sempre CPU (uma thread CUDA decodifica ~5–8 MiB/s
vs 200–300 MiB/s do CPU; `--motor cuda` no `inflate` é rejeitado) e o `unzip`
usa inflate CUDA **em lote** quando compensa (≥64 entradas pequenas, média
≤64 KiB; kernel 6,3 ms para 2048×4 KiB = 8,3× o CPU). Medições (DLL em
processo, 8 MiB guloso): GPU 119–136 MiB/s vs CPU 9,5–63 MiB/s (1,9–14,3×);
ótimo 4 MiB: GPU 9,7–16,8 MiB/s vs CPU 1,4–2,2 MiB/s (4,6–9,4×, razões
5,724/9,991/8,790/3,603); CLI em processo novo a 32 MiB: GPU 53–72 MiB/s
(447–606 ms) vs CPU 7,4–36,7 MiB/s (1,6–9,4×). `auto` usa CUDA em
`deflate`/`zip` ≥ 16 MiB e `unzip` em lote ≥ 8 MiB.

**Fase 4B — GUI de produto em Tauri v2 (concluída)**: `desktop/` (Rust +
WebView2/WebKit + frontend HTML/CSS/JS estático sem bundler) fala direto com
`gpurar-native.exe` via backend Rust (`std::process::Command`, sem shell),
com fila arrastar-e-soltar, perfis persistentes (Rápido/Equilibrado/Máxima
compressão Deflate ótimo/ZIP rápido), opções avançadas (motor, algoritmo,
parsing, podar, iterações, workers, chunk, método ZIP, limite de extração),
saída editável, progresso da fila, cancelamento por kill do processo filho,
histórico local (40 tarefas), tema claro/escuro e bandeja do sistema
(Mostrar janela/Sair; X oculta para a bandeja). `gpurar-desktop.exe` tem
**3,46 MB**; `tools/build_desktop.ps1` monta `dist/gpurar-desktop/` (~5,0 MB
com CLI nativa + `gpurar_core.dll` + `gpurar_cuda.dll`); `cargo test
--release` cobre montagem/validação de args e round-trip `.gpurar` via CLI
(3 testes). Startup medido (spawn → hook `setup`): ~0,51 s em cache quente
(mediana de 5; ~0,98 s a frio; min 0,41 s, max 1,30 s) — dominado pelo
WebView2, acima da meta inicial de ≲300 ms; o núcleo nativo em si é de
~7 ms.

**Fase 4C — Releases e distribuição (concluída)**: `tools/gerar_release.ps1`
(Windows) e `tools/gerar_release_unix.sh` (Linux/macOS) montam a pasta de
release com wheel da plataforma, ZIP/tarball da CLI nativa (+ core/CUDA),
ZIP do desktop, bundles Tauri **NSIS** (~1,60 MB) e **MSI** (~2,37 MB) com
`gpurar-native` + DLLs embutidos em `resources/` (localizados também via
`resource_dir` do Tauri), instalador **Inno Setup** compilado
(`tools/gpurar-desktop.iss` → `gpurar-desktop-setup-0.2.0.exe`, ~3,42 MB; o
script `tools/compilar_instalador.ps1 -BaixarInno` baixa/instala o Inno Setup
7 em pasta temporária sem admin), `CHANGELOG.md` e `SHA256SUMS.txt`. O
workflow `.github/workflows/release.yml` dispara em tags `v*` (ou manual),
compila Windows/Linux/macOS, agrega os artefatos, gera changelog/checksums
globais e publica no GitHub Release; assinatura Authenticode é opcional via
secrets `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD`
(`tools/assinar_windows.ps1`, template). Validação local (Windows): release
completa em `dist/release/v0.2.0/` (9 arquivos, incluindo o instalador do
portátil Python `gpurar-setup-0.2.0.exe` ~34,97 MB gerado com `-ComPortatil`),
checksums conferidos,
instaladores Inno e NSIS instalados silenciosamente em pasta temporária com
startup ok (incluindo bundle NSIS com `resources/gpurar-native.exe`). O CI de
release compila sem CUDA (sem toolkit redist no runner); para incluir
`gpurar_cuda.dll` use o build local com CUDA antes de gerar a release.

**Fase 4D — Backlog e performance (concluída)**: 
- **`--progresso` na CLI Rust** para `compress`/`decompress`/`deflate`/
  `inflate`/`zip`/`unzip`: eventos JSON no stderr no formato do CLI Python
  (`{"evento":"progresso","comando":...,"feito":...,"total":...,"pct":...}`),
  via callbacks C no core/CUDA (por chunk/bloco; total desconhecido no inflate
  stream única) e por entrada em ZIP/unzip; stdout `--json` permanece limpo.
  A GUI Tauri repassa os eventos do stderr (`job-progresso`) e mostra **barra
  por chunk/entrada** em cada item da fila.
- **`workers>1` real** (0 = automático até 8, 1 = serial): paralelismo por
  lotes de chunks no Deflate CPU (guloso e ótimo) e no DP ótimo CUDA (Pareto
  na GPU em série, DP de CPU em threads por chunk), com emissão dos blocos e
  progresso em ordem na thread principal; saída **byte-idêntica** ao serial
  (testado em `tests/test_progresso_workers.py`). Ganhos medidos em 4 MiB:
  CPU guloso 1,5–2,3× (w4), CPU ótimo 3,2–3,35× (w4), DP ótimo CUDA
  1,38–1,66× (w4); guloso CUDA continua sequencial (matching GPU).
- **CI CUDA e fuzz contínuo**: `.github/workflows/cuda.yml` (workflow_dispatch
  em runner self-hosted Windows com labels `self-hosted, windows, gpu`;
  `build_gpurar_cuda.ps1` agora autodetecta CUDA Toolkit padrão via
  `CUDA_PATH`/Program Files/PATH, além do CUDA redist) roda os testes com GPU;
  `.github/workflows/fuzz.yml` roda noturno em Linux com 4 seeds
  (`GPURAR_FUZZ_SEED` configurável em `test_fuzz_nativo.py`).
- **Suíte nova**: `tests/test_progresso_workers.py` (14 checagens: progresso
  monotônico/100%, stdout limpo, workers 0/4/8 byte-idênticos em CPU/CUDA,
  opções inválidas) — agora **11 suítes verdes**; README, `desktop/README.md`,
  `docs/evolucao.md` e `docs/resultados.md` atualizados. Fase 4 concluída
  (4A-4D).

**Fase 5 — qualidade contínua e distribuição ampliada (opcional, concluída)**:
- **libFuzzer/ASan dos decoders C++**: `native/fuzz_target.cpp` exercita
  `.gpurar` (limites 1 MiB/64 B), Deflate (1 MiB/64 B) e `decode_payload`
  direto (alg1/alg2); `tools/build_fuzz_asan.ps1` compila/roda o alvo
  standalone ASan no Windows/MSVC (`/fsanitize=address`); o workflow
  `.github/workflows/fuzz.yml` ganhou o job `asan` (clang++
  `-fsanitize=fuzzer,address`, ASan standalone 5000 iterações, libFuzzer 45 s
  com corpus de `.gpurar`/Deflate reais) e o job `lint` (actionlint). Validação
  local: standalone ASan 3000 e 1500 iterações (seeds 12648430 e 42) sem erros.
- **Instalador do portátil Python compilado**: `tools/gerar_release.ps1
  -ComPortatil` chama `empacotar_windows.ps1 -SemDeps` + `compilar_instalador.ps1
  -Tipo portatil`; `gpurar-setup-0.2.0.exe` (**34,97 MB**) entra na release e
  o `release.yml` passa `-ComPortatil` e verifica o artefato. Testado
  silenciosamente em pasta temporária: `gpurar.cmd --version` → `gpurar 0.2.0`,
  `gpurar-native.exe --version` → `0.2.0 (core 0.2.0)`; desinstalado limpo.
- **Assinatura validada com certificado de teste**: `tools/testar_assinatura.ps1`
  gera certificado self-signed temporário (`CurrentUser\My`), exporta PFX em
  base64/senha, chama `tools/assinar_windows.ps1`, verifica
  `Get-AuthenticodeSignature` (SignerCertificate/Subject/Thumbprint; Status
  `UnknownError` esperado por não alterar a raiz confiável) e limpa tudo.
  O caminho de secrets reais (`WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD`)
  é o mesmo.
- **Lint de workflows**: `.github/actionlint.yaml` declara o label
  self-hosted `gpu`; **actionlint 1.7.12** passou sem erros em `ci.yml`,
  `release.yml`, `cuda.yml` e `fuzz.yml`; YAML validado com PyYAML.
  `README.md`, `docs/evolucao.md` (seção Fase 5) e `docs/resultados.md`
  atualizados; 11 suítes Python + testes Rust do desktop continuam verdes.

**Fase 6 - codecs livres e de patentes expiradas (Ondas 0, 1, 2, 3, 4 e 5
concluídas)**: plano completo em `docs/codecs-livres.md`, resumido em
`docs/evolucao.md` (seção Fase 6). Decisões de 2026-12-20: Onda 0 primeiro,
estratégia híbrida (próprio nos simples/GPU + referência permissiva vendorizada
nos complexos) e somente Faixa A por enquanto (LZO clean-room e decoders
LZX/MS-XCA ficam fora). Entregues na Onda 0:
- `native/gpurar_codec_api.h` (IDs 0–31, struct `gpurar_codec_info`, mini-header
  de 16 B) e registro com 31 codecs (implementados: `alg1`, `alg2`, `rle=12`,
  `lzss=13`, `lzw=14`, `lzrw=15`, `lzp=16`, `huffman=29`, `deflate=30`; demais
  planejados/fora do escopo) em `native/gpurar_codecs_impl.h`;
- codecs próprios RLE PackBits, LZSS (janela 4 KiB/match 3–18), LZW 9–16 bits
  MSB (clear=256/end=257), LZRW1-like, LZP (hash 4 B/64K, min 8), Huffman
  canônico estático por bytes e Deflate RFC 1951 raw reutilizando o core;
  filtros reversíveis **delta**, **bcj_x86** (variante própria com skip de 5 B)
  e **shuffle4** registrados no mini-header;
- API C `codec_total/info/id_por_nome/comprimir/descomprimir` +
  `gpurar_compress_ex_progresso`; CLI Rust `gpurar-native codecs [--json]`,
  `compress --algoritmo <nome|id>`, `--nivel` e `--filtro none|delta|bcj|shuffle`
  (alg1/alg2 continuam byte-idênticos; codecs novos rodam em CPU, com fallback
  CPU quando `gpurar_cuda` está presente e `--motor cuda` é passado);
- `tests/test_codecs.py` (12ª suíte) valida nos dois sentidos com referências
  Python puras (RLE/LZSS/LZW/LZRW/LZP/Huffman/filtros + zlib raw Deflate),
  truncamentos, `max_out`, CLI, JSON e progresso; `fuzz_target.cpp` exercita os
  7 codecs com mini-header sintetizado (ASan standalone ok); CI ganhou a suíte;
  `THIRD_PARTY_NOTICES.md` criado (nenhum código de terceiros vendorizado).
  Medido em 4 MiB misto na CLI (CPU, mediana de 7, chunk 1 MiB): razão LZP
  12,4×, Deflate 13,2×, LZSS 5,3×, LZRW 4,8×, LZW 3,7×, Huffman 1,4×, RLE 1,0×
  (stored); detalhes em `docs/resultados.md`.

**Onda 1 - codecs LZ rapidos e frames (concluida em CPU/frames em 2026-12-21;
GPU em lote de LZ4/Snappy/LZF/LZFX implementada e funcional, porem mais
lenta que o CPU; auto=CPU, --motor cuda forca)**: `native/gpurar_codecs_lz_impl.h` implementa **LZ4**
block padrao + niveis 0/1 fast e 2..12 HC, **Snappy** raw block, **LZF**
(liblzf), **FastLZ** niveis 1/2 (com distancia far), **LZAV** v7.2 (header
`native/third_party/lzav.h` vendorizado, MIT, mref=5/formato 4), **LZJB**
proprio, **LZFX** (alias de streams 100% LZF) e **Lizard/LZ5** niveis 10..19
(codewords LZ4, blocos de 128 KiB/5 streams). Frames padrao via API C
`gpurar_core_codec_frame_comprimir/descomprimir` e CLI
`gpurar-native codec <compress|decompress> ... --frame`: **LZ4 frame**
(FLG 0x6C/BD 0x40, content size e checksums xxh32; decoder aceita blocos
dependentes e frames concatenados) e **Snappy framing** (chunks 0x00/0x01 com
CRC32C mascarado). `--nivel` e validado por codec (LZ4 0..12, FastLZ 1..2,
Lizard 10..19; 0=default) e `--frame` so vale em `codec`/LZ4/Snappy.
`tests/test_codecs_lz.py` (13a suite) valida nos dois sentidos com referencias
Python puras (LZ4 block/frame, Snappy raw/framing, LZF, FastLZ 1/2, LZJB,
Lizard 10..19), filtros, niveis, truncamentos/`max_out`, CLI `.gpurar`/`codec`/
`--frame`/JSON/progresso e erros; localmente tambem validado contra lz4,
python-snappy e DLLs de referencia de liblzf, FastLZ e Lizard. Medido em 4 MiB
misto na CLI (CPU, mediana de 7, chunk 1 MiB): razao LZAV 13,78x, Lizard 17
13,78x, LZ4 13,21x, LZF/LZFX 11,73x, FastLZ 11,64x, Snappy 8,67x, LZJB 6,32x;
detalhes em `docs/resultados.md`. Limitacoes assumidas: a GPU em lote de
LZ4/Snappy/LZF/LZFX esta implementada (matching LZ77 CUDA + descompressao
paralela por posicao com parser de tokens e pointer jumping; `gpu=1` em
3/4/5/9), mas ainda e mais lenta que o
CPU nesta maquina, entao `--motor auto` mantem CPU e `--motor cuda` forca a
GPU; o stream GPU nao e byte-identico ao CPU; Lizard 20..49 (LIZv1/Huffman)
e LZ4 legacy frame fora; Python CLI/daemon/GUI ainda nao expoem os codecs
novos (entregue depois na Onda 5). Ondas 4-5 foram concluidas (legado/contêineres e
produto).

**Onda 2 - codecs modernos/entropia (concluida em 2026-12-21: Zstd, LZFSE,
LZVN, Density + complemento LZHAM e Lizard 20..49)**:
`native/gpurar_codecs_modern_impl.h` + fontes vendorizados em
`native/third_party/` (licencas preservadas em `THIRD_PARTY_NOTICES.md`):
**Zstd v1.5.7** (`zstd/`, BSD-3-Clause + `PATENTS`; frame RFC 8878 padrao,
niveis 1..19/0=3), **LZFSE** e **LZVN** da Apple (`lzfse/`, BSD-3-Clause;
EOS validado; wrapper proprio `gpurar_lzvn_decode.c` expoe
`lzvn_decode_buffer`), **Density 0.14.2** (`density/`, BSD-3-Clause;
niveis 1=Chameleon, 2=Cheetah, 3=Lion, 0=Cheetah), **Lizard 2.2.0**
(`lizard/`, BSD-2-Clause; niveis 20..49 LIZv1/Huffman vendorizados, 10..19
proprios preservados) e **LZHAM 1.0.1** (`lzham/`, dominio publico; niveis
1..5 = FASTEST..UBER, 0=3; dicionario 1 MiB; build ANSI single-thread).
Registro IDs 17/24/25/26/27 implementados e Lizard 10..49 (`gpu=0`,
CPU-only na Onda 2; o LZVN 25 recebeu GPU em lote na Onda CUDA moderna 1),
mini-header/filtros delta/bcj/shuffle e API C preservados. Robustez Density: validacao de header antes do vendor,
slack de 4 KiB na saida (ASan pegou overflow de 4 B na cauda do decoder
0.14.2) e verificacao de roundtrip na compressao com fallback
Lion->Cheetah->Chameleon (Lion do vendor nao reconstruia o proprio stream
em certos blocos grandes/mistos; o corpo registra o algoritmo efetivo e o
mini-header o nivel pedido). `tests/test_codecs_modern.py` (14a suite)
valida registry/API C, roundtrip/formato em varios dados, niveis, filtros,
`max_out`, 9 truncamentos por codec, corrupcoes estruturais, regressao do
fallback Lion, Lizard 20..49 (niveis 20..49, truncamentos, filtros) e LZHAM
(niveis 1..5, adler32/truncado/byte extra), Zstd nos dois sentidos com
`zstandard` Python (opcional; localmente presente) e CLI `.gpurar`/`codec`/
JSON/progresso/erros; `fuzz_target.cpp` cobre 20 codecs (Ondas 0+1+2) com
ASan ok. Medido em 4 MiB misto na CLI (CPU, mediana de 7, chunk 1 MiB):
Zstd nv 1/3/19 202,7/173,1, 191,5/173,6 e 68,7/175,0 MiB/s (razao 13,58x),
LZFSE 107,5/170,1 (13,34x), LZVN 102,4/173,1 (12,33x), Density Chameleon
151,3/165,8 (1,77x), Cheetah 162,5/160,8 (6,84x) e Lion 125,9/142,8
(9,10x, com fallback Cheetah em 1 dos 4 chunks e verificacao incluida no
tempo); complemento no mesmo dataset: LZHAM nv 1/3/5 11,8/161,1, 11,5/159,0
e 11,5/160,1 MiB/s (13,46x; compressao lenta single-thread, descompressao
~160 MiB/s), Lizard nv17 186,1/154,6 (13,33x), nv20 208,3/178,7 (13,55x),
nv29 82,1/179,9 (13,55x), nv30 209,6/177,4 (13,52x), nv35 130,1/178,9
(13,55x) e nv49 85,2/179,7 (13,54x); detalhes em `docs/resultados.md`.
Limitacoes: codecs modernos CPU-only (sem kernels CUDA novos); LZHAM ANSI
single-thread com dicionario 1 MiB/table rate fixos; verificacao de
roundtrip encarece a compressao Density (~20-40%); release local nao
regenerada; Python CLI/daemon/GUI ainda nao expoem os codecs novos (Onda 5).

**Onda 3 - codecs de alto razao (concluida em 2026-12-21: Brotli, LZMA,
LZMA2/xz, bzip2, PPMd e ZPAQ)**: `native/gpurar_codecs_alto_impl.h` + fontes
vendorizados em `native/third_party/` (licencas em `THIRD_PARTY_NOTICES.md`):
**Brotli 1.1.0** (`brotli/`, MIT; RFC 7932, niveis 1..11/0=6), **LZMA SDK/7-Zip
24.09** (`lzma/`, dominio publico; LZMA-alone com header de 13 B, niveis
1..9/0=6), **LZMA2 + container `.xz` proprio** (1 bloco LZMA2 por chunk,
CRC64 no encode e checks None/CRC32/CRC64/SHA256 no decode; niveis 1..9/0=6),
**bzip2 1.0.8** (`bzip2/`, BSD-like; niveis 1..9/0=9), **PPMd var.I/Ppmd8**
(dominio publico; header interno de 3 B, niveis 1..5/0=3) e **libzpaq
7.15/ZPAQ** (`zpaq/`, Unlicense/dominio publico + divsufsort MIT; bloco nivel
2, `NOJIT`, niveis 1..5/0=3). Registro IDs 18..23 implementados (`gpu=0`,
CPU-only), mini-header/filtros delta/bcj/shuffle e API C preservados;
`THIRD_PARTY_NOTICES.md` atualizado. Robustez: Brotli streaming rejeita
truncado/extra; bzip2 streaming valida fim/consumo; LZMA valida props/dict
(<=64 MiB)/tamanho/consumo; xz valida CRC/padding/index/footer/checks, aceita
multi-bloco e filtros internos Delta/BCJ x86 antes do LZMA2 (rejeita outros);
PPMd valida header/fim/consumo/memoria (<=64 MiB); ZPAQ captura
`libzpaq::error` como excecao, limita memoria declarada (512 MiB), valida
tamanho/SHA1 e a assinatura de 13 B por bloco (rejeita lixo/bytes extras e
aceita blocos concatenados). `tests/test_codecs_alto.py` (15a suite) valida
registry/API C, roundtrip/formato em todas as amostras, niveis, filtros,
`max_out`, 11 truncamentos por codec, corrupcoes, byte extra nos 6 codecs
(inclusive ZPAQ e streams das referencias), xz multi-bloco e filtros
Delta/BCJ x86 (+start offset) e rejeicao de ARM, ZPAQ multi-bloco (>64 KiB), interop
nos dois sentidos em todas as amostras com `lzma`/`bz2` da stdlib (xz com
checks None/CRC32/CRC64/SHA256) e `brotli` opcional (localmente presente),
alem de CLI `.gpurar`/`codec`/JSON/progresso/erros; `fuzz_target.cpp` cobre 26
codecs (Ondas 0+1+2+3) com ASan ok. Medido no mesmo dataset 4 MiB misto na CLI
(CPU, mediana de 7, chunk 1 MiB): brotli nv6 140,5/144,4 (razao 13,60x); brotli
nv11 6,5/145,3 (razao 13,60x); lzma nv6 38,0/115,5 (razao 13,38x); lzma2 nv6
38,1/147,8 (razao 13,53x); bzip2 nv9 6,7/79,3 (razao 13,25x); ppmd nv3
37,7/34,0 (razao 13,11x); zpaq nv3 17,0/13,9 (razao 13,50x); detalhes e tabela
completa em `docs/resultados.md`. Limitacoes: codecs Onda 3 CPU-only; xz no
encode emite 1 bloco LZMA2 puro por chunk (sem filtros internos do xz no
encode; decoder le Delta/BCJ x86); PPMd usa var.I com header proprio; ZPAQ em
interpretador `NOJIT`; Python CLI/daemon/GUI ainda nao expoem os codecs novos
(Onda 5); release local nao regenerada.

**Onda 4 - formatos legados e contêineres (concluida em 2026-12-21: LZH/LHA,
.Z, gzip, containers standalone, tar/untar e leitura ZIP bzip2/LZMA/Zstd)**:
`native/third_party/lhasa/` (lhasa 0.4.0, ISC) + `native/gpurar_codecs_onda4_impl.h`
+ `native/gpurar_container_api.h`. Codec **28 lzh**: decoder lhasa para
`-lh0-..-lh7-`, `-lhx-`, `-lk7-`, `-lz4-`, `-lz5-`, `-lzs-`, `-pm0-..-pm2-` e
encoder proprio `-lh5-` (LZ77 16 KiB + Huffman por bloco) com fallback
`-lh0-` em arquivo LHA level 0 de um arquivo (`dados`, CRC16, terminador NUL);
decoder exige arquivo regular unico, valida CRC16/tamanho e rejeita extras
nao-padding. API C de conteineres standalone (IDs 1..11): gzip, bzip2, xz,
lzma, zstd, brotli, lz4 frame, lzfse, .Z (compress/LZW proprio), zpaq e lzh,
com `container_detectar` por magic, `container_comprimir/descomprimir`,
limites `max_out` e rejeicao de extras/truncamentos/corrupcoes detectaveis;
gzip aceita FEXTRA/FNAME/FCOMMENT/FHCRC e membros concatenados; `.Z` validado
por encoder Python de referencia e `gzip -dc`. ZIP leitura: `gpurar/zipmod.py`
(`ler_zip`/`ler_zip_gpu`) e CLI Rust `unzip` leem metodos 12 (bzip2), 14 (LZMA)
e 93 (Zstd, com fallback nativo em Python 3.12), validando CRC32/tamanho e
rejeitando criptografia/metodo desconhecido/caminho inseguro. CLI Rust ganhou
`container <compress|decompress>` (`--formato auto|nome`, JSON/niveis) e
`tar`/`untar` ustar com gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse (extracao
segura: rejeita `..`, absolutos, symlink/hardlink/dispositivo/PAX/GNU
longname, checksum invalido e lixo apos blocos finais; aplica `--limite-mib`).
`tests/test_formatos.py` (16a suite) valida registro/API, LZH roundtrip/
fixtures historicas/truncamentos, `.Z`, os 11 conteineres contra referencias
Python opcionais (gzip/bz2/lzma/xz/zstandard/brotli/lz4), gzip flags/membros,
ZIP 12/14/93 no Python e Rust, tar/untar + seguranca/limites e CLI JSON/erros;
**16 suites Python verdes**, `cargo test --release` 3 ok e fuzz/ASan ampliado
para 27 codecs + 11 conteineres. Limitacoes: CPU-only; `.Z` sem checksum;
encoder LZH so LH5/LH0 de arquivo unico; xz standalone um stream (multi-bloco;
encode 1 bloco LZMA2/chunk CRC64); LZFSE/Zstd sem checksum externo podem nao
detectar alteracoes que permanecam streams validos; tar nao preserva
uid/gid/permissoes/mtime na extracao; CAB entregue (leitura NONE/MSZIP; Quantum/LZX
rejeitados) e 7z fase 1 entregue (list/extract Copy/LZMA/LZMA2/BCJ/Delta/PPMd7;
criptografado rejeitado; binario `un7z` + CLI Python `un7z` + GUI/desktop).
Python CLI/daemon/GUI ainda nao expoem os codecs/conteineres novos (Onda 5);
release local nao regenerada.
**Onda 5 - produto e hardening (concluida em 2026-12-21)**: `gpurar/codecs.py`
(wrapper ctypes do catalogo/API C para codecs, frames, conteineres e `.gpurar`
nativo), perfis **rapido**=LZ4 (nivel 0), **equilibrado**=Zstd (nivel 3) e
**maximo**=LZMA2 (nivel 9) com overrides de `--algoritmo/--nivel/--filtro`;
CLI Python ganhou `codecs`, `codec`, `container`, `--perfil/--motor`, limites
`--limite-mib` em decompress/inflate/unzip, progresso em zip/unzip e JSON com
`codec/nivel/filtro/perfil`; daemon ganhou os comandos/parametros e
cancelamento nativo cooperativo (`gpurar_core_cancelar`/`gpurar_cuda_cancelar`
+ flag atomica entre chunks); GUI Tk ganhou seletores de perfil/algoritmo/
nivel/filtro/limite e log com codec; GUI Tauri remapeou perfis e ampliou o
seletor de algoritmos (1..30) com nivel/filtro; CLI Rust ganhou
`compress --perfil`. Empacotamento validado (`MANIFEST.in` com headers/C/
vendorizados; wheel 3.128.673 B e sdist 5.102.576 B; release local regenerada).
`tests/test_produto.py` (17a suite) cobre wrapper, CLI Python/daemon/GUI,
perfis, progresso, limites, cancelamento nativo e ZIP 12/14/93; **17 suites
Python verdes**, `cargo test --release` 3 ok, fuzz/ASan ok. Benchmark
comparativo in-process com referencias Python em `docs/resultados.md`.
Limitacoes: codecs novos seguem CPU-only no wrapper/container; perfis sao
presets fixos; CAB/7z fase 1 entregues (CAB NONE/MSZIP; 7z leitura faseada) -
criptografia/Quantum/LZX/BCJ2 complexos seguem fora; kernels CUDA para codecs
modernos ficam para decisao futura.

**Backlog de hardening (pos-Onda 5, 2026-12-21)**: paridade Python do
`tar`/`untar` ustar da CLI Rust via `gpurar/tarmod.py` e subcomandos
`tar`/`untar` na CLI Python, daemon JSON-RPC e GUI Tk (escrita ustar com
checksum e dois blocos finais; extracao segura que rejeita traversal,
caminhos absolutos, symlink/hardlink/dispositivo/PAX/GNU longname, checksum
invalido, truncamento e lixo apos o trailer, aplicando `--limite-mib`;
formatos tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse com `auto` por
extensao/magic e progresso). `native/fuzz_target.cpp` passou a gerar
sementes validas dos 11 conteineres standalone e mutacoes/truncamentos
delas no ASan/libFuzzer. `tests/test_hardening.py` (18a suite) cobre
tar/untar Python/GUI/daemon, casos maliciosos, interop `tarfile` e smoke de
packaging; **18 suites Python verdes** e fuzz/ASan ok.

**Onda CUDA moderna 1 - LZVN (25) em lote (concluida em 2026-12-21)**: GPU
em lote de **LZVN (ID 25)** em `native/gpurar_cuda.cu`. Descompressao:
`dev_parse_lzvn_tokens` interpreta o stream LZVN do vendor (`sml_l`/`lrg_l`,
`sml_d`/`med_d`/`lrg_d`/`pre_d`, `sml_m`/`lrg_m`, `nop` e EOS de 8 bytes
exato) e reaproveita o pipeline paralelo de tokens/pointer jumping
(`k_fill_lz_parents`/`k_jump_lz`/`k_gather_lz`), com saida byte-identica;
erros/truncamentos caem no fallback CPU. Otimizacoes: pointer jumping de 4
passos por rodada (4^r) com parada adaptativa, buffers de dispositivo
persistentes entre chamadas/grupos e grupos de ate 256 chunks/16 MiB.
Compressao: chunks <=64 KiB usam `k_encode_lzvn_chunks` (1 thread/bloco,
hash table de 8192 buckets `uint16_t` em shared memory, matches 4..258,
janela 65535, emissor LZVN inline) em uma unica chamada; chunks >64 KiB
usam o matcher LZ77 CUDA (`min_len=4`, `max_len=258`, cadeia 64) + emissor
`codec_lzvn_body_from_matches` (literais embutidos, `sml_d`/`lrg_d`,
`pre_d`/`sml_m`/`lrg_m`, EOS). Stream LZVN valido, nao byte-identico ao
vendor: ~5-9% maior em chunks pequenos (tradeoff do kernel sequencial) e
~0,2-0,3% em 1 MiB. Hooks em `gpurar_compress_cpp`/`gpurar_decompress_cpp`,
CLI Rust `compress`/`decompress --motor cuda --algoritmo lzvn` e registro
`gpu=1` no ID 25. `gpurar/codecs.py` passou a aliasar os simbolos
`gpurar_cuda_*` para `gpurar_core_*`, corrigindo `usar_cuda=True`.
Benchmark in-process (4 MiB misto, mediana de 7, API C, chunk 32 KiB/64 KiB/
1 MiB): GPU comprime 235-240/158/150-154 MiB/s (CPU 139-141/147/146-147) e
descomprime 282-290/281-286/259-267 MiB/s (CPU 328-341/327-341/331). Testes
novos em `tests/test_codecs_modern.py` (GPU LZVN, chunks 32/64/128 KiB) e
`test_produto.py` (wrapper `usar_cuda=True`). Demais codecs modernos
(Zstd/Brotli/LZMA/LZHAM/PPMd/ZPAQ/Density) seguem CPU-only (sequenciais em
range/entropia/modelo/estado).

**Onda CUDA moderna 2 - filtros e CRC em GPU (concluida em 2026-12-21)**:
kernels CUDA em `native/gpurar_cuda.cu` para filtros reversiveis **delta**
(encode paralelo; decode por `cub::DeviceScan::InclusiveSum<uint8_t>`),
**shuffle4** (transposicao por tile em shared memory) e **BCJ x86**
(compactacao de candidatos E8/E9 + CUB scan + selecao gulosa no host +
kernel de transformacao por match) e para **CRC32** (zlib, tabela
`0xEDB88320`) e **CRC64** (CRC-64/XZ, `0xC96C5795D7870F42`) com kernels
de segmentos de 512 B em shared memory + combinacao GF(2) (matriz fixa de
512 B e combine generico na cauda). API C: `gpurar_cuda_filtro_gpu`,
`gpurar_cuda_crc32_gpu`, `gpurar_cuda_crc64_gpu`. Integracao por hooks nas
builds CUDA: `codec_aplicar/reverter_filtro_otimizado` (codecs modernos,
buffers >=256 KiB), `gpurar_xz_digest` (CRC32/CRC64 >=256 KiB, usado no
xz/LZMA2 default) e `crc32_buf` (CRC32 >=256 KiB, inclui chunks `.gpurar`
grandes e API `crc32`). SHA-256 permanece CPU (sequencial). Benchmark 4 MiB
(API C, CPU x GPU com H2D+D2H): delta 1474 -> 1585 MiB/s, BCJ 1325 -> 1558,
shuffle 1995 -> 1618 (CPU mais rapido em buffer host), CRC32 541 -> 2500-4630
e CRC64 548 -> 2926 MiB/s (4,5-8,6x e 5,3x). Em `.gpurar` LZVN chunk 1 MiB
a descompressao GPU caiu para ~9,7 ms (405-413 MiB/s) contra 12,8 ms
(311 MiB/s) do CPU na mesma rodada. Testes CUDA novos em
`tests/test_codecs_modern.py` (filtros e CRC32/CRC64 contra referencias
Python/zlib; CRC64 check `123456789` = `0x995DC9BBDF1939FA`) e
`tests/test_produto.py` (Zstd filtros GPU = CPU bytes identicos, xz/LZMA2
CRC64 GPU = CPU e stdlib `lzma`, xz+BCJ e `.gpurar` chunk 1 MiB). **18
suites Python verdes**. Limitacoes: filtros em buffer host sao limitados
por H2D/D2H (delta/BCJ leve ganho, shuffle ~20-40% mais lento que CPU;
so ativam com CUDA opt-in); BCJ cai no CPU com >~12,5% de bytes E8/E9;
SHA-256 segue CPU.

**Onda CUDA moderna 3 - fusao de filtros e CRC no lote LZ (concluida em 2026-12-21)**:
compressao LZVN <=64 KiB passou a aplicar delta/BCJ/shuffle no
dispositivo (`filtro_aplicar_chunks_dev`: kernel delta por chunk, BCJ
ciente de fronteiras e shuffle por chunk) e codificar direto do buffer
filtrado, sem `filt_buf`/H2D-D2H extra; descompressao de todos os codecs LZ
em lote (LZ4/Snappy/LZF/LZFX/LZVN) reverte filtros no dispositivo antes do
D2H (delta uniforme com `cub::DeviceScan::InclusiveSum` + correcao por job,
BCJ layout batch com offsets/tamanhos por job, shuffle por job). O CRC32 de
todos os chunks tambem foi fundido: `crc32_chunks_gpu_host` com segmentos
de 512 B em um kernel e combinacao GF2 por chunk (`k_crc32_segs_desc`),
usado na compressao e na verificacao em lote da descompressao. Resultados
(4 MiB, API C): no dataset misto padrao, chunk 32 KiB GPU 324 MiB/s comp e
461-502 MiB/s decomp (CPU 112/305); com filtros em 32 KiB GPU 280-372 comp
e 332-460 decomp (CPU 86-126/251-317). Testes em `test_codecs_modern.py`
(filtros fundidos delta/BCJ/shuffle + CPU->GPU revert), `test_codecs_lz.py`
e `test_produto.py`; **18 suites verdes**. Limitacoes: fusao de filtro na
compressao so em LZVN <=64 KiB (demais streams montados no host ainda
filtram na CPU); shuffle/misto na descompressao usa kernel por job; BCJ
cai no CPU com >~12,5% de E8/E9; em 1 MiB com o dataset filtrado a
descompressao GPU ficou atras do CPU por custo do parser/pointer jumping;
SHA-256 permanece CPU.

**Onda CUDA moderna 4 - fusao de filtro na compressao LZ4/Snappy/LZF/LZFX e
LZVN >64 KiB (concluida em 2026-12-21)**: `gpurar_compress_cpp` agora passa a
entrada original + `filtro` ao lote CUDA (sem `filt_buf` host) para todos os
codecs LZ; `filtro_aplicar_chunks_dev` filtra por chunk no dispositivo,
`gpurar_lz77_greedy_dev` (novo export de `lz77_native.cu`) roda o pipeline
LZ77+CUB sobre o buffer de dispositivo sem copiar cada chunk e o conversor
de matches usa uma copia D2H unica dos bytes filtrados (ou nenhuma no LZVN
<=64 KiB, que codifica direto no dispositivo). Testes novos em
`test_codecs_lz.py` (12 casos LZ4/Snappy/LZF/LZFX x delta/BCJ/shuffle,
validados contra decoders Python e `filtro_enc/dec`). Medido em 4 MiB com
chamadas E8/E9, chunks 32 KiB (CPU x GPU, MiB/s): lz4 delta 195,9 x 32,8 /
BCJ 211,7 x 41,0 / shuffle 206,5 x 30,4; snappy 317,6 x 39,3 / 266,2 x 40,4 /
254,7 x 30,3; lzf 202,0 x 32,6 / 155,9 x 33,0 / 166,1 x 25,8; lzfx 202,5 x
36,1 / 164,2 x 36,2 / 179,4 x 27,3; lzvn <=64 KiB 91,3 x 346,8 / 77,2 x
300,1 / 70,1 x 259,5. Limitacoes: LZ4/Snappy/LZF/LZFX continuam dominados
pelo matcher LZ77+CUB por chunk (GPU ~5-8x mais lenta em 32 KiB; auto segue
CPU) e ainda ha uma copia D2H unica do buffer filtrado para montar
literais/stream no host nesses quatro codecs e no LZVN >64 KiB.

**Onda CUDA moderna 5 - matcher/encoder sequencial em GPU para LZ4/Snappy/
LZF/LZFX <=64 KiB (concluida em 2026-12-21)**: `k_encode_lz_chunks<ALG>`
substitui o pipeline LZ77+CUB por chunk nesses codecs: 1 thread/bloco
(256 threads so inicializam a tabela), hash table de 8192 buckets
`uint16_t` em shared memory, hash de 4 bytes, candidato mais recente,
matches >=4 e emissores no dispositivo para LZ4 block, Snappy block e
LZF/LZFX; filtros delta/BCJ/shuffle continuam fundidos no dispositivo e a
saida e copiada uma vez. Em 32 KiB a compressao GPU passou a superar o CPU
(MiB/s, CPU -> GPU): lz4 244-212-184 -> 326-350-284; snappy 304-263-255 ->
305-321-331; lzf 218-198-200 -> 351-390-331; lzfx 219-195-197 -> 391-391-304;
lzvn 124-111-107 -> 354-344-274 (filtros delta/BCJ/shuffle). Em 64 KiB
LZF/LZFX/LZVN seguem mais rapidos e LZ4/Snappy ficam ~1,2-1,5x atras
(64 blocos); chunks >64 KiB seguem no CUB. Streams LZ4 ~3% e LZF/LZFX/LZVN
~10% maiores que o CPU (Snappy ~igual). **18 suites verdes** com os testes
de `test_codecs_lz.py` (decoders Python de referencia).

**Onda CUDA moderna 6 - otimizacao de 64 KiB e razao do encoder
sequencial (concluida em 2026-12-21)**: para chunks >32 KiB, Snappy/LZF/
LZFX usam `k_encode_lz_chunks_split<ALG>` (2 threads/bloco, tabela
8192 buckets por metade, 32 KiB shared) e concatenam as metades no host
(LZF/LZFX diretamente; Snappy com varint unico no inicio), o que e valido
porque os tags sao auto-delimitados. LZ4 nao permite concatenar blocos
independentes, entao em 64 KiB segue em 1 thread com tabela de 16384
buckets (`<3,14>`). LZF/LZFX passaram a usar hash de 3 bytes (matches >=3).
Benchmark 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/shuffle): lz4 235->184 /
187->188 / 186->184; snappy 288->262 / 246->247 / 232->248; lzf 199->277 /
171->236 / 175->263; lzfx 207->295 / 178->268 / 174->252; lzvn 111->198 /
86->192 / 87->182. Em 32 KiB a GPU segue 1,1-3,8x a frente. Testes agora
cobrem 32 e 64 KiB x 4 codecs x 4 filtros em `test_codecs_lz.py` (32
casos, decoders Python de referencia). **18 suites verdes**.

**Onda CUDA moderna 7 - razao do encoder sequencial GPU (concluida em
2026-12-21)**: atualizacao da tabela hash dentro dos matches (passo 4) em
LZ4/Snappy/LZF/LZFX/LZVN, remocao do limite de 258 bytes em LZ4 e LZVN
(matches longos em um unico token) e LZVN com 16384 buckets em 64 KiB
(`k_encode_lzvn_chunks<SHIFT>`). Streams GPU vs CPU (~4 MiB, none/delta):
lz4 -4,4%/-3,2% (32 KiB) e -4,1%/-2,0% (64 KiB); snappy -2,0%/-1,0% e
0,0%/+1,7%; lzf/lzfx -3,0%/-2,9% e -0,9%/-2,3%; lzvn +0,1%/+2,9% e
+0,1%/+3,1%. Em 32 KiB a GPU segue 1,2-3,2x a frente; em 64 KiB LZF/LZFX/
LZVN ficam ~1,5-2x a frente e LZ4/Snappy ~1,2-1,5x atras. Testes de
`test_codecs_modern.py` cobrem filtros LZVN em 32 e 64 KiB. **18 suites
verdes**.

**Onda CUDA moderna 8 - velocidade em 64 KiB (concluida em 2026-12-21)**:
LZ4 em 64 KiB passou a usar split em 2 warps com tabela da segunda metade
pre-preenchida em paralelo com as ultimas posicoes da primeira (`atomicMax`
em 4096 buckets) e merge dos streams no host (prefixo de A + token
combinado + resto de B); Snappy/LZF/LZFX usam warps distintos (threads 0 e
32) para as duas metades. Benchmark 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/
shuffle): lz4 270->277 / 225->295 / 229->247; snappy 326->282 / 259->281 /
277->301; lzf 230->362 / 196->311 / 190->289; lzfx 212->313 / 202->290 /
198->291; lzvn 115->191 / 111->186 / 114->181. Tamanhos 64 KiB (none/delta)
vs CPU: lz4 -3,6%/-1,6%, snappy 0,0%/+1,7%, lzf/lzfx -0,9%/-2,3%, lzvn
+0,1%/+3,1%. Testes de borda do LZ4 split (1..131073 B) em
`test_codecs_lz.py`. **18 suites verdes**.

**Onda CUDA moderna 9 - velocidade do LZVN 64 KiB (concluida em
2026-12-21)**: LZVN 64 KiB passou a usar split em 2 warps (`threads 0 e 32`)
com tabelas de 4096 buckets por metade; a tabela da 2a metade e
pre-preenchida em paralelo (`atomicMax` em `uint32`) com as ultimas
posicoes da 1a metade e o host concatena o stream de A sem EOS de 8 bytes +
stream de B (literais nao usam `d_prev`; o 1o match explicito de B o
sobrescreve). Velocidade 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/shuffle):
lzvn 132->281 / 100->282 / 112->255 (subiu de ~181-191; 2,1-2,8x o CPU).
Tamanhos 64 KiB (none/delta) vs CPU: lzvn +0,6%/+3,7%. Testes de borda
(1..131073 B) e filtros em `test_codecs_modern.py`. **18 suites verdes**.

**Onda CUDA moderna 10 - descompressao em lote (concluida em 2026-12-21)**:
tokenizacao no host em paralelo (ate 8 threads) para grupos <=32 chunks
(reutilizando `dev_parse_*` como `__host__ __device__`) + upload assincrono
de tokens; indice de tokens por bucket de 64 B no `k_fill_lz_parents`
(remove busca binaria por byte); `k_jump_lz` salta raizes; reversao shuffle4
em lote num unico launch (`k_filtro_shuffle4_dec_jobs`); D2H direto por job
em grupos pequenos. Benchmark intercalado old -> new (4 MiB, 5 codecs x 4
filtros): 32 KiB 429->462 MiB/s (+8%), 64 KiB 392->412 (+5%), **1 MiB
256->411 MiB/s (+61%)**. Destaques 1 MiB: lz4 none 360->452, lz4 shuffle
263->423, snappy shuffle 237->444, lzf shuffle 191->409, lzfx shuffle
186->392, lzvn none 257->411. **18 suites verdes**.

**Produto Python - codecs modernos e conteineres no CLI/daemon/GUI Tk
(concluido em 2026-12-21)**: `codec` e `container` da CLI Python agora
aceitam `--device/--motor` (`auto`/`cpu`/`cuda`, repassando `usar_cuda` ao
wrapper e reportando `device`/`motor`). A GUI Tk ganhou operacoes
**Comprimir/Descomprimir (codec)** (payload ou frame LZ4/Snappy) e
**Comprimir/Descomprimir (conteiner)**, seletor **Formato conteiner/TAR**
(`auto`, `tar`, `gzip`, `bzip2`, `xz`, `lzma`, `zstd`, `brotli`, `lz4`,
`lzfse`, `z`, `zpaq`, `lzh`), checkbox de frame, lista de algoritmos do
catalogo, propagacao de `formato/nivel/limite/device` para codec/container/
tar/untar, sugestao de extensoes e log detalhado. Testes novos em
`tests/test_produto.py`. **18 suites verdes**.

**Desktop Tauri - codecs modernos, conteineres e TAR (concluido em
2026-12-21)**: `jobs.rs` ganhou operacoes `codec_compress/decompress`
(payload/frame LZ4/Snappy), `container_compress/decompress` (`--formato`) e
`tar`/`untar` (`--formato`, `--nivel`, `--limite-mib`), com validacao de
formato/frame/algoritmo. A GUI ganhou essas operacoes no modo de adicao
(TAR agrupa arquivos como ZIP), seletor **Formato conteiner/TAR**
(`auto/tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse/z/zpaq/lzh`), checkbox
**Frame LZ4/Snappy**, lista completa de algoritmos (inclui LZFX 9, LZRW 15,
LZP 16, LZVN 25, Huffman 29), deteccao automatica por extensao (`.tar.*`,
`.codec`/`.frame`, conteineres), sugestao de saida e log com formato/motor.
`cargo test --release` 3 ok (roundtrip real via CLI de codec/container/tar/
untar), `node --check` ok. Release local regenerada.

**Assinatura Authenticode e instaladores Windows (concluido em 2026-12-21)**:
release completa regenerada com **Tauri NSIS** (`gpu-rar_0.2.0_x64-setup.exe`,
2,57 MB), **Tauri MSI** (`gpu-rar_0.2.0_x64_en-US.msi`, 4,27 MB) e **Inno Setup**
(`gpurar-desktop-setup-0.2.0.exe`, 4,38 MB), alem de wheel/ZIPs/CHANGELOG/
SHA256SUMS. Pipeline Authenticode validado com certificado self-signed
temporario em copias de NSIS, MSI, Inno e `gpurar-desktop.exe` (signtool
SHA256 + timestamp, verificacao por `Get-AuthenticodeSignature` e remocao do
certificado). A release sai sem assinatura por nao haver certificado de CA no
ambiente; definir `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD` e rodar
`tools/gerar_release.ps1` assina todos os `.exe`/`.msi`.

**CAB (MS-CAB) NONE/MSZIP - leitura (concluido em 2026-12-21)**: novo comando
`uncab` (Python + Rust CLI) extrai CABs com compressao NONE (0) e MSZIP (1,
Deflate por bloco CFDATA com assinatura CK), rejeitando explicitamente Quantum
(2) e LZX (3, Faixa B) e cabinets multi-volume. Validacao de assinatura/versao/
offsets/tamanhos/nomes seguros e limite de saida (`--limite-mib`). GUI Tk com
operacao "Extrair CAB"; desktop Tauri com `uncab` mapeado. `tests/test_cab.py`
cobre NONE/MSZIP/reserve, erros (LZX/Quantum/truncado/assinatura/limite/
traversal), `ops.op_uncab` e CLIs Python/Rust.

## Etapas implementadas

| Etapa | O que faz | Estratégia paralela |
|---|---|---|
| `rle` | run-length encoding | detecção de fronteiras + prefix-sum |
| `bitpack4` | empacotamento de valores de 4 bits | shifts/OR vetorizados |
| `delta_zigzag` | diferenças + mapeamento de sinal | `cumsum` |
| `shuffle4` | byte-transpose (estilo Blosc) | transpose de memória |
| `bwt` | Burrows-Wheeler transform | prefix-doubling circular + sort |
| `bwt+rle` | pipeline tipo bzip2 | BWT + RLE |
| `bwt+rle+huf` | pipeline antigo do protótipo | BWT + RLE + Huffman |
| `bwt+mtf+rle+huf` | pipeline bzip2-like (usado pelo `.gpurar`) | BWT + MTF + RLE + Huffman |
| `mtf` | move-to-front em blocos | encode: matriz de últimas ocorrências (`cummax`); decode: scan de permutações (Weißenberger & Schmidt, ICPP'24) |
| `huffman` | entropia | tabela canônica + gap array (decodificação paralela) |
| `rans` | entropia (ANS) | rANS intercalado: uma lane por bloco, renormalização vetorizada |
| `lz77` | dicionário LZ | matching paralelo por hash + seleção disjunta por ponto fixo (`cummax`) |
| `bwt` (inversa) | reconstrução | list-ranking por pointer doubling, O(log n) passos |

O MTF e a BWT são limitados por tamanho no benchmark (`--max-mtf-mib`,
`--max-bwt-mib`): são as etapas de maior custo assintótico. A inversa do MTF
tem duas versões: `mtf_decode` (paralela, ganha ~11–14x na GPU) e
`mtf_decode_serial` (referência sequencial, mais rápida na CPU).

Baselines de CPU nativos: `zlib` (sempre), `brotli`, `zstd` e `lz4` (se
instalados).

O kernel CUDA nativo do rANS (`native/rans_native.cu`, DLL via nvcc) sai de
~4–6 MiB/s (rANS em primitivas torch na GPU) para **~1,1–2,3 GiB/s
comprimindo e ~1,2–2,0 GiB/s descomprimindo** ponta a ponta (8 MiB, com
H2D/D2H incluídos) - ~200–415x / ~300–510x sobre o torch GPU. O kernel em si
faz ~9–14 GB/s comprimindo e ~7–8 GB/s descomprimindo, ainda ~3x e ~8x
atrás do nvCOMP ANS (só kernel). Detalhes, evolução v1→v2→v3 e breakdown em
`docs/resultados.md`.

**ZIP/Deflate** (`gpurar/deflate.py`, `gpurar/zipmod.py`,
`native/inflate_native.cu`, `native/lz77_native.cu`, `native/lz77_cpu.cpp`,
`native/deflate_pack.cu`): encoder Deflate padrão (RFC 1951) com LZ77 guloso
paralelo de **cadeia profunda (C=128, chunk 1 MiB)** — motor **nativo CUDA**
(hash + `cub::DeviceRadixSort`, lazy opcional/`max_lazy`/`too_far`, seleção
por potências de ponteiros/list ranking; idêntico ao torch) e **nativo de CPU**
(C++ com o mesmo algoritmo, para o default profundo ser viável na CPU) — +
**montagem de tokens e bit-packing nativos** (CUB scan, histogramas atômicos,
offsets + `atomicOr` em palavras de 32 bits, tokens de até 64 bits; idêntico
ao caminho torch) + **escolha por bloco entre Huffman dinâmico, fixo e
stored**, validado pelo `zlib`/`zipfile`; `escrever_zip`/`ler_zip`/
`ler_zip_gpu`. Razões em 1 MiB: texto **5,33**, json **8,39**, logs **7,18**,
dna **3,42**, aleatório **1,00** — **0,5–5% do zlib6** (5,36/8,59/7,54/3,49)
e bem à frente do nvCOMP gzip. Com o pipeline nativo o encoder GPU faz
**8–9 ms/MiB (108–127 MiB/s)**: supera o zlib6 em texto (3,4x), dna (6,5x) e
aleatório (2,5x) e fica 1,1–1,15x atrás em json/logs; a CPU nativa (mesmo
algoritmo) leva 147–576 ms/MiB (20–64x mais lenta que a GPU).
Com **`parsing="otimo"`** (DP com custos de Huffman; matching gera a fronteira
de Pareto na GPU — 12–14 ms/MiB — e o DP sequencial roda em C++ na CPU, 3
iterações, poda default `podar=3` dos comprimentos por segmento) a razão sobe
para **5,72 / 9,83 / 8,82 / 3,60** — **+4% a +17% acima do zlib6** e +5% a
+23% sobre o nosso guloso — custando **45–59 ms/MiB** em texto/json/logs
(~76 ms em dna) na GPU e 152–637 ms/MiB na CPU. `podar=0` é o DP exato
(5,73 / 9,88 / 8,90 / 3,60 a 77–89 ms/MiB) e `iteracoes=2` é o modo rápido
(5,70 / 9,76 / 8,73 / 3,59 a 36–59 ms/MiB). Os bytes são idênticos
entre CPU e GPU; o default continua `parsing="guloso"`, `parsing="otimo"` é
opt-in. Em arquivos com vários chunks o DP roda em paralelo por chunk
(`workers`, até 8 threads, pipeline GPU↔CPU): em 8 MiB fica **2,3–3,1x mais
rápido na GPU** (164–213 ms, ~21–27 ms/MiB) e 4,7–5,2x na CPU, com saída
byte-idêntica à sequencial. O mesmo `workers` paraleliza o LZ77 nativo de CPU
no modo guloso (8 MiB: 2,5–4,6 s → 0,49–0,84 s, 5,0–5,6x).
No decode, o inflate CUDA (1 thread por entrada; tabelas de lookahead 9/8 bits, bit-reader de 64 bits, Huffman fixo
em shared memory) lê ZIPs reais (dynamic/fixed/stored): DLL (kernel +
H2D/D2H) **5,6 ms para 8 MiB em 2048 entradas de 4 KiB (1418 MiB/s)**;
wrapper otimizado (numpy/buffer reutilizável/memoryview) 5,6–7,7 ms e
`ler_zip_gpu` (parse direto do diretório central em ~2,6 ms + streams
passadas por offset dentro do próprio blob ZIP, sem fatiar/concatenar)
**8,6–10,2 ms** em texto/json/dna/aleatório — ~4x mais rápido que o `zipfile`
CPU e à frente do loop `zlib.decompress` em Python (10,1–14,7 ms) nos dados
compressíveis. Em 8192 entradas de 1 KiB, DLL **4,1 ms (1934 MiB/s)** e
wrapper 8,5 ms (3,9x o loop zlib). Perde para o zlib direto em dados
incompressíveis (blocos stored) e é serial em stream única (0,86 s vs 6 ms).

Com o formato de arquivo (`gpurar/arquivo.py`, versão 2), cada chunk é
comprimido independentemente com o pipeline bzip2-like
`bwt -> mtf -> rle -> huffman`, com CRC32 por chunk; se comprimir não
compensar, o chunk é gravado cru (o arquivo nunca expande). O pipeline antigo
`bwt -> rle -> huffman` continua legível (alg 1). Na descompressão a inversa do
MTF é a paralela (scan de permutações) na GPU e a sequencial na CPU.
Resultados ponta a ponta em `docs/resultados.md`.

## Limitações do protótipo

- A BWT é limitada por tamanho (`--max-bwt-mib`), pois é O(n log n) rodadas de
  sort; o MTF é limitado a 2 MiB (`--max-mtf-mib`).
- No harness, o mesmo algoritmo roda nos dois dispositivos; kernels CUDA
  nativos (ex.: nvCOMP, e o rANS em `native/`) são bem mais rápidos que
  primitivas genéricas.
- A inversa paralela do MTF na CPU é mais lenta que a serial (use
  `mtf_decode_serial` fora da GPU).
- O kernel CUDA nativo do rANS é um módulo isolado (`gpurar/native.py`), ainda
  fora do pipeline do `.gpurar`; o kernel fica ~3x/~8x atrás do nvCOMP ANS
  (só kernel) e o ponta a ponta é limitado por H2D/D2H (~10–15 GB/s).

## Próximos passos

- Integrar o rANS nativo ao `.gpurar` (ou a um modo rápido) e otimizar o
  kernel (recíproco no lugar da divisão, compactação em kernel).
- Kernel CUDA nativo para LZ (matching) e para o MTF.

## Licença

[MIT](LICENSE) © 2026 Gil Cleber Barboza. Consulte também [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) para componentes vendorizados.
