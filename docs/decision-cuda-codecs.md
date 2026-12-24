# Decisão: kernels CUDA para os codecs modernos (Zstd, Brotli, LZMA, bzip2, PPMd…)

Data: **2026-12-23**. Status: **opção C implementada (bzip2, BWT na GPU)**; A segue como padrão para os demais codecs.

## Contexto

O que já é GPU no gpu-rar:

- alg1/alg2 (pipeline bzip2-like: BWT, MTF inverso, RLE, Huffman) em CUDA nativo;
- LZ4, Snappy, LZF, LZFX, LZVN (compressão/descompressão em lote, ondas 1–10);
- Deflate/ZIP (encoder vetorizado + inflate CUDA por entrada);
- filtros (delta/BCJ/shuffle) e CRC32 em GPU.

Os codecs modernos (Zstd 17, Brotli 18, LZMA 19, LZMA2 20, bzip2 21, PPMd 22,
ZPAQ 23, LZFSE 24, LZHAM 26, Density 27…) vêm de bibliotecas vendorizadas e são
**CPU-only** no wrapper/contêiner.

## O que “GPU para codec moderno” significaria

Duas metas muito diferentes:

1. **Plano B (barato)**: acelerar estágios isolados que já são paralelizáveis
   (pré-filtros, checksum, Huffman/rANS em lote de blocos independentes).
2. **Plano A (caro)**: escrever encoder/decoder GPU completos desses formatos,
   compatíveis com o bitstream do vendor.

## Matriz de viabilidade

| codec | estágio dominante | paralelismo | esforço | ganho esperado |
|---|---|---|---|---|
| Zstd | match finder + FSE/Huffman | médio (blocos independentes; entropia por bloco é sequencial) | alto | médio em lote grande |
| Brotli | contexto + Huffman | médio | muito alto | baixo/médio |
| LZMA/LZMA2 | range coder adaptativo | muito baixo (estritamente sequencial) | extremo | baixo |
| bzip2 | BWT + MTF + Huffman | alto no BWT; MTF/Huffman sequenciais | médio (BWT já existe) | médio |
| PPMd/ZPAQ | predição adaptativa | muito baixo | extremo | baixo |
| LZ4/Snappy | LZ | alto | já feito | — |

Observações:

- Descompressão de formatos vendor costuma ser **sequencial por bloco**; o
  paralelismo vem de muitos blocos independentes (arquivos/membros), exatamente
  o modelo “lote” que o gpu-rar já usa.
- Não é necessário bitstream idêntico ao vendor na compressão (o decoder do
  vendor precisa aceitar a saída), mas qualquer encoder GPU teria de reproduzir
  regras de formato (janelas, sequências, entropia) com precisão.
- PPMd/ZPAQ/LZMA adaptativos não têm paralelismo útil dentro de um stream.

## Opções

- **A. Não fazer (recomendado agora)**: manter os codecs modernos CPU-only e
  investir GPU onde o mapa é favorável (BWT/entropia em lote).
- **B. Plano B incremental**: quando houver demanda, adicionar apenas estágios
  paralelos isolados (ex.: Huffman/rANS de blocos independentes, checksums) com
  ganho medido antes de integrar.
- **C. bzip2 GPU**: reutilizar o pipeline BWT+MTF+Huffman existente para um
  encoder/decoder bzip2 em GPU (o formato é bem documentado e há base pronta).
- **D. Plano A para Zstd**: meses de trabalho; só com um objetivo de produto
  claro e benchmark que justifique.

## Recomendação

Seguir com **A** agora. Se o objetivo for demonstrar ganho GPU em codec
“moderno”, o caminho de melhor custo/benefício é **C (bzip2)**, porque o pipeline
bzip2-like já existe e o BWT é o estágio caro. Zstd/Brotli só com demanda real
(Plano B, estágios isolados).

## Critérios para retomar

- Um caso de uso concreto (arquivos grandes em lote) em que CPU seja o gargalo;
- benchmark A/B (CPU vendor vs estágio GPU) com ganho > 1,2x antes de integrar;
- testes de roundtrip contra o decoder do vendor e `--limite-mib` respeitado.

## Resultado (2026-12-23)

Implementado **C (bzip2)** de forma conservadora:

- `native/third_party/bzip2/blocksort.c`: hook opcional `GPURAR_BZIP2_GPU` em
  `BZ2_blockSort`; quando ativo, calcula o SA cíclico (BWT) na GPU e retorna,
  mantendo MTF/RLE/Huffman/CRC/headers do código vendor (stream bzip2 padrão).
- `native/gpurar_cuda.cu`: `bz2_bwt_sort_gpu`/`gpurar_bz2_gpu_bwt_hook` usa
  prefix-doubling + CUB `DeviceRadixSort::SortPairs`/`DeviceScan::InclusiveSum`;
  fallback CPU para `n < 256 KB` (evita overhead em blocos pequenos), bloco
  constante ou ausência de device CUDA.
- O hook é compilado apenas em `gpurar_cuda.dll`; `gpurar_core.dll` permanece
  CPU puro. `gpurar codecs` marca bzip2 como `gpu=1` (aceleração via CUDA).

Validação: roundtrip vs `bz2.decompress`/stdlib, CPU==GPU byte-idêntico em
casos normais (bloco periódico pode diferir por desempate, mas permanece
válido), truncamento/corrupção/`max_out`/`--limite-mib` cobertos em
`tests/test_codecs_alto.py`.

Benchmark A/B (Ryzen 7 5700X + RTX 3060, nível 9, mediana, warmup; script
`tools/bench_bzip2_gpu.py`):

| caso | 100 KB | 1 MB | 8 MB |
|---|---:|---:|---:|
| texto | 1,01x | 4,69x | 7,02x |
| log | 1,00x | 4,01x | 3,73x |
| json | 1,00x | 3,24x | 2,74x |
| código | 1,00x | 4,44x | 7,05x |
| aleatório | 1,00x | 1,21x | 1,09x |

Leitura: blocos <256 KB caem no CPU (sem regressão). Ganho claro (>1,2x) para
blocos grandes/compressíveis; aleatório grande fica ~neutro. Critério atendido
para o caso-alvo; A permanece para Zstd/Brotli/LZMA/PPMd/ZPAQ.
