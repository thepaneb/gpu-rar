# Resultados do benchmark CPU × GPU

Execução final em 20/12/2026, Windows, **NVIDIA GeForce RTX 3060 (12 GB, sm_86)**,
driver 621.40, `torch 2.14.1+cu130`, **1 thread de CPU**, mediana de 5
repetições. Datasets sintéticos determinísticos de 1 e 8 MiB; limites por
etapa: BWT 4 MiB, MTF 2 MiB, LZ77 1 MiB (etapas de maior custo assintótico).

Metodologia: o **mesmo código** (primitivas vetorizadas em `gpurar/kernels.py`)
roda nos dois dispositivos; tempos da GPU medidos com eventos CUDA e da CPU
com `perf_counter`. Throughput relativo aos bytes de entrada. As tabelas
completas são geradas em `results/resumo.md` a cada execução. (As seções do
MTF inverso paralelo e da comparação com o nvCOMP trazem medições dedicadas
feitas em 19–20/12.)

## Speedup agregado (mediana entre datasets e tamanhos)

| etapa | n | mediana | min | max |
|---|---|---|---|---|
| shuffle4 decode | 12 | **81.7x** | 10.3x | 135.9x |
| shuffle4 encode | 12 | **71.8x** | 11.0x | 116.1x |
| mtf decode (paralela) | 6 | **64.5x** | 61.3x | 85.6x |
| bwt encode | 6 | **37.0x** | 34.7x | 39.7x |
| bwt decode | 6 | **28.1x** | 21.2x | 42.3x |
| bwt+rle encode | 6 | **37.1x** | 30.8x | 41.8x |
| bwt+rle decode | 6 | **26.6x** | 21.1x | 32.2x |
| bwt+rle+huf encode | 6 | **19.6x** | 16.7x | 22.0x |
| bwt+rle+huf decode | 6 | **6.4x** | 5.6x | 8.4x |
| huffman encode | 12 | **17.0x** | 11.2x | 20.6x |
| huffman decode | 12 | **10.8x** | 2.1x | 25.0x |
| rans encode | 12 | **0.7x** | 0.6x | 0.9x |
| rans decode | 12 | **0.3x** | 0.2x | 0.5x |
| mtf encode | 6 | **18.4x** | 10.9x | 21.5x |
| mtf_serial decode (referência) | 6 | **0.9x** | 0.9x | 1.7x |
| lz77 encode | 6 | **6.3x** | 2.7x | 10.2x |
| lz77 decode | 6 | **1.0x** | 0.9x | 2.0x |
| delta_zigzag encode | 12 | **17.4x** | 0.5x | 23.1x |
| delta_zigzag decode | 12 | **17.0x** | 10.6x | 21.8x |
| bitpack4 encode | 12 | **9.3x** | 0.2x | 20.0x |
| bitpack4 decode | 12 | **11.8x** | 0.3x | 28.9x |
| rle encode | 12 | **12.6x** | 0.5x | 34.7x |
| rle decode | 12 | **5.2x** | 0.4x | 14.8x |

(Linhas `mtf` e `mtf_serial` só aparecem em 1 MiB: o MTF é limitado a 2 MiB por
padrão. O speedup é o do **mesmo algoritmo** nos dois dispositivos; para
comparar a melhor implementação em cada dispositivo, veja a seção do MTF
inverso paralelo.)

## Razões de compressão observadas

| codificador | texto | json | logs | dna | f32 | aleatório |
|---|---|---|---|---|---|---|
| `huffman` (ordem 0) | 1.79 | 1.76 | 1.51 | 4.00 | 1.15 | 1.00 |
| `rans` (ordem 0) | 1.81 | 1.78 | 1.52 | 4.03 | 1.15 | 1.00 |
| `lz77` (protótipo) | 1.00 | 1.60 | 3.49 | 1.00 | 1.00 | 1.00 |
| `bwt+rle+huf` (pipeline isolado, 1 bloco de 8 MiB) | **6.07** | **11.11** | **9.14** | 2.98 | 1.12 | 0.89 |
| `bwt+mtf+rle+huf` (formato `.gpurar`, chunks de 1 MiB, com fallback cru) | **5.25** | **9.37** | **7.46** | 2.38 | 1.00 | 1.00 |
| zlib (baseline CPU) | 5.36 | 8.59 | 7.54 | 3.49 | 1.14 | 1.00 |
| brotli (baseline CPU) | 4.72 | 9.40 | 7.94 | 3.40 | 1.75 | 1.00 |

## Análise

1. **A GPU vence nas etapas que mapeiam em `map`/`scan`/`sort`**: shuffle
   ~72–82x, MTF decode paralelo ~64x, BWT ~28–37x, Huffman ~11–17x, MTF
   encode ~18x, LZ77 matching ~6x (mediana 6,3x).
2. **O tamanho importa**: em 1 MiB alguns kernels ficam abaixo de 1x
   (bitpack, RLE) enquanto em 8 MiB as mesmas etapas chegam a 15–45x.
   Overhead de lançamento de kernel domina em dados pequenos: eles não pagam
   a ida à GPU.
3. **BWT é o destaque**: a inversa, que na CPU single-thread leva ~300 ms por
   MiB, roda em ~13 ms na GPU. Confirma a literatura: BWT é dominada por
   sort/permutação, o que a GPU faz bem quando o algoritmo é vetorizado.
4. **Huffman** (encode/decode paralelos via gap array): ~17x/~11x.
5. **rANS não ganhou na GPU** (encode 0,7x, decode 0,3x): a implementação
   intercalada em primitivas genéricas vira `n/N` rodadas com dezenas de
   kernels minúsculos; o overhead de lançamento domina na GPU enquanto a CPU
   executa o mesmo laço quase sem custo fixo. É a etapa que a literatura só
   acelera com kernel CUDA dedicado (como o nvCOMP ANS). O modelo é exato:
   razões batem com o Huffman e o round-trip passa.
6. **MTF**: encode paralelo ~18x (após vetorizar o ranking e usar layout
   `[A, B]` no `cummax`). A inversa, que antes era a referência serial
   (~0,9x), agora tem versão paralela (`mtf_decode`, scan de permutações -
   detalhes na seção própria abaixo): **~64x** no critério "mesmo algoritmo
   CPU x GPU" e **~12–14x** contra a melhor implementação em cada dispositivo
   (serial na CPU vs paralela na GPU). Uma inversa sequencial não é destino:
   o problema é expressável como composição de permutações.
7. **LZ77**: o matching paralelo acelera na GPU (6,3x mediana, 10,2x no
   melhor caso), mas a decodificação de referência é sequencial (1,0x) e a
   seleção disjunta conservadora limita a razão (boa em json/logs, ~1,0 em
   texto/dna). O guloso ótimo de LZ é intrinsecamente serial - em troca, a
   seleção do protótipo é 100% vetorizada e sempre válida.
8. **Pipeline completo** `bwt+rle+huf` (isolado no harness): encode ~20x,
   decode ~6,4x depois da vetorização da tabela de Huffman. O formato `.gpurar`
   usa agora o pipeline bzip2-like `bwt+mtf+rle+huf` - resultados ponta a
   ponta na seção seguinte.
9. **Transferências PCIe** (este equipamento): H2D ~4–14 GB/s,
   D2H ~6–24 GB/s. Para 8 MiB isso é ~0,5–1,5 ms por direção - decisivo em
   dados pequenos; o pipeline ideal sobrepõe transferência e computação.

## Lições para o gpu-rar

- GPU vale para **transformadas e codificação de entropia com tabela**
  (BWT, shuffle, Huffman, filtros numéricos, matching LZ) em blocos grandes.
- "Serial por natureza" depende do algoritmo: a inversa do MTF foi
  paralelizada com um **scan de permutações** (12–14x na GPU). Já rANS em
  torch puro e a inversa de LZ continuam sem ganho em primitivas genéricas -
  só aceleram com kernels dedicados que explorem lanes em threads.
- Dados pequenos (< ~256 KiB) não compensam: transferência + overhead.
- Cuidado com **overhead de CPU escondido**: a reconstrução da tabela de
  Huffman em loop Python custava 578 ms por chunk, mais que toda a
  descompressão na GPU; vetorizar `_decode_table` derrubou para ~2 ms.
- O pipeline BWT+MTF+RLE+Huffman já é competitivo em razão (perto de
  zlib/brotli em texto/json/logs) e é o que o formato `.gpurar` usa.
- O benchmark libera o cache da GPU entre fases e repete uma fase em caso de
  OOM (uma execução completa chegou a cair por falta de memória no meio do
  caminho).

## Limitações

- CPU medida com 1 thread; com todos os núcleos os speedups seriam menores.
- Primitivas genéricas do PyTorch, não kernels CUDA otimizados (nvCOMP,
  libcubwt).
- Múltiplas execuções completas foram feitas; concordam nos números grandes
  (BWT ~20–45x, shuffle ~25–140x, Huffman ~11–22x, etapas de 8 MiB), mas as
  etapas pequenas (1 MiB) variam de 0,2x a 12x entre execuções. Números de
  1 MiB devem ser lidos como ordem de grandeza.
- MTF por blocos independentes perde parte da razão do MTF global; LZ77 com
  seleção conservadora perde parte da razão do guloso ótimo.

## MTF inverso paralelo (Weißenberger & Schmidt, ICPP'24)

Até aqui a inversa do MTF era a referência sequencial (~0,9x CPU x GPU: a GPU
não ajudava). Implementei a inversa paralela em `kernels.mtf_decode(mtf,
block=8192, chunk=32)`, adaptando a ideia do artigo de 2024 (cuja referência
em CUDA é `github.com/weissenberger/bzip2gpu`) para primitivas vetorizadas:

- cada `chunk` de ranks define uma permutação de posições da lista (o efeito
  acumulado dos move-to-front do chunk), calculada em paralelo por chunk:
  `chunk` passos sobre arrays `[T, A]` (T chunks, A = max(rank)+1, só o
  prefixo da lista que pode ser acessado);
- um **scan de permutações** (Hillis-Steele, O(log G) rodadas, G = chunks por
  bloco) propaga o estado da lista entre chunks;
- os símbolos de saída saem de um gather final.

Medições dedicadas (1 MiB, mediana de 3, chunk=32; `tools/mtf_tuning.py` e
`tools/mtf_chunks.py`):

| dataset | serial CPU | serial GPU | paralela GPU | ganho vs serial GPU | acessos A |
|---|---|---|---|---|---|
| texto | 173 ms | 182 ms | **14.2 ms** | 12.8x | 123 |
| json | 172 ms | 192 ms | **14.5 ms** | 13.2x | 126 |
| dna | 159 ms | 155 ms | **10.9 ms** | 14.2x | 85 |

Varredura de `chunk` na GPU (texto): 8 → 29 ms · 16 → 19 ms · **32 → 14 ms** ·
64 → 15 ms · 128 → 29 ms. Chunks menores reduzem o número de rodadas do laço
(que é `chunk` passos), ao custo de mais linhas no scan.

O benchmark completo (5 repetições, 1 MiB) confirma: `mtf decode` paralela em
**10,5–27,2 ms** na GPU (aleatorio/f32, com A=256, são os mais lentos por
tocarem mais posições da lista) contra 646–1794 ms na CPU — mediana de
**63,7x** no critério mesmo-algoritmo; a `mtf_serial` fica em 0,9x
(139–248 ms nos dois dispositivos).

Na **CPU** a versão paralela fica 4–5x mais lenta que a serial (0,2–0,3x):
o laço de tensores não é competitivo com listas Python em C. Em CPU use
`mtf_decode_serial`; na GPU a paralela é a escolha certa. Com isso, o único
passo que continuava serial no pipeline bzip2-like agora acelera na GPU.

## Formato `.gpurar` ponta a ponta: pipeline bzip2-like

O formato passou a usar por padrão o pipeline do bzip2 de verdade:
`bwt -> mtf -> rle -> huffman` (alg 2; o antigo `bwt -> rle -> huffman` segue
legível como alg 1). Mudanças:

- **MTF entre a BWT e o RLE**: a BWT agrupa símbolos iguais em runs, o MTF
  transforma esses runs em sequências de zeros, e o RLE os colapsa antes do
  Huffman. Na descompressão a inversa do MTF é a **paralela** (scan de
  permutações) na GPU e a serial na CPU.
- **Fallback cru por chunk** (alg_chunk = 0, formato v2): se o payload
  comprimido não for menor que o chunk original, o chunk é gravado cru - o
  arquivo **nunca expande**.
- **Otimizações de CPU escondidas no caminho** (achadas com
  `tools/prof_arquivo.py`): `_decode_table` vetorizada com numpy (578 ms →
  ~2 ms de desserialização por chunk), `_meta_da_tabela` vetorizada (37 ms →
  1 ms) e `mtf_encode` sem `argsort`, com o `cummax` no layout `[A, B]`
  (416 → 58 ms/MiB na GPU). Efeito: compressão de 1 MiB de texto na GPU
  1299 → 327 ms; descompressão 630 → 85 ms.

Razão de compressão (chunks de 1 MiB; `tools/bench_arquivo.py`):

| dataset | alg 2: com MTF | alg 1: sem MTF | ganho | zlib | brotli |
|---|---|---|---|---|---|
| texto | **5.25** | 4.79 | +9.6% | 5.39 | 4.73 |
| json | **9.37** | 8.70 | +7.7% | 8.73 | 9.46 |
| logs | **7.46** | 7.12 | +4.8% | 7.53 | 7.78 |
| dna | 2.38 | 2.38 | 0% | 3.50 | 3.41 |
| f32 | 1.00 (cru) | 1.00 (cru) | — | 1.14 | 1.74 |
| aleatório | 1.00 (cru) | 1.00 (cru) | — | 1.00 | 1.00 |

O MTF rende +5–10% de razão em texto/json/logs (o pipeline fica entre zlib e
brotli, acima do brotli em texto); em dna/f32/aleatório não há ganho com
Huffman de ordem 0 - sem LZ nem filtro numérico, f32 e aleatório caem no
fallback cru (antes do fallback, f32 expandia para 0.88 e aleatório para
0.71).

Tempo e throughput ponta a ponta (8 MiB, chunk de 1 MiB, 1 thread de CPU):

| dataset | compress CPU | compress GPU | speedup | decompress CPU | decompress GPU | speedup |
|---|---|---|---|---|---|---|
| texto | 12.98 s (0.6 MiB/s) | **0.89 s (8.9 MiB/s)** | 14.5x | 3.57 s (2.2 MiB/s) | **0.55 s (14.4 MiB/s)** | 6.4x |
| json | 12.45 s (0.6) | **0.95 s (8.4)** | 13.1x | 3.19 s (2.5) | **0.40 s (19.8)** | 7.9x |
| logs | 12.54 s (0.6) | **1.04 s (7.7)** | 12.1x | 3.31 s (2.4) | **0.43 s (18.6)** | 7.7x |
| dna | 6.65 s (1.2) | **0.88 s (9.1)** | 7.6x | 4.07 s (2.0) | **0.81 s (9.9)** | 5.0x |
| f32 | 27.8 s (0.3) | **1.42 s (5.6)** | 19.6x | 4 ms (cru) | 4 ms (cru) | — |
| aleatório | 27.7 s (0.3) | **1.46 s (5.5)** | 19.0x | 4 ms (cru) | 4 ms (cru) | — |

Em 1 MiB: compressão 3.9–9.4x mais rápida na GPU (0.18–0.51 s contra
0.83–3.49 s na CPU; 1.9–5.6 MiB/s), descompressão 4.6–9.9x (50–101 ms contra
403–498 ms).

Leituras:

1. **De ponta a ponta a GPU ganha 7.6–19.6x** na compressão e 5.0–7.9x na
   descompressão, mesmo com a CPU fazendo a escolha ótima de algoritmo em
   cada dispositivo (decompressão serial na CPU, paralela na GPU).
2. **O gargalo da compressão na GPU é o `mtf_encode` + BWT** (~60 ms + 16 ms
   por MiB de texto); Huffman e serialização somam ~15 ms. A descompressão é
   dominada pelo `huffman_decode` (~35 ms/MiB) e pelo MTF paralelo (~14 ms).
3. **Throughput ainda longe de zlib/brotli** (bibliotecas C maduras: zlib
   comprime a ~35 MiB/s e descomprime a ~1,3 GiB/s na CPU): o ganho de
   8–20x sobre a nossa própria CPU leva a ~5.5–9 MiB/s de compressão e
   ~10–20 MiB/s de descompressão na GPU. BWT+MTF+Huffman é um algoritmo caro;
   o `.gpurar` troca throughput por razão.
4. **Razão competitiva** em texto/json/logs (5.25 / 9.37 / 7.46 contra zlib
   5.39 / 8.73 / 7.53 e brotli 4.73 / 9.46 / 7.78), sem nunca expandir.

### Chunks em paralelo com CUDA streams

`comprimir`/`descomprimir` aceitam `streams=K` (CLI: `--streams K`): na GPU os
chunks são processados em K CUDA streams concorrentes, uma thread por stream
(`gpurar/arquivo.py::_em_streams`). Enquanto o chunk de um stream espera as
sincronizações do caminho Python (`.tolist()`/`.cpu()` no Huffman, condições do
`bwt_encode`), os kernels de outro stream já estão enfileirados, sobrepondo
H2D, compute e D2H. A saída é idêntica à do caminho sequencial (testado).

Varredura de K (8 MiB, chunk de 1 MiB, GPU, mediana de 2;
`tools/bench_arquivo.py --devices cuda --streams 1,2,4,8`, dados em
`results/arquivo_streams.csv`):

| dataset | k=1 | k=2 | k=4 | k=8 | ganho em k=4 |
|---|---|---|---|---|---|
| **compressão** texto | 808 ms (9.9 MiB/s) | 639 ms (12.5) | **553 ms (14.5)** | 551 ms (14.5) | 1.46x |
| compressão json | 798 ms (10.0) | 605 ms (13.2) | **564 ms (14.2)** | 570 ms (14.0) | 1.41x |
| compressão dna | 779 ms (10.3) | 547 ms (14.6) | **486 ms (16.5)** | 498 ms (16.1) | 1.60x |
| **descompressão** texto | 544 ms (14.7 MiB/s) | 368 ms (21.7) | **323 ms (24.8)** | 370 ms (21.6) | 1.68x |
| descompressão json | 399 ms (20.0) | 301 ms (26.6) | **274 ms (29.2)** | 362 ms (22.1) | 1.46x |
| descompressão dna | 816 ms (9.8) | 502 ms (15.9) | **354 ms (22.6)** | 380 ms (21.0) | 2.31x |

Leituras:

1. **K=4 é o ótimo**; K=8 já regride na descompressão (concorrência demais
   para 8 chunks / pressão de memória). O ganho é sublinear (1.4–2.3x, não 4x):
   os kernels do MTF/BWT são limitados por banda de memória, então os streams
   preenchem lacunas de sincronização e ocupação, não somam banda.
2. Com k=4 o formato ponta a ponta fica **~24x mais rápido que a CPU (1
   thread) comprimindo** (texto: 12.98 s -> 0.55 s; json 22.1x; dna 13.7x) e
   **~11–12x descomprimindo** (texto 3.57 s -> 0.32 s; json 11.6x; dna 11.5x),
   chegando a **14–16 MiB/s de compressão** e **23–29 MiB/s de descompressão**
   na GPU.
3. O padrão continua `streams=1` (sequencial); ative com `--streams 4`.

## Módulo ZIP/Deflate (encoder vetorizado + inflate CUDA por entrada)

Resposta prática à pergunta "dá para levar a transposição ao ZIP/Deflate?":
`gpurar/deflate.py` (encoder), `gpurar/zipmod.py` (contêiner ZIP) e
`native/inflate_native.cu` (decoder). Tudo validado pelo `zlib`/`zipfile`
(`tests/test_zip_deflate.py`).

**Encoder Deflate padrão (RFC 1951), com caminhos nativos e vetorizado**:
- **LZ77 guloso paralelo** (`kernels.lz77_greedy`): para cada posição testa
  até ``cadeia`` (default do encoder **128**) ocorrências anteriores do mesmo
  hash do k-grama (k = `min_len`; com k=3 o hash base 257 é injetivo → mesmo
  hash = mesmo trigrama), em lote `[C, m]`, e escolhe o match mais longo
  (empate: o mais próximo); `nxt[i]` = primeiro candidato que começa após o
  fim do match i; a cadeia gulosa do início é marcada por **potências de
  ponteiros** `pow = f∘f; vis |= pow(vis)` em O(log n) rodadas e ordenada por
  **list ranking** (duplicação de ponteiros). (A seleção por ponto fixo do
  LZ77 do harness colapsava: 198k candidatos → 604 aceitos; o guloso paralelo
  dá a razão 3,0 em texto já com códigos fixos e 1 candidato.)
- **Lazy matching opcional** (`preguicoso=True`, desligado no default atual):
  descarta o candidato em `i` se o match em `i+1` for mais longo
  (`leng[i] >= leng[i+1]`), como filtro de elegibilidade antes da cadeia
  gulosa; `max_lazy` > 0 só aplica o lazy quando `leng[i] < max_lazy` (como o
  zlib); `too_far` > 0 descarta match de comprimento mínimo a distância >
  `too_far` (como o `TOO_FAR` do zlib).
- **Varredura de parâmetros** (`tools/sweep_compressao.py`, 1 MiB, chunk
  1 MiB, lazy desligado; o lazy em C profundo chega a piorar: em C=64 json
  9,10 → 8,35 desligando; `max_lazy=4` fica entre os dois; `too_far=4096`
  não ajudou e ficou em 0):
  | C | texto | json | logs | dna | ms/MiB |
  |---|---|---|---|---|---|
  | 32 | 4,759 | 8,217 | 7,050 | 3,330 | ~9 |
  | 64 | 5,093 | 8,346 | 7,146 | 3,378 | ~9–10 |
  | **128** | **5,329** | **8,390** | **7,175** | **3,424** | ~10–11 |
  | 256 | 5,361 | 8,425 | 7,186 | 3,457 | ~11–15 |
  zlib6 de referência: 5,363 / 8,585 / 7,540 / 3,486. Chunk de 1 MiB também
  melhora (~1%) e reduz o tempo (menos cabeçalhos/launches); default: **C=128,
  chunk_size=1 MiB, preguicoso=False** (`max_lazy=0`, `too_far=0`).
- **Motor nativo CUDA do LZ77** (`native/lz77_native.cu`, compilado por
  `tools/build_lz77_native.ps1` com nvcc + headers CCCL/CUB, wrapper
  `gpurar/lz77.py`): na GPU o `comprimir_deflate` usa por default
  (`motor="auto"`) um kernel nativo que faz matching + seleção gulosa:
  1. hash dos k-gramas → chave u64 `(hash<<32)|pos` → `cub::DeviceRadixSort::SortKeys`;
  2. `k_rank` (posição → índice ordenado) e `k_cands`: uma thread por posição
     percorre até C ocorrências anteriores do mesmo hash, compara bytes
     (`while`, com rejeição rápida pelo byte em `best_len` e início em
     `min_len` quando k ≤ 3) e escolhe o match mais longo (empate: o mais
     próximo), aplicando `too_far`;
  3. filtro lazy/max_lazy em `k_elig` + `cub::DeviceScan::InclusiveScan`
     (MinOp) para o sufixo mínimo de elegíveis → `k_nxt`;
  4. expansão por potências `f^(2^k)` (`k_expand`, corrida benigna só marca
     sucessores da cadeia) + ranking por duplicação de ponteiros (`k_double`)
     + `k_scatter` por rank.
  Resultado **idêntico** ao LZ77 vetorizado em torch e ao nativo de CPU
  (testado em 5 combinações de C/lazy/max_lazy/too_far × 3 datasets) e
  **15–50× mais rápido** no greedy (0,9–1,1 ms vs 13–52 ms por chunk de
  256 KiB, C=4).
- **Motor nativo de CPU do LZ77** (`native/lz77_cpu.cpp`, compilado por
  `tools/build_lz77_cpu.ps1` com MSVC, wrapper `gpurar/lz77_cpu.py`): mesmo
  algoritmo (tabela hash aberta + cadeia `prev[]` + mesma elegibilidade e
  seleção gulosa linear), para o default profundo (C=128) ser viável na CPU:
  166–586 ms/MiB (20–64× mais lento que a GPU) em vez de ~50 s/MiB no caminho
  torch. `motor="cpu"` usa o LZ77 nativo de CPU + tokens/pack em torch;
  `motor="torch"` força o LZ77 vetorizado puro.
- **Montagem de tokens + empacotamento nativos** (`native/deflate_pack.cu`,
  `tools/build_deflate_pack.ps1`, wrapper `gpurar/pack.py`): com
  `motor="cuda"` o bloco inteiro roda em kernels (sem tensores de tokens):
  1. `gpurar_tokens_begin`: `k_put_matches` (delta de cobertura + match por
     posição), `InclusiveSum` (CUB) → cobertura e índice do token por posição;
     `k_emit` mapeia cada token em símbolo litlen/distância + extras e acumula
     histogramas (286/30) e bits extras com `atomicAdd`;
  2. cabeçalho dinâmico em Python a partir dos histogramas (Huffman + RLE,
     ~0,3–0,5 ms/chunk);
  3. `gpurar_pack_block`: `k_bits` forma `nbits` e valor de 64 bits (cabeçalho
     + tokens + EOB), `ExclusiveSum` (CUB) → offsets e `k_scatter` espalha com
     `atomicOr` nas palavras de 32 bits.
  Perfil (1 chunk de 1 MiB, texto, C=128; `tools/prof_deflate.py`,
  `results/prof_deflate.txt`): LZ77 6,5 ms + tokens 0,9 ms + cabeçalho
  0,6–0,7 ms + pack 0,3 ms → bloco ~9 ms; 1 MiB completo em **8–9 ms
  (108–127 MiB/s)**. O LZ77 profundo domina (~70% do tempo).
- **Escolha de bloco por chunk (1 MiB por default) pelo menor em bits**:
  **Huffman dinâmico** (BTYPE=10: árvores por bloco a partir das frequências dos
  tokens — litlen 286 símbolos, dist 30, comprimentos ≤ 15 bits via
  `_huffman_lengths`; cabeçalho de comprimentos com RLE 16/17/18 + alfabeto
  de comprimentos (≤ 7 bits) na ordem da RFC montado em Python, que é
  minúsculo), **Huffman fixo** (BTYPE=01) ou **stored** (BTYPE=00, cru, em
  sub-blocos de ≤ 65535 bytes). Os bits de cada candidato são calculados sem
  empacotar; só o vencedor é empacotado.
- **Bit-packing vetorizado** por `cumsum` dos comprimentos + scatter
  (`index_add_`) em palavras de 32 bits, agora com **tokens de até 64 bits**
  (código dinâmico 15 + extra 5 + distância 15 + extra 13 → dois `index_add_`
  por metade); código MSB-first = bits invertidos no scatter LSB-first.
- Blocos concatenados de forma **contígua em bits** (alinhamento do stored
  propagado pelo offset global mod 8).
- Saída validada: `zlib.decompress(raw, -15)` e `zipfile` leem o resultado;
  CPU e GPU produzem bytes idênticos.

- **Parsing ótimo (DP com custo de bits)** (`parsing="otimo"` em
  `comprimir_deflate`, default `"guloso"`): matching gera por posição a
  **fronteira de Pareto** (distância crescente, comprimento estritamente
  crescente) — na GPU em dois passes sobre as chaves ordenadas
  (`gpurar_lz77_pareto` em `native/lz77_native.cu`: `k_pareto_count` →
  `Scan` → `k_pareto_fill`, pares empacotados `(dist<<16)|len`; 12–14 ms/MiB)
  ou na CPU (`build_pareto_cpu` em `native/lz77_cpu.cpp`, idêntico). O **DP**
  (sequencial, em C++ nativo no `lz77_cpu.cpp`, `dp_otimo_core`) roda na CPU:
  1. parse guloso inicial pela fronteira → árvores de Huffman (porta do
     `_huffman_lengths` com heap e limite de 15 bits) → custos por símbolo;
  2. para cada posição i, relaxa o literal (byte) e, para cada segmento da
     fronteira, **todos os comprimentos** daquele segmento com a distância
     mais próxima que os alcança: custo = código litlen + extras de
     comprimento + código de distância + extras;
  3. reconstrói as árvores a partir do parse e repete `iteracoes` vezes
     (default 3), guardando o parse de menor total de bits de tokens.
  O resultado é **byte-idêntico** entre CPU (matching+DP em C++) e GPU
  (Pareto no kernel + DP em C++) — testado em `test_zip_deflate.py`.
  Otimizações do DP: `(len, dist)` vencedor empacotado em um `uint32`
  (`(dist<<9)|len`), `dist_cost[]` pré-computada por iteração e **poda de
  opções** (`podar`, default **3**; `podar=0` = exato): nos dados, 81–93% dos
  matches escolhidos ficam a ≤1 byte do comprimento máximo e boa parte cai em
  fins de bucket de comprimento; relaxar só os `k` maiores comprimentos de
  cada segmento da fronteira corta o DP de 60–75 ms para **31–59 ms** em
  texto/json/logs (~2,2× em json/logs) com perda ≤ 0,8% de razão; em dna
  (segmentos já curtos) o tempo fica igual. `iteracoes=2` reduz mais ~1/3 o
  DP (perda ~0,5–1,3% de razão).
  Resultados (`tools/bench_opt.py`, 1 MiB, `results/deflate_otimo.txt`):

  | dataset | guloso GPU | ótimo GPU (3 it, podar=3) | exato GPU (podar=0) | rápido GPU (2 it, podar=3) | zlib6 |
  |---|---|---|---|---|---|
  | texto | 8 ms · 5,329 | 59 ms · **5,723** | 79 ms · 5,731 | 44 ms · 5,695 | 27 ms · 5,363 |
  | json | 8 ms · 8,390 | 50 ms · **9,826** | 89 ms · 9,877 | 40 ms · 9,764 | 7 ms · 8,585 |
  | logs | 9 ms · 7,175 | 46 ms · **8,824** | 89 ms · 8,895 | 36 ms · 8,725 | 8 ms · 7,540 |
  | dna | 14 ms · 3,424 | 76 ms · **3,599** | 77 ms · 3,600 | 59 ms · 3,590 | 59 ms · 3,486 |
  | aleatório | 8 ms · 1,000 | 17 ms · **1,000** | 17 ms · 1,000 | 15 ms · 1,000 | 22 ms · 1,000 |

  Contra o guloso: +7,4% (texto), +17,1% (json), +23,0% (logs), +5,1% (dna).
  Contra o zlib6: **+6,7% / +14,4% / +17,0% / +3,2%**. Custo do caminho GPU no
  default: Pareto ~12–14 ms + DP ~31–45 ms (dna ~57) + tokens/pack ~5–10 ms;
  caminho CPU (matching também em C++) 152–637 ms/MiB. O DP dentro de cada
  bloco continua sendo o gargalo (não há paralelização simples de DP de
  caminho mais curto); blocos diferentes, porém, são independentes e rodam em
  paralelo (abaixo).
- **DP em paralelo por chunks** (`workers`, default 0 = até 8 threads;
  `workers=1` sequencial): o DP é sequencial dentro de cada bloco, mas blocos
  são independentes. Com `parsing="otimo"` e mais de um chunk, o
  `comprimir_deflate` usa um `ThreadPoolExecutor`: a thread principal faz o
  Pareto na GPU e a montagem final dos blocos em ordem (offsets de bits
  `off_mod8` propagados sequencialmente), enquanto os workers rodam o DP
  (ctypes libera o GIL; buffers `thread_local` no C++ e no wrapper) com no
  máximo ~8 tarefas em voo (memória limitada). Pipeline GPU↔CPU sobrepõe o
  Pareto de um chunk com o DP de outros. Em 8 MiB (`tools/bench_opt_paralelo.py`,
  `results/deflate_otimo_paralelo.txt`, chunk 1 MiB, `podar=3`, 3 iterações):

  | dataset | GPU seq → par | speedup GPU | CPU seq → par | speedup CPU | razão |
  |---|---|---|---|---|---|
  | texto | 479 → **197 ms** | 2,43× | 2792 → **572 ms** | 4,88× | 5,724 |
  | json | 413 → **171 ms** | 2,42× | 2975 → **605 ms** | 4,92× | 10,019 |
  | logs | 381 → **164 ms** | 2,33× | 2845 → **611 ms** | 4,65× | 8,771 |
  | dna | 658 → **213 ms** | 3,09× | 5111 → **980 ms** | 5,21× | 3,601 |

  Em 256 KiB por chunk o speedup GPU fica 2,3–3,0× (mais blocos em paralelo,
  ~1% menos razão que 1 MiB). A saída paralela é **byte-idêntica** à
  sequencial e à da CPU (testado em `test_zip_deflate.py`). O mesmo
  `workers` paraleliza o **LZ77 nativo de CPU no modo guloso** (8 MiB, chunk
  1 MiB): texto 2507 → **502 ms** (4,99×), json 2776 → **499 ms** (5,56×),
  logs 2563 → **490 ms** (5,23×), dna 4650 → **844 ms** (5,51×), bytes e
  razões idênticos ao sequencial. No DP, um caso especial para segmentos de
  1 comprimento (~um terço dos pares em dna) dá ~3% de ganho em dna.

Compressão em stream única (1 MiB; `tools/bench_zip.py`, default `cadeia=128`,
chunk 1 MiB, `preguicoso=False`, motor nativo CUDA na GPU e LZ77 nativo de CPU
na CPU; mediana de 7 na GPU / 3 na CPU):

| dataset | nosso GPU | nosso CPU | zlib6 CPU | razão nossa | (fixo+C1) | zlib6 | nvCOMP gzip |
|---|---|---|---|---|---|---|---|
| texto | 8 ms (124 MiB/s) | 308 ms (3.2) | 27 ms (37 MiB/s) | **5.33** | 3.02 | 5.36 | 3.12 |
| json | 9 ms (115 MiB/s) | 337 ms (3.0) | 7 ms (138 MiB/s) | **8.39** | 5.00 | 8.59 | 6.36 |
| logs | 8 ms (118 MiB/s) | 318 ms (3.2) | 8 ms (127 MiB/s) | **7.18** | 4.39 | 7.54 | 5.18 |
| dna | 9 ms (108 MiB/s) | 576 ms (1.7) | 59 ms (17 MiB/s) | **3.42** | 1.69 | 3.49 | 2.14 |
| aleatório | 8 ms (127 MiB/s) | 147 ms (6.8) | 21 ms (47 MiB/s) | **1.00** | 0.95 | 1.00 | 1.00 |

- **Huffman dinâmico + stored** levou a razão de 3.02→4.01 (texto),
  5.00→6.31 (json), 4.39→5.53 (logs), 1.69→3.02 (dna) e 0.95→1.00
  (aleatório); a **cadeia de candidatos do LZ77** (C=4, em lote `[C, m]`)
  subiu para 4.31 / 7.64 / 6.26 / 3.11; o **lazy** fechou em 4.37 / 8.34 /
  6.94 / 3.10. A **cadeia profunda (C=128), chunk 1 MiB e lazy off** levou a
  **5.33 / 8.39 / 7.18 / 3.42** — a 0,5–5% do zlib6 (texto 5,33 vs 5,36;
  json 8,39 vs 8,59; logs 7,18 vs 7,54; dna 3,42 vs 3,49) e à frente do
  nvCOMP gzip em todos os compressíveis. O encoder completo custa
  **8–9 ms/MiB (108–121 MiB/s)**: **supera o zlib6** em texto (3,4×), dna
  (6,5×) e aleatório (2,5×) e fica 1,1–1,15× atrás em json/logs (8 vs 7 ms,
  9 vs 8 ms). Contra a nossa CPU nativa (mesmo algoritmo em C++), a GPU é
  **20–64× mais rápida**.
- Comparação de razão: **à frente do nvCOMP gzip** em todos os
  compressíveis (5,33 vs 3,12; 8,39 vs 6,36; 7,18 vs 5,18; 3,42 vs 2,14) e
  **a 0,5–5% do zlib6**.
- Referência **nvCOMP Gzip/Deflate** (8 MiB, 64 KiB chunks, só kernel,
  `results/nvcomp_gzip.csv`, `results/nvcomp_deflate.csv`): gzip comprime a
  1,2–2,3 GiB/s e descomprime a 1,3–5,1 GiB/s; deflate ~1,4–1,5× mais lento
  que o gzip. Isto é a engenharia de produção que nos falta.
- Nota de medição: a máquina tem ruído de clock; o `bench_zip` aquece a GPU
  (5 chamadas) e sincroniza antes de cronometrar — sem isso, a primeira
  amostra após a compressão CPU pega a GPU em idle (~87 ms em vez de ~9 ms).
  Perfis por etapa em `tools/prof_deflate.py --dataset <ds>`; varredura de
  parâmetros em `tools/sweep_compressao.py`.

**ZIP real** (`gpurar/zipmod.py`): `escrever_zip` grava ZIP padrão com
método 8 (nosso Deflate) ou 0 (STORED) quando não compensa; `ler_zip` usa o
`zipfile`; `ler_zip_gpu` decodifica as entradas com o inflate CUDA nativo.

**Inflate CUDA nativo** (`native/inflate_native.cu`, compilado por
`tools/build_inflate_native.ps1`, wrapper `gpurar/inflate.py`):
1 thread por stream Deflate, decodificação canônica completa (stored + fixed +
dynamic). Lê nosso ZIP e ZIPs do `zipfile` nos níveis 1, 6 e 9.

- **v1 (didática)**: bit-a-bit (puff) com `br_bits(1)` por bit e bit reader
  de 32 bits; tabelas em memória local por thread.
- **v2 (otimizada)**: **tabelas de lookahead** por árvore (9 bits p/ litlen =
  512 entradas, 8 bits p/ dist = 256; entrada `(len<<16)|símbolo`, índice =
  bits reversos do código (`__brev`) + sufixo nos bits altos) → **1 lookup
  por símbolo**, com fallback canônico só para códigos > N bits; **bit reader
  de 64 bits** reabastecendo 57+ bits de uma vez (`br_peek`/`br_drop`);
  **Huffman fixo em shared memory** (construído 1× por bloco, todos os
  códigos ≤ 9 bits → sem fallback) poupando a construção por thread/bloco.

Benchmark dedicado (`tools/bench_inflate.py`, com aquecimento; mediana de 15
para o DLL e 9 para wrapper/ler_zip_gpu; `results/inflate.txt`), 8 MiB de
texto em 2048 entradas de 4 KiB:

| versão / camada | tempo | throughput |
|---|---|---|
| v1 didática (wrapper total, `results/zip_deflate_v1.txt`) | 32.3 ms | 248 MiB/s |
| **v2 lookahead — DLL** (kernel + H2D/D2H, sem Python) | **5.6 ms** | **1418 MiB/s** |
| v2 — wrapper `inflate_batch` (numpy, buffer reutilizável, `memoryview`) | 7.7 ms | 1064 MiB/s |
| v2 — `ler_zip_gpu` (parse direto do ZIP + inflate + dicionário) | 10.2 ms | 784 MiB/s |

Outros tamanhos de entrada (v2, DLL, 8 MiB de texto): 128 × 64 KiB →
34,4 ms (233 MiB/s, só 128 threads = 4 warps → latency-bound; wrapper
35,4 ms); 8192 × 1 KiB → 4,1 ms (1934 MiB/s; wrapper 8,5 ms vs 33,5 ms do
loop `zlib.decompress` em Python = 3,9× mais rápido). Stream única (1 entrada
de 8 MiB, 1 thread): 863 ms (~9,3 MiB/s por thread; wrapper 865 ms) contra
6–11 ms do zlib - continua ~140× atrás porque **Deflate é serial dentro da
stream**.

Wrapper otimizado (antes ~11 ms → agora ~7–8 ms): arrays de offsets/lengths
em numpy (`cumsum`), buffer de saída `thread_local` reutilizável (sem
realocar/zerar 8 MiB por chamada), `bytes` de saída fatiados direto de um
`memoryview` (sem cópia intermediária do buffer inteiro) e
**`inflate_batch_blob`**: no `ler_zip_gpu` as streams Deflate são passadas ao
DLL como offsets dentro do próprio blob ZIP (sem fatiar/concatenar os dados
comprimidos em Python; o DLL calcula `comp_total = max(off+len)` e copia o
prefixo do blob para a GPU). O parse do ZIP lê o diretório central direto em
Python (**2,6–2,8 ms vs ~6 ms do `zipfile`**;
`gpurar/zipmod.py::_entradas_zip_rapido`, com fallback automático para
`zipfile` em ZIP64/multi-disco/comentário/deslocamento inesperado; testado
contra o `zipfile` em ZIPs nosso e do zipfile níveis 0/1/6/9, inclusive
diretório central fora de ordem).

Descompressão de ZIPs do zlib (8 MiB em 2048 entradas de 4 KiB; `tools/bench_inflate.py`):

| dataset | zipfile CPU | zlib direto | parse py | inflate DLL | wrapper | ler_zip_gpu total |
|---|---|---|---|---|---|---|
| texto | 38.4 ms | 14.1 ms | 2.6 ms | 5.6 ms (1418 MiB/s) | 7.7 ms | 10.2 ms |
| json | 34.1 ms | 10.1 ms | 2.8 ms | 4.0 ms (2015 MiB/s) | 5.6 ms | 8.6 ms |
| dna | 38.6 ms | 14.7 ms | 2.6 ms | 4.9 ms (1624 MiB/s) | 7.0 ms | 9.6 ms |
| aleatório | 25.2 ms | 1.4 ms | 2.6 ms | 3.5 ms (2306 MiB/s) | 6.9 ms | 8.6 ms |

(Atenção ao ruído: clocks da GPU variam bastante nesta máquina; o benchmark
dedicado aquece a GPU com 10 chamadas, usa mediana de 15 e reporta também o
mínimo. O harness `bench_zip` com aquecimento menor dava 9–28 ms para o
wrapper.)

Leituras:

1. **A transposição "funciona" para ZIP/Deflate**: um encoder Deflate
   padrão foi construído só com primitivas vetorizadas + pointer jumping +
   kernels nativos, e um decoder CUDA lê ZIPs reais (dynamic Huffman). O
   contêiner ZIP em si é trivial; o custo está no codec.
2. **Paralelismo entre entradas depende de E**: 128 entradas = só 4 warps
   (~0,17× o loop zlib); 2048 entradas → DLL 5,6 ms (1418 MiB/s), ~2,5–3×
   mais rápido que o loop `zlib.decompress` em Python em texto/json/logs
   (14,1/10,1/14,7 ms), mas ~2,5× mais lento em aleatório (blocos stored:
   zlib 1,4 ms); com o wrapper otimizado e o parse direto, `ler_zip_gpu`
   total fica em **8,6–10,2 ms** (~4× mais rápido que o `zipfile` CPU,
   34–39 ms, e à frente do loop zlib nos dados compressíveis). 8192
   entradas pequenas → o overhead Python por entrada do loop zlib domina e o
   wrapper fica 3,9× à frente (8,5 vs 33,5 ms; DLL 4,1 ms). O kernel continua
   1 thread por stream: o limite é a latência por thread, não o número de
   SMs.
3. **Stream única não tem como**: 0,86 s (v2) a 1,53 s (v1) contra 6–11 ms do
   zlib mostra o limite do serialismo do Deflate; é aí que entram GDeflate
   (bitstream "swizzled" para GPU) ou o Decompression Engine em hardware
   (Blackwell).
4. **Encoder**: com Huffman dinâmico + stored + **cadeia C=128 em chunk
   1 MiB** a razão gulosa ficou **0,5–5% abaixo do zlib6** (5,33/8,39/7,18/3,42
   vs 5,36/8,59/7,54/3,49) e bem à frente do nvCOMP gzip. Com **LZ77 nativo
   (GPU/CPU) + tokens/pack nativos** o encoder GPU guloso faz **8–9 ms/MiB
   (108–121 MiB/s)**: supera o zlib6 em texto/dna/aleatório e fica 1,1–1,15×
   atrás em json/logs. O **parsing ótimo (DP)** com poda padrão (`podar=3`,
   3 iterações) eleva a razão para **5,72 / 9,83 / 8,82 / 3,60** — **+3% a
   +17% acima do zlib6** — custando **46–59 ms/MiB** em texto/json/logs
   (~76 ms em dna) na GPU (Pareto no kernel + DP sequencial em C++ na CPU).
   O modo exato (`podar=0`) fica em 5,73 / 9,88 / 8,90 / 3,60 a 77–89 ms/MiB;
   `iteracoes=2` (rápido) faz 36–59 ms/MiB com 5,70 / 9,76 / 8,73 / 3,59.
   O default continua `parsing="guloso"` (8–9 ms/MiB); `parsing="otimo"` é
   opt-in para razão máxima. Em arquivos com vários chunks o DP roda em
   paralelo por chunk (`workers`, até 8 threads) com pipeline GPU↔CPU: em
   8 MiB, **2,3–3,1× na GPU** (164–213 ms para 8 MiB, ~21–27 ms/MiB) e
   4,7–5,2× na CPU, saída idêntica à sequencial. O `workers` também
   paraleliza o LZ77 nativo de CPU no modo guloso (8 MiB: 2,5–4,6 s →
   0,49–0,84 s, **5,0–5,6×**).

## Comparação com o nvCOMP (referência da NVIDIA)

Ambiente: nvCOMP 6.1.0.15 (Windows, CUDA 13) + cudart 13.5 (redist standalone,
sem o toolkit completo), chunk de 64 KiB, mesmos datasets de 1 e 8 MiB,
mediana de 5 repetições. Medições em `results/nvcomp*.csv`
(ferramentas `tools/nvcomp_bench.cpp` e `tools/tabela_nvcomp.py`).

Throughput na GPU (8 MiB, MiB/s):

| família | nvCOMP | compressão | descompressão | razão texto/json/dna |
|---|---|---|---|---|
| entropia | ANS | 25–43 mil | 52–79 mil | 1.7 / 1.7 / 3.6 |
| LZ rápido | LZ4 | 0.6–1.5 mil | 2.6–10.8 mil | 2.5 / 4.8 / 1.4 |
| LZ rápido | Snappy | 0.6–3.6 mil | 11.8–21.6 mil | 3.4 / 4.9 / 2.0 |
| Deflate | GDeflate | 0.5–1.5 mil | 3.7–7.0 mil | 3.1 / 6.2 / 2.1 |

Meu protótipo (mesma GPU, mesmos dados):

| etapa | compressão | descompressão | razão texto/json/dna |
|---|---|---|---|
| `huffman` | 75–97 | 147–303 | 1.8 / 1.8 / 4.0 |
| `lz77` (1 MiB) | 4.5–19 | referência serial | 1.0 / 1.6 / 1.0 |
| `bwt+rle+huf` (1 MiB) | 1.6–6.3 | 13–19 | **6.1 / 11.1 / 3.0** |

Leituras:

1. **Kernels nativos dedicados são 1–3 ordens de grandeza mais rápidos** que
   primitivas genéricas do PyTorch: o ANS do nvCOMP descomprime a ~70 GB/s
   contra ~0,3 GB/s do meu Huffman, e o LZ4 comprime a ~1 GB/s contra
   ~5 MiB/s do meu LZ77. É a mesma lição do rANS em torch: a diferença está
   na engenharia do kernel, não no algoritmo.
2. **Em razão de compressão o protótipo é competitivo**: o pipeline
   `bwt+rle+huf` do `.gpurar` (6,1x texto, 11,1x json, 3,0x dna) supera os
   codecs rápidos do nvCOMP no mesmo dado, porque BWT+Huffman é um algoritmo
   mais forte que LZ rápido (ao custo de throughput).
3. **As famílias são complementares**: o nvCOMP não oferece BWT.
4. LZ4 e ANS crasharam com chunk de 1 MiB neste ambiente (nvCOMP 6.1 +
   cudart standalone + WDDM); com 64 KiB funcionaram. Snappy e GDeflate
   funcionaram com qualquer chunk.

## Kernel CUDA nativo: rANS em CUDA (nvcc)

No harness, o rANS em primitivas torch foi a etapa que **não ganhou** na GPU
(0,3–0,7x): a pergunta natural é quanto disso é limitação do algoritmo e
quanto é da engenharia. Escrevi um kernel CUDA dedicado para o rANS
(`native/rans_native.cu`, compilado a DLL por `tools/build_rans_native.ps1`,
carregado via ctypes em `gpurar/native.py`).

**Implementação** (`native/rans_native.cu`):
- modelo estático de ordem 0, alfabeto de bytes, M = 4096: histograma em
  shared memory + `atomicAdd` → normalização, `C`, recíprocos e tabela de
  slots no host;
- **uma lane rANS por thread** (bloco contíguo de B bytes, do fim para o
  começo, buffer próprio por lane; estado `uint32` < 2^31); blob autocontido
  (n, B, T, K, f[256], offs[T+1], states[T×K], payload);
- compactação dos buffers por lane em **kernel** na GPU.

**Evolução do kernel** (cada passo medido com os timers de fase
`gpurar_rans_timings` / `tools/rans_phases.py` e sweeps de B/K):

- **v1 (didática)**: divisão 32 bits por símbolo, tabelas em global, D2H em
  stride fixo + compactação no host → 381–554 MiB/s comprimindo, 694–1244
  descomprimindo (8 MiB, parede).
- **v2**: tabelas em **shared memory**; encode **sem divisão** (recíproco
  `m = ceil(2^32/f)` com `__umulhi` + correção de ±1 no resto); compactação
  em kernel (D2H só do payload); **buffers de dispositivo persistentes**;
  **buffer de saída reaproveitado no wrapper Python** (o `ctypes` zerava
  ~18 MB por chamada, ~5 ms de parede) → 690–2018 / 916–1659 MiB/s.
- **v3 (decode)**: a partir do breakdown ficou claro que o decode era
  **latency-bound**: cadeia de 2–3 loads dependentes em shared (~60–70
  ciclos) por símbolo, com só ~8 warps/SM. Mudanças:
  - **tabela de slots empacotada em 32 bits**: `s | (f-1)<<8 | C<<20` →
    **1 load em shared por símbolo** em vez de 3;
  - **K estados rANS intercalados por lane** (default **K=2**, até 8): o
    símbolo na posição `pos` usa o estado `pos % K`; encoder e decoder
    processam em grupos de K com `k` compile-time; laço principal **sem
    guardas** (`if (pos<len)` só numa cauda curta) para o compilador
    intercalar as K cadeias (sem isso o ILP não pegava);
  - **renormalização desenrolada** (2 passos; no encode, emissão
    condicional predicated — escrever `dst[c]` incondicionalmente criava
    um store global por símbolo e dobrava o tempo);
  - encode com `fc = (f-1)|(C<<12)` e `magic` em shared separados (dois
    loads independentes) + `__umulhi`;
  - `-Xptxas -v` confirma 0 spills (K=8: 44 registradores, 16 KB smem);
  - default: K=2, B ≈ n/8192 (mín. 512) - alvo ~8192 lanes.

**Toolchain sem admin**: nvcc, cicc (nvvm), cudart e crt vieram dos archives
`cuda_nvcc`, `libnvvm`, `cuda_cudart` e `cuda_crt` do CUDA redist 13.5
extraídos em pasta de usuário, + MSVC presente. O `winget`/instalador do
toolkit completo tinha falhado (UAC); o caminho por redist + script de build
funcionou.

**Resultados da v3** (8 MiB, 1 thread de CPU, mediana de 5 na última execução;
tempos do nativo são de parede, incluindo H2D/D2H, histograma, compactação e
montagem do blob; `tools/bench_rans_native.py`, `results/rans_native.csv`):

| dataset | nativo comp (MiB/s) | nativo decomp (MiB/s) | torch CPU comp/decomp (MiB/s) | torch GPU comp/decomp (MiB/s) | razão nativa (torch) |
|---|---|---|---|---|---|
| texto | 3.0 ms (**2685**) | 3.5 ms (**2262**) | 8.3 / 12.6 | 5.6 / 4.0 | 1.77 (1.80) |
| json | 6.3 ms (1261) | 6.4 ms (1260) | 8.2 / 12.3 | 5.3 / 3.9 | 1.74 (1.77) |
| logs | 7.4 ms (1076) | 7.4 ms (1086) | 8.0 / 12.2 | 5.6 / 4.0 | 1.49 (1.52) |
| dna | 2.7 ms (2999) | 4.3 ms (1854) | 9.0 / 12.9 | 5.5 / 3.8 | 3.83 (4.00) |
| aleatório | 9.3 ms (863) | 5.3 ms (1517) | 7.9 / 11.8 | 5.5 / 3.9 | 0.99 (1.00) |

Em 1 MiB: 0,5–1,3 ms (782–1910 MiB/s) comprimindo e 0,7–1,1 ms (901–1530
MiB/s) descomprimindo (`results/rans_native_1mib.csv`). A variação entre
execuções nesta máquina é grande (ruído de CPU/agendador de ~±30%); os
números acima são medianas de 11.

Breakdown interno da v3 (8 MiB, `tools/rans_phases.py`): compressão
~2,8–3,9 ms = h2d+histograma+modelo 1,2–1,3 + **encode kernel 0,58–0,95** +
compactação 0,52–0,91 + d2h+host 0,48–0,90; descompressão ~2,5–3,2 ms =
h2d+tabelas 0,68–1,19 + **decode kernel 1,03–1,19** + d2h 0,83. O kernel
roda a **~9–14 GB/s comprimindo** e **~7–8 GB/s descomprimindo**; o resto é
cópia H2D/D2H (~10–15 GB/s no PCIe) e compactação.

Leituras:

1. **A engenharia dedicada vale ~2–2,5 ordens de grandeza**: o mesmo
   algoritmo rANS sai de ~4–6 MiB/s (torch GPU) para **0,9–2,9 GiB/s
   comprimindo (~160–540x)** e de ~4 MiB/s para **1,1–2,2 GiB/s
   descomprimindo (~270–560x)** ponta a ponta; contra a CPU torch, ~100–330x
   e ~85–175x. O rANS não era inviável na GPU - as primitivas genéricas é
   que não expressam o paralelismo por lane.
2. **v1 → v2 → v3** (8 MiB, parede): compressão 381–554 → 690–2018 →
   **863–2999 MiB/s**; descompressão 694–1244 → 916–1659 → **1086–2262
   MiB/s**. O ganho do decode veio do pacote (tabela 32 bits + ILP K=2 +
   renorm desenrolada + laços sem guarda): kernel 1,3–1,7 → 1,03–1,19 ms
   (~25–35%), encode 0,72–1,2 → 0,58–0,95 ms.
3. **Trade-off de razão**: os K estados por lane e o tamanho de B entram no
   cabeçalho (`4(K+1)` bytes/lane; ~12 B/lane no default K=2, B=1024 →
   ~96 KB em 8 MiB). A razão cai ~1–3% (texto 1.79 → 1.77; dna 3.94 →
   3.83). `ilp=1` e B maior recuperam a razão (1.79/3.94) com ~10% menos
   velocidade; `ilp=4/8` ganham ~5% com ~2% mais de razão. Ainda assim a
   razão supera o nvCOMP ANS por chunks de 64 KiB (texto 1.77 vs 1.71; dna
   3.83 vs 3.61; json 1.74 vs 1.69).
4. **Contra o nvCOMP ANS** (8 MiB, 64 KiB chunks; `results/nvcomp_ans.csv`,
   só kernel): 28–43 GB/s comprimindo e 56–79 GB/s descomprimindo. Nosso
   kernel faz ~9–14 GB/s comprimindo (~3x mais lento) e ~7–8 GB/s
   descomprimindo (~8x mais lento); ponta a ponta, 0,9–2,9 GiB/s. O que
   resta para o nvCOMP: mais ILP/estados por thread, acessos coalescidos
   (hoje cada lane é contígua e o warp espalha por ~32 linhas de cache),
   renormalização vetorizada e estado reconhecido em shared/registradores
   com reuso.
5. **Integração**: `gpurar/native.py` (`disponivel()`, `rans_compress(data,
   block_bytes, ilp)`, `rans_decompress`) + `tests/test_native.py`
   (round-trip em vazios, curtos, 1 MiB, B 64–4096, K 1–8). O kernel é hoje
   um módulo do protótipo, fora do pipeline do `.gpurar`.

## Fase 3 — núcleo nativo sem Python/torch (CPU): `.gpurar`, Deflate e ZIP

Core C++ puro `native/gpurar_core.cpp` → `native/gpurar_core.dll` (~200 KB) e
CLI Rust `native/gpurar-native.exe` (~240 KB, sem dependências, carrega o core
via `LoadLibraryA`/`GPURAR_CORE_DLL`). Medições de 4 MiB no Ryzen 7 5700X,
processo inteiro (parede, inclui startup), mediana de 7 execuções; baseline
`zlib.compressobj(6, DEFLATED, -15)` no mesmo Python, mediana de 5.
Startup da CLI (`--version`): **6,7 ms** (vs 102 ms do `gpurar --help` Python).

| dataset | `.gpurar` alg2 | comp / decomp | Deflate nativo | comp / inflate | ZIP comp / unzip | zlib6 razão / comp / decomp |
|---|---|---|---|---|---|---|
| texto | 5,246 | 570 / 464 ms (7,0 / 8,6 MiB/s) | 5,325 | 195 ms / 27,4 ms (20,5 / 146 MiB/s) | 202 / 35,5 ms | 5,318 / 110 ms / 3,1 ms |
| json | 9,352 | 504 / 379 ms (7,9 / 10,6 MiB/s) | 8,492 | 84,8 ms / 23,9 ms (47,2 / 168 MiB/s) | 91,8 / 31,7 ms | 8,703 / 29,0 ms / 2,7 ms |
| logs | 7,468 | 422 / 421 ms (9,5 / 9,5 MiB/s) | 7,149 | 98,7 ms / 26,1 ms (40,5 / 153 MiB/s) | 107 / 34,2 ms | 7,542 / 31,9 ms / 3,1 ms |
| dna | 2,378 | 509 / 561 ms (7,9 / 7,1 MiB/s) | 3,425 | 424 ms / 31,2 ms (9,4 / 128 MiB/s) | 432 / 39,2 ms | 3,499 / 238 ms / 4,4 ms |
| aleatório | 1,000 | 638 / 23 ms (6,3 / 173 MiB/s) | 1,000 | 88,1 ms / 15,7 ms (45,4 / 255 MiB/s) | 94,3 / 19,8 ms | 1,000 / 87,2 ms / 1,5 ms |

- `.gpurar` alg1/alg2 do core é **byte-idêntico** ao encoder Python (texto,
  json, aleatório, vazio) e interoperável nos dois sentidos; compressão ~16×
  mais rápida que o caminho torch CPU (~0,6 MiB/s).
- Deflate nativo: LZ77 guloso (hash-chain 128, janela 32 KiB), seleção de bloco
  dinâmico/fixo/stored por custo em bits; inflate próprio com tabela de
  decodificação. Razão 0,2–5,5% abaixo do zlib6; compressão ~1,8–2,3× mais
  lenta que o zlib6 (sem lazy matching); inflate 128–255 MiB/s (~7–9× mais
  lento que o zlib C, um símbolo por vez). Streams de ida e volta validados
  contra `zlib` em todos os datasets.
- ZIP nativo: mesmo Deflate + CRC32 do core, cabeçalho/cd/EOCD escritos em
  Rust; +5–10 ms sobre o Deflate; lido por `zipfile`/`zipmod.ler_zip_gpu` e
  escrito pelo `zipfile` lido pela CLI Rust; extração rejeita `..`/absolutos.
- Correção de desempenho: o `out.reserve(out.size()+len)` por cópia de match
  degenerava o inflate para O(n²) (30,7 s em 4 MiB de dna → 30 ms após
  remoção). Guardas de truncamento no `BitReader` e validação de tamanhos
  declarados dos streams antes de alocar.



## Fase 3 — alg1/alg2 `.gpurar` em CUDA nativo sem Python/torch

`native/gpurar_cuda.cu` → `native/gpurar_cuda.dll` (~563 KB, compilado com
`tools/build_gpurar_cuda.ps1`, nvcc 13.5 + CUB, `-arch=sm_86`). Inclui o mesmo
código host de `gpurar_core.cpp` com prefixo `gpurar_cuda_` e troca as etapas
pesadas do payload alg1/alg2 por kernels CUDA próprios; chunks > 8 MiB ou
qualquer falha de CUDA caem no CPU dentro da mesma DLL. Saída **byte-idêntica**
ao core CPU/Python em alg1 e alg2 (texto, json, logs, dna, zeros, aleatório,
vazio, 1 byte, `ab`, multi-chunk) — validado em `tests/test_core_nativo.py`
(`gpurar_cuda_ultimo_motor()` confirma `gpu`/`cpu` em cada payload).

### Kernels nativos (RTX 3060, sm_86)

- **BWT encode**: prefix-doubling circular com chave `u64 = rank[i]<<b |
  rank[i+k]` + `cub::DeviceRadixSort::SortPairs` (end_bit = 2b, só os bits
  significativos) + `k_diff_keys`/`InclusiveSum`/scatter de ranks; SA final por
  `sa[rank[i]] = i`; sentinela/offset/primary idênticos ao CPU.
- **MTF encode/decode**: 1 thread por bloco de 8192 (128 blocos/m, todos em
  paralelo nos SMs), lista + posição em shared (2×257 ints); custo O(rank)
  por símbolo. Lista inicial fixa 0..256 (válida pois os símbolos do BWT vêm
  de bytes + sentinela); ranks inválidos marcam erro e caem no CPU.
- **RLE**: encode com flags de início de run + `InclusiveSum` + scatter de
  inícios + construção `(vals, lens)`; decode com `ExclusiveSum(lens)` e
  expansão por busca binária nos inícios (evita 1 thread escrevendo runs
  longos).
- **unique/inv**: `cub::DeviceRadixSort::SortKeys` int32 nos comprimentos +
  flags/scan/unique + `lower_bound` binário por token. (Primeiro bug
  encontrado: radix sort usava `bit_width(K)` em vez de `bit_width(m)`,
  truncando comprimentos de runs longos; corrigido antes do commit.)
- **Huffman encode**: comprimentos/códigos calculados no host exatamente como
  no core (heap (freq,nó), limite 16, canônico); histograma na GPU;
  `ExclusiveSum` dos tamanhos; `atomicOr` nas palavras de 32 bits e
  `atomicMin` no `raw`; gap array calculado no host com a mesma fórmula de
  min-sufixo (n_words ~centenas de KB D2H por stream).
- **Huffman decode**: 1 thread por palavra de 32 bits; passo 1 conta
  códigos que começam em cada palavra (`gap`), `ExclusiveSum`, passo 2
  preenche a saída; tabela de decodificação construída no host como no core.
- **BWT decode**: LF mapping com `k_lf_block_hist` (tiles de 1024, histograma
  em shared), bases exclusivas por símbolo (`k_lf_scan_blocks`), `k_lf_build`
  (1 thread/tile) e pointer doubling (`nxt`/`dist`) por `bit_length(m)`
  rodadas, escrito direto em bytes já com o offset.

### Desempenho

DLL em processo (4 MiB em chunks de 1 MiB, mediana de 7; CPU core = mesmo
processo):

| dataset | razão | comp CPU | comp CUDA | ganho | decomp CPU | decomp CUDA | ganho |
|---|---|---|---|---|---|---|---|
| texto | 5,246 | 306 ms (13,1 MiB/s) | 43,9 ms (91,2 MiB/s) | 7,0× | 381 ms (10,5) | 53,1 ms (75,3 MiB/s) | 7,2× |
| json | 9,352 | 329 ms (12,2) | 45,1 ms (88,7) | 7,3× | 315 ms (12,7) | 44,7 ms (89,5) | 7,0× |
| logs | 7,468 | 322 ms (12,4) | 47,0 ms (85,1) | 6,9× | 311 ms (12,9) | 47,5 ms (84,2) | 6,5× |
| dna | 2,378 | 519 ms (7,7) | 64,2 ms (62,3) | 8,1× | 498 ms (8,0) | 53,5 ms (74,7) | 9,3× |
| aleatório | 1,000 | 622 ms (6,4) | 147,4 ms (27,1) | 4,2× | 12,2 ms | 12,2 ms | 1,0× |

CLI Rust em processo novo (4 MiB, parede, inclui startup e ~120–150 ms de
inicialização do CUDA runtime; mediana de 5; `--motor cpu` × `--motor cuda`,
bytes idênticos):

| dataset | comp CPU | comp CUDA | ganho | decomp CPU | decomp CUDA | ganho |
|---|---|---|---|---|---|---|
| texto | 490,7 ms | 200,4 ms | 2,4× | 424,2 ms | 203,1 ms | 2,1× |
| json | 493,5 ms | 187,8 ms | 2,6× | 374,6 ms | 185,3 ms | 2,0× |
| logs | 521,7 ms | 193,1 ms | 2,7× | 354,4 ms | 193,0 ms | 1,8× |
| dna | 481,9 ms | 197,0 ms | 2,4× | 454,2 ms | 195,9 ms | 2,3× |
| aleatório | 514,9 ms | 302,8 ms | 1,7× | 23,2 ms | 55,1 ms | 0,4× |

- Startups (CLI `--version`): 6,6 ms (não carrega CUDA nesse caminho).
- Em tamanhos pequenos (32–64 KiB) a DLL CUDA fica ~2–3 ms contra ~1–3,5 ms do
  CPU (overhead de ~10 lançamentos + sincronizações); a partir de ~128 KiB o
  CUDA passa à frente (128 KiB: 4,1 ms vs 8,0 ms comp; 1 MiB: 10,9 ms vs
  91,4 ms; 2 MiB: 23,0 ms vs 270,6 ms). Por isso o `--motor auto` da CLI só
  usa CUDA para `.gpurar` com entrada ≥ 1 MiB comprimindo ou arquivo
  comprimido ≥ 256 KiB descomprimindo; `--motor cuda`/`cpu` forçam.
- Decompressão de `.gpurar` aleatório (chunks raw) não chama kernels: o custo
  no CLI é só `cudaGetDeviceCount` + leitura/escrita; em processo empata com
  o CPU (12,2 ms).
- Correções de robustez: entrada H2D (a primeira versão passava o ponteiro
  host direto ao kernel de init → illegal memory access), `bit_width(m)` no
  radix sort de comprimentos, limites de alfabeto/tamanho e validação de
  streams (tamanho declarado antes de alocar, truncamento Huffman, ranks MTF
  < 257, `uniq` estritamente crescente/positivo, primary < m, fallback CPU em
  qualquer falha).



## Fase 3 — portabilidade Unix, CLI Rust multiplataforma e empacotamento

- **CLI Rust multiplataforma**: `native/cli_rust/src/main.rs` trocou
  `LoadLibraryA/GetModuleFileNameA` por uma camada condicional de plataforma —
  `LoadLibraryA/GetProcAddress` (kernel32) no Windows e `dlopen(RTLD_NOW)/
  dlsym` (`-ldl` no Linux; libSystem no macOS) no Unix, com nomes de biblioteca
  por SO (`gpurar_core.dll` / `gpurar_core.so` / `gpurar_core.dylib` e o mesmo
  para `gpurar_cuda`), `std::env::current_exe()` para localizar candidatos e
  aceitação de prefixo `lib` no Unix. Sem dependências externas no Cargo.
  `cargo check --offline --target x86_64-unknown-linux-gnu` e `--target
  aarch64-apple-darwin` passam; o build/execução Unix é feito por
  `tools/build_native_unix.sh` + `tests/test_core_nativo.py` (CI Linux/macOS).
- **Build Unix** (`tools/build_native_unix.sh`): além de `lz77_cpu`,
  `gpurar_core` e kernels CUDA, compila a CLI Rust via `tools/build_cli_rust.sh`
  (quando `cargo` existe) gerando `native/gpurar-native`, e compila
  `native/gpurar_cuda.{so,dylib}` quando `nvcc` + CCCL estão presentes.
  `tools/build_cli_rust.ps1` continua para Windows.
- **Empacotamento**: `setup.py` agora copia também `gpurar-native(.exe)` para
  `gpurar/native/` no wheel, junto com as 7 DLLs (`gpurar_core`, `gpurar_cuda`,
  `lz77_native`, `lz77_cpu`, `deflate_pack`, `inflate_native`, `rans_native`):
  wheel Windows `gpu_rar-0.2.0-py3-none-win_amd64.whl` ~892 KB; extraído, o
  `gpurar-native.exe` em `gpurar/native/` roda sem Python e usa `--motor auto`
  com CUDA (testado roundtrip de 1,5 MB). `gpurar_cuda.dll` depende só do
  runtime MSVC (cudart estático), então o wheel não precisa de DLLs CUDA
  extras. `tools/empacotar_windows.ps1` copia `gpurar-native.exe` para a raiz
  do portátil e para `native/`; testado com `-SemDeps` (~237 MB) — CLI na raiz
  com CUDA auto e roundtrip ok; `tools/gpurar.iss` inclui tudo por recursão.
- **CI**: artefatos passam a incluir `native/gpurar-native`; testes da CLI
  Rust rodam em Linux/macOS além do Windows (seções CUDA são puladas quando
  DLL/GPU ausentes).



## Fase 3 — fuzz determinístico e hardening dos decoders nativos

Nova suíte `tests/test_fuzz_nativo.py` (seed padrão `0xC0FFEE`, configurável por
`GPURAR_FUZZ_SEED`; roda em
Windows/Linux/macOS; CUDA/CLI são pulados se ausentes). Cobre:

- **`.gpurar` CPU**: 4 blobs válidos (texto, zeros, aleatório, alg1/alg2,
  multi-chunk) → todo prefixo próprio amostrado (17–18 cortes cada) é
  rejeitado; 140 mutações (truncar, flip de bits, sobrescrever trechos, lixo
  no fim, cabeçalho com bytes extremos) retornam 0/1 com erro não vazio, pior
  tempo 4,1 ms; 11 entradas de lixo/cabeçalho inválido rejeitadas; chunk
  declarando 17 MiB em payload de 1 byte rejeitado em <0,1 ms sem alocar;
  chunk raw com `comp != clen` rejeitado; `gpurar_decompress_limit` com
  `max_out = n-1`/`n`/`0` rejeita/aceita/rejeita conforme esperado.
- **Deflate CPU**: streams dinâmico/fixo/stored → todos os truncamentos
  (95/40/504 cortes) rejeitados pelo `BitReader` endurecido; 129 mutações/lixo
  sem travar; bomba de 4 MiB de zeros (4.080 B comprimidos) rejeitada com
  limite 1 MiB em 2,2 ms, aceita com limite exato 4 MiB, rejeitada com
  limite 0.
- **CUDA**: 44 entradas mutadas/lixo produzem o mesmo `rc` e os mesmos bytes
  do CPU (inclui fallback CPU interno); blob válido decodifica; `*_limit` no
  CUDA rejeita acima do limite.
- **CLI Rust**: `unzip` rejeita zip bomb declarada (4 MiB > `--limite-mib 1`)
  indicando entrada/limite e sem criar arquivo; aceita a mesma entrada com
  limite 8 MiB; ZIP com `usize` central subdeclarado (100 B para stream que
  expande 4 MiB) aborta em ~9 ms via inflate limitado ao `usize`; duas
  entradas de 700 KiB excedem limite total de 1 MiB; `inflate --limite-mib 1`
  rejeita bomba de 4 MiB (JSON `ok:false`, sem arquivo); `decompress
  --limite-mib 1` rejeita `.gpurar` > 1 MiB e o limite default (1024 MiB)
  decodifica; `--chunk-mib 17` rejeitado; `.gpurar`/Deflate/ZIP mutados e
  lixo tratados sem crash.

Mudanças de código correspondentes:

- **Core C++** (`gpurar_core.cpp`): `decode_payload` valida `Σ uniq[inv[i]]
  == clen + 1` (o +1 é o sentinela da BWT) **antes** de alocar as estruturas
  do chunk; `decode_huff` exige `n_bits <= n_words*32`, símbolos ≤ 2^20 e
  saída ≤ 2^25; `bwt_decode` aceita símbolos ≤ 256; `.gpurar` rejeita chunks
  > 16 MiB, saída total acima de `max_out`, `comp != clen` em chunk raw e
  dados extras no fim (após o último chunk); limites `GPURAR_MAX_CHUNK =
  16 MiB`, saída padrão 1 GiB, teto 4 GiB; compressão também valida
  `chunk_size <= 16 MiB`; novos exports `gpurar_decompress_limit` e
  `deflate_decompress_limit` (prefixados também no CUDA DLL); inflate checa
  o limite antes de literal/match/stored (inclui `max_out = 0` = sem saída
  não vazia).
- **CLI Rust**: resolve os símbolos `*_limit` no core e no CUDA; `--limite-mib
  N` (default 1024, `N >= 1`) para `decompress`/`inflate`/`unzip`; `unzip`
  checa `usize` por entrada e total antes de inflar e passa `usize` como
  limite ao inflate (bloqueia bombas declaradas e subdeclaradas); `--chunk-mib
  <= 16`; `--limite-mib` documentado no `--help`.
- **CI**: `test_fuzz_nativo.py` adicionado à lista de testes (roda em
  Windows/Linux/macOS; sem CUDA/GPU as seções CUDA são puladas).



## Fase 4A — Deflate/ZIP CUDA nativo na CLI Rust (sem Python/torch)

`native/gpurar_cuda.{dll,so,dylib}` passou a linkar `lz77_native.cu`,
`deflate_pack.cu`, `inflate_native.cu` e `lz77_cpu.cpp` junto com
`gpurar_cuda.cu` (`tools/build_gpurar_cuda.ps1`; `build_native_unix.sh` com
nvcc+CCCL). O encadeamento do Deflate no host é C++ puro (sem torch/numpy) e
porta fielmente `gpurar/deflate.py`: LZ77 guloso CUDA ou Pareto CUDA + DP
ótimo de CPU (`podar`/`iteracoes`), escolha de bloco dinâmico/fixo/stored,
cabeçalhos RLE de comprimentos, bit-packing CUDA (`gpurar_pack_block`),
junção contígua de blocos e CRC32 do core. Exporta
`gpurar_cuda_deflate_compress_gpu`, `gpurar_cuda_inflate_gpu` e mantém
`gpurar_inflate_batch`; o núcleo CPU ganhou `gpurar_core_deflate_compress_ex`
(parsing 0/1, `podar`, `iteracoes`, `workers`, com DP de `lz77_cpu.cpp`
linkado). A saída CUDA é **byte-idêntica ao caminho CUDA do Python** em guloso
e ótimo (texto, json, logs, dna, zeros, aleatório, vazio, 1 byte; validado em
`tests/test_cuda_deflate.py` contra `deflate.comprimir_deflate(device="cuda",
motor="cuda")` e `zlib.decompress`).

### Desempenho — DLL em processo

8 MiB, chunks de 1 MiB, guloso (`chunk 1 MiB`, mediana de 5/3):

| dataset | razão GPU/CPU | comp GPU | comp CPU | ganho | inflate CPU | inflate CUDA (1 stream) |
|---|---|---|---|---|---|---|
| texto | 5,325 | 61,1 ms (130,9 MiB/s) | 371,9 ms (21,5 MiB/s) | 6,1× | 33,6 ms (238 MiB/s) | 1540 ms (5,2 MiB/s) |
| json | 8,517 | 60,0 ms (133,3) | 147,1 ms (54,4) | 2,5× | 26,3 ms (304) | 1484 ms |
| logs | 7,131 | 63,1 ms (126,8) | 180,7 ms (44,3) | 2,9× | 30,2 ms (265) | 1093 ms |
| dna | 3,424 | 59,0 ms (135,7) | 841,4 ms (9,5) | 14,3× | 42,0 ms (190) | 1372 ms |
| aleatório | 1,000 | 67,1 ms (119,2) | 126,7 ms (63,1) | 1,9× | 8,2 ms (977) | 1076 ms |

Parsing ótimo 4 MiB, chunks de 1 MiB (`podar=3, iteracoes=3`):

| dataset | razão | comp GPU | comp CPU | ganho |
|---|---|---|---|---|
| texto | 5,724 | 238,7 ms (16,8 MiB/s) | 1806,5 ms (2,2 MiB/s) | 7,6× |
| json | 9,991 | 262,9 ms (15,2) | 1938,9 ms (2,1) | 7,4× |
| logs | 8,790 | 412,1 ms (9,7) | 1891,8 ms (2,1) | 4,6× |
| dna | 3,603 | 305,5 ms (13,1) | 2858,8 ms (1,4) | 9,4× |

### Desempenho — CLI Rust em processo novo

32 MiB, guloso, chunks de 1 MiB, `--motor cpu` × `--motor cuda`, mediana de 2
(inclui startup e init CUDA ~120–150 ms):

| dataset | CPU | CUDA | ganho | razão |
|---|---|---|---|---|
| texto | 1829 ms (17,5 MiB/s) | 523 ms (61,1 MiB/s) | 3,50× | 5,326 |
| json | 872 ms (36,7) | 447 ms (71,6) | 1,95× | 8,607 |
| logs | 1402 ms (22,8) | 516 ms (62,0) | 2,72× | 7,126 |
| dna | 4304 ms (7,4) | 460 ms (69,6) | 9,37× | 3,425 |
| aleatório | 972 ms (32,9) | 606 ms (52,8) | 1,60× | 1,000 |

Em 8 MiB em processo novo o init CUDA domina (ex.: texto 214 ms CUDA vs 385 ms
CPU; json 219 ms CUDA vs 161 ms CPU), por isso o `--motor auto` só usa CUDA em
`deflate`/`zip` a partir de **16 MiB** (e `.gpurar` ≥1 MiB comp / ≥256 KiB
decomp). `--motor cuda` força em qualquer tamanho.

### Inflate CUDA: stream única × lote

O kernel `inflate_native.cu` é 1 thread por stream: para uma stream única a
GPU faz ~5–8 MiB/s, bem abaixo do inflate CPU nativo (190–304 MiB/s). Por
isso `inflate` no CLI é sempre CPU (e `--motor cuda` explícito retorna erro
claro), enquanto o `unzip` usa inflate CUDA **em lote** quando há muitas
entradas pequenas (heurística: ≥64 entradas e média ≤64 KiB; caso contrário
CPU e o JSON informa o motor efetivo). Kernel em processo (sem I/O de
arquivos):

| perfil | kernel CUDA | CPU (core) | ganho |
|---|---|---|---|
| 2048 × 4 KiB (8 MiB) | 6,3 ms (1271 MiB/s) | 52,1 ms (154 MiB/s) | 8,28× |
| 1024 × 16 KiB (16 MiB) | 15,0 ms (1067 MiB/s) | 70,9 ms (226 MiB/s) | 4,73× |
| 256 × 64 KiB (16 MiB) | 39,9 ms (401 MiB/s) | 57,5 ms (278 MiB/s) | 1,44× |
| 64 × 256 KiB (16 MiB) | 116,9 ms (137 MiB/s) | 57,0 ms (281 MiB/s) | 0,49× |
| 8 × 1 MiB (8 MiB) | 204,1 ms (39 MiB/s) | 30,6 ms (261 MiB/s) | 0,15× |

Em ZIPs com muitos arquivos o custo de escrita em disco domina o CLI; o
ganho do lote aparece quando o tempo de decodificação é relevante (muitas
entradas ou contexto CUDA já aquecido, ex.: daemon/GUI). `gpurar_cuda_inflate_gpu`
(stream única) continua exportado e é testado com limites/truncados/fuzz em
`tests/test_cuda_deflate.py` (54 streams mutados sem crash; bomba de 4 MiB
rejeitada com limite 1 MiB em 39 ms).

### Decisões e correções

- `gpurar_cuda.cu` é compilado com 5 TUs; `gpurar_core.cpp` incluído por
  `gpurar_cuda.cu` e `lz77_cpu.cpp` linkado à parte (sem conflitos de símbolos).
- `gpurar_core_deflate_compress_ex` adiciona parsing ótimo de CPU ao core;
  `deflate_compress` original mantém o comportamento guloso.
- CLI: `--parsing`, `--podar`, `--iteracoes`, `--workers` aceitos em
  `deflate`/`zip`; `workers` é aceito por paridade e o processamento é
  sequencial no núcleo nativo (pendência opcional de paralelismo).
- `--motor auto`: `.gpurar` 1 MiB/256 KiB; `deflate`/`zip` 16 MiB;
  `unzip` em lote 8 MiB (com heurística de entradas). `inflate` é CPU.
- Testes novos: `tests/test_cuda_deflate.py` (55 checagens, incluindo
  byte-identidade com Python CUDA, limites, fuzz e CLI CPU/CUDA/ZIP em lote)
  adicionado ao CI (pulado sem DLL/GPU) e `tests/test_fuzz_nativo.py`
  estendido com as opções novas/hardening do caminho CUDA.



## Fase 4B — GUI de produto em Tauri v2 (desktop/)

Novo app em `desktop/`: backend Rust (`desktop/src-tauri`, Tauri 2.13, tray-icon,
rfd, serde_json) + frontend estático HTML/CSS/JS (`desktop/ui`, sem npm/bundler,
embutido via `frontendDist: "../ui"`, `withGlobalTauri: true`). O backend fala
direto com a CLI nativa `gpurar-native` (sem Python/torch/daemon):
`jobs.rs` localiza o binário (`GPURAR_NATIVE_BIN`, ao lado do exe, `native/`,
`resources/`, ancestrais do repositório, cwd), valida parâmetros e monta os
argumentos de todas as operações, executa em processo filho com
`CREATE_NO_WINDOW`, lê stdout/stderr em threads e devolve o JSON do resultado.
`main.rs` expõe `executar_job`, `cancelar_execucao` (kill do filho), `estado_app`,
`escolher_arquivos`, `escolher_pasta`, `escolher_salvar`; bandeja do sistema
(Mostrar janela/Sair; clique esquerdo mostra; X oculta para a bandeja).

### Funcionalidades da GUI

- Fila com drag-and-drop nativo (`tauri://drag-drop`), botão de arquivos (`rfd`),
  operação automática pela extensão (`.gpurar`, `.deflate`, `.zip`) ou explícita
  (comprimir/descomprimir `.gpurar`/Deflate, criar ZIP agrupando arquivos,
  extrair ZIP), saída editável por item + botão "Escolher…".
- Perfis persistentes (`localStorage`): Rápido, Equilibrado (padrão), Máxima
  compressão (Deflate ótimo), ZIP rápido, Personalizado; opções avançadas:
  motor `auto/cpu/cuda`, algoritmo `.gpurar` 1/2, parsing `guloso/otimo`,
  podar, iterações, workers, chunk MiB, método ZIP, limite de extração MiB.
- Progresso da fila (concluídas/total + barra + tarefa atual), cancelamento por
  kill do processo filho, registro com timestamps e saída resumida, histórico
  local das últimas 40 tarefas (status, razão, tempo, motor, bytes, erro), tema
  claro/escuro, toasts, banner de CLI ausente e chips de status do núcleo.
- Backend valida operação, motor, parsing, podar/iterações/workers, chunk
  (0–16 MiB), algoritmo, método e limite (≥1 MiB) antes de executar;
  `deflate_decompress` usa CPU quando `cuda` é selecionado (inflate stream única
  é sempre CPU).

### Build, testes e medições

- `tools/build_desktop.ps1` compila os nativos se faltarem, roda
  `cargo build --release` e monta `dist/gpurar-desktop/` com
  `gpurar-desktop.exe`, `gpurar-native.exe`, `gpurar_core.dll`,
  `gpurar_cuda.dll` e `LEIA-ME.txt`.
- `cargo test --release --manifest-path desktop/src-tauri/Cargo.toml`: 3 testes
  ok (montagem de args de todas as operações; rejeição de parâmetros inválidos;
  round-trip `.gpurar` via CLI nativa em pasta temporária).
- `gpurar-desktop.exe`: **3,46 MB** (LTO/strip, sem torch); pacote
  `dist/gpurar-desktop/`: **~5,0 MB** (GUI + CLI + 2 DLLs do núcleo; meta
  ≲20 MB atendida).
- Startup medido (spawn → hook `setup`, que grava `GPURAR_STARTUP_LOG`, 5
  execuções): 1ª série ~0,98 s (min 0,90, max 1,30); 2ª série (WebView2 em
  cache quente, exe de `dist/`): **mediana 0,51 s** (min 0,41, max 0,56).
  Dominado pelo WebView2/Tauri; **acima** da meta inicial de ≲300 ms (estimativa
  para WebView). O núcleo nativo isolado abre em ~7 ms e o tkinter atual em
  ~207 ms; Qt nativo seria a alternativa se o arranque <300 ms for requisito.
- Checagem estática do frontend: 33 IDs no HTML, 32 referências no JS, nenhuma
  faltando; `node --check desktop/ui/app.js` ok. Smoke de inicialização no exe
  do repositório e no de `dist/` (processo vivo, setup concluído).
- Limites conhecidos: progresso por tarefa/fila (não há percentual por chunk no
  CLI nativo); sem teste E2E clicando na UI; empacotamento MSI/NSIS e recursos
  embutidos (`gpurar-native` + DLLs) ficam para 4C; rfd/WebKit em Linux/macOS
  não exercitados localmente (somente Windows).



## Fase 4C — Releases e distribuição

- **Recursos embutidos no bundle Tauri**: `tauri.conf.json` inclui
  `resources/*`; `tools/build_desktop.ps1` copia `gpurar-native.exe`,
  `gpurar_core.dll` e `gpurar_cuda.dll` para `desktop/src-tauri/resources/`
  antes do build; `jobs.rs`/`main.rs` registram `resource_dir()` do Tauri e
  procuram a CLI/DLLs em `resources/` (e subpastas), mantendo o fallback por
  ancestrais/`GPURAR_NATIVE_BIN`.
- **Geração local Windows** (`tools/gerar_release.ps1`, `dist/release/v0.2.0/`;
  tamanhos da regeração com os binários da Fase 4D):

| artefato | tamanho | observação |
|---|---|---|
| `gpu_rar-0.2.0-py3-none-win_amd64.whl` | 1,15 MB | wheel da plataforma com DLLs + `gpurar-native.exe` |
| `gpurar-native-0.2.0-win-x64.zip` | 0,69 MB | CLI nativa + core/cuda DLLs + LEIA-ME |
| `gpurar-desktop-0.2.0-win-x64.zip` | 2,00 MB | GUI Tauri + CLI + DLLs + LEIA-ME |
| `gpu-rar_0.2.0_x64-setup.exe` | 1,60 MB | bundle Tauri NSIS com `resources/` embutidos |
| `gpu-rar_0.2.0_x64_en-US.msi` | 2,37 MB | bundle Tauri MSI (WiX) |
| `gpurar-desktop-setup-0.2.0.exe` | 3,42 MB | instalador Inno Setup compilado (`gpurar-desktop.iss`) |
| `gpurar-setup-0.2.0.exe` | 34,97 MB | instalador Inno Setup do portátil Python `-SemDeps` (Fase 5) |
| `CHANGELOG.md` | — | git log desde a tag anterior (ou últimas 60 mudanças) |
| `SHA256SUMS.txt` | — | SHA-256 de todos os arquivos da release |

- **Ferramentas**: `tools/gerar_release.ps1` (Windows; `-PularTauri`,
  `-PularInno`, `-BaixarInno`, `-SemMeta`), `tools/gerar_release_unix.sh`
  (Linux/macOS; wheel + `gpurar-native-<versao>-<os>-<arch>.tar.gz`, POSIX),
  `tools/compilar_instalador.ps1` (`-Tipo desktop|portatil`, procura ISCC em
  `ISCC_EXE`/PATH/Program Files/temp; `-BaixarInno` baixa o Inno Setup 7.1.1
  do GitHub e instala `/CURRENTUSER` em pasta temporária sem admin),
  `tools/gpurar-desktop.iss` (pt-BR + inglês, atalhos GUI/CLI/desktop),
  `tools/assinar_windows.ps1` (template Authenticode; só assina com
  `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD`), `tools/gpurar.iss`
  (template do portátil Python, mantido).
- **Workflow** `.github/workflows/release.yml`: `push` de tags `v*` ou
  `workflow_dispatch` com input `tag`; jobs `windows` (MSVC + core/CLI +
  Inno Setup via choco + `gerar_release.ps1` + checagem de artefatos),
  `linux` e `macos` (Rust + `build_native_unix.sh` + `gerar_release_unix.sh`
  com `SEM_META=1`), e `publish` (baixa artifacts, gera `CHANGELOG.md` e
  `SHA256SUMS.txt` global, cria GitHub Release com
  `softprops/action-gh-release@v2`). Segredos de assinatura documentados no
  topo do workflow. CI de release compila apenas CPU (sem CUDA redist);
  `gpurar_cuda.dll` é incluído quando a release é gerada localmente com CUDA.
- **Validação local**: `gerar_release.ps1` completo executado; PyYAML
  validou `ci.yml` e `release.yml`; SHA-256 conferido; instalador Inno
  instalado silenciosamente em pasta temporária (arquivos presentes,
  `gpurar-desktop.exe` inicia com setup ok); bundle NSIS Tauri instalado
  silenciosamente em pasta temporária (`resources/gpurar-native.exe`,
  `resources/gpurar_core.dll`, `resources/gpurar_cuda.dll` presentes; exe
  inicia com setup ok); `cargo test --release` do desktop ok. Não validado
  localmente: execução real no GitHub Actions (Linux/macOS), assinatura com
  certificado real e compilação do instalador do portátil Python
  (`tools/gpurar.iss`).



## Fase 4D — progresso nativo, workers>1 e CI CUDA/fuzz contínuo

### `--progresso` (CLI + GUI)

- Core/CUDA ganharam exports `*_progresso` com callback C
  `void (*)(uint64_t feito, uint64_t total, void* user)`: `.gpurar` compress e
  decompress chamam por chunk; Deflate compress por chunk; Deflate
  decompress/inflate por bloco (`total=0`, tamanho desconhecido); ZIP/unzip na
  CLI Rust emitem por entrada/arquivo escrito.
- CLI Rust `--progresso`: eventos no stderr no formato do CLI Python
  `{"evento":"progresso","comando":...,"feito":...,"total":...,"pct":...}`,
  monotônicos e com `pct=100` no fim (exceto inflate stream única, `total=0`).
  Stdout com `--json` permanece uma única linha JSON. Exemplo (deflate 300 KB,
  chunk 50 KiB): 6 eventos, de 52.428/300.000 (17%) até 300.000/300.000 (100%).
- GUI Tauri: backend executa a CLI com `--progresso`, lê o stderr linha a
  linha e emite evento Tauri `job-progresso` `{id, feito, total, pct}`; o
  frontend atualiza a barra e o texto “42% · 1.0 MiB / 2.4 MiB” do item em
  execução, além do resumo da fila.

### `workers>1` (4 MiB, chunk 1 MiB, podar=3, iterações=2, mediana de 2)

| dataset | parsing | CPU w1 | CPU w4 | ganho CPU | CPU w8 | GPU w1 | GPU w4 | ganho GPU |
|---|---|---|---|---|---|---|---|---|
| texto | guloso | 185 ms | 96 ms | 1,94× | 96 ms | 30 ms | 30 ms | 1,01× |
| texto | ótimo | 1333 ms | 414 ms | 3,22× | 423 ms | 159 ms | 104 ms | 1,53× |
| json | guloso | 74 ms | 48 ms | 1,54× | 48 ms | 44 ms | 30 ms | 1,47×* |
| json | ótimo | 1421 ms | 430 ms | 3,31× | 429 ms | 142 ms | 103 ms | 1,38× |
| dna | guloso | 406 ms | 181 ms | 2,25× | 179 ms | 29 ms | 30 ms | 1,00× |
| dna | ótimo | 2455 ms | 752 ms | 3,26× | 733 ms | 188 ms | 113 ms | 1,66× |

\* o guloso CUDA não é paralelizado por `workers` (matching GPU em buffers
estáticos); a diferença de tempo na 1ª chamada é efeito de cache/clock.
Todas as combinações `workers` 0/1/4/8 produzem bytes **idênticos** ao serial,
validado por SHA/zlib em `tests/test_progresso_workers.py` (CPU e CUDA) e
contra o caminho CUDA do Python em `tests/test_cuda_deflate.py`. O ganho do
DP ótimo CUDA (1,38–1,66×) reflete a fase de Pareto GPU sequencial + DP CPU
paralelo. No 5700X (4 núcleos físicos/8 lógicos), 4 e 8 threads empatam.

### CI CUDA e fuzz contínuo

- `.github/workflows/cuda.yml` (`workflow_dispatch`, runner self-hosted
  Windows com labels `self-hosted, windows, gpu`): compila core/CLI/CUDA e
  roda `test_core_nativo`, `test_cuda_deflate`, `test_progresso_workers` e
  `test_fuzz_nativo`, publicando DLLs/EXE. `tools/build_gpurar_cuda.ps1`
  autodetecta CUDA Toolkit padrão (`CUDA_PATH`, `Program Files\NVIDIA GPU
  Computing Toolkit\CUDA\v*`, `nvcc` no PATH) se o CUDA redist local não
  existir.
- `.github/workflows/fuzz.yml` (cron noturno `23 3 * * *` + manual): Linux,
  compila core/CLI CPU com `build_native_unix.sh` e roda
  `tests/test_fuzz_nativo.py` em matriz de seeds `[12648430, 42, 2026,
  987654321]` via `GPURAR_FUZZ_SEED` (testado localmente também com seed 42).
- Nova suíte `tests/test_progresso_workers.py` (14 checagens) adicionada ao
  CI; total **11 suítes verdes**; `cargo test --release` do desktop (3 testes)
  ok; YAML de `ci.yml`, `release.yml`, `cuda.yml` e `fuzz.yml` validado com
  PyYAML. Limites: workflows CUDA/fuzz não executados no GitHub Actions real;
  autodetecção de CUDA Toolkit padrão não exercitada localmente (só redist);
  fuzz contínuo é determinístico em Python (libFuzzer/ASan como evolução
  futura); `workers` não paraleliza o guloso CUDA.



## Fase 5 (opcional) — libFuzzer/ASan, portátil Python compilado, assinatura testada e lint

- **libFuzzer/ASan**: `native/fuzz_target.cpp` exercita por entrada `.gpurar`
  (limites 1 MiB/64 B), Deflate cru (1 MiB/64 B) e `decode_payload` (alg1/alg2)
  sem framing/CRC; exceções absorvidas, erros de memória detectados pelo ASan.
  `tools/build_fuzz_asan.ps1` (MSVC `/fsanitize=address` standalone) validado
  localmente: seed 12648430 com 3000 iterações e seed 42 com 1500 iterações,
  ambos `fuzz standalone ok` sem erros. `.github/workflows/fuzz.yml` agora tem
  job `asan` (clang++ `-fsanitize=fuzzer,address`: standalone ASan 5000
  iterações + libFuzzer 45 s com corpus `.gpurar`/Deflate reais) e job `lint`.
- **Portátil Python compilado**: `tools/gerar_release.ps1 -ComPortatil` gerou
  `gpurar-setup-0.2.0.exe` (34,97 MB; pasta portátil `-SemDeps` ~237 MB +
  LZMA2, compilação ISCC 29,6 s). Instalado silenciosamente em pasta temporária:
  `gpurar.cmd --version` → `gpurar 0.2.0`; `gpurar-native.exe --version` →
  `gpurar-native 0.2.0 (core 0.2.0)`; removido pelo desinstalador. A release
  final local `dist/release/v0.2.0/` tem 9 arquivos (+ CHANGELOG/SHA256SUMS) e
  todos os SHA-256 conferem; `release.yml` passa `-ComPortatil` e verifica o
  artefato.
- **Assinatura com certificado de teste**: `tools/testar_assinatura.ps1` cria
  certificado code-signing self-signed temporário (`CurrentUser\My`), exporta
  PFX em base64/senha, chama `tools/assinar_windows.ps1` (signtool do Windows
  Kits `10.0.26100.0`), verifica `Get-AuthenticodeSignature`
  (SignerCertificate `CN=gpu-rar teste local`, thumbprint igual ao certificado
  de teste, Status `UnknownError` esperado por não alterar a raiz confiável) e
  limpa certificado/arquivos. Saída: `Successfully signed` + verificação ok.
  (Uma tentativa inicial de importar o certificado em `CurrentUser\Root`
  mostrou prompt do Windows — removida para manter o teste não interativo.)
- **Lint**: `.github/actionlint.yaml` (`self-hosted-runner: labels: [gpu]`);
  actionlint 1.7.12 passou com exit 0 nos 4 workflows; PyYAML ok. O `fuzz.yml`
  ganhou job `lint` (docker `rhysd/actionlint:latest`).
- **Pendências externas**: execução real dos workflows de release/CUDA/asan no
  GitHub Actions (runner self-hosted GPU + secrets de CA); certificado de CA
  real; portátil com torch/CUDA (~3,3 GB) pode ser gerado localmente (a
  release automática inclui o `-SemDeps` de 34,97 MB).



## Fase 6 — Onda 0 (codecs livres: registro, RLE/LZSS/LZW/LZRW/LZP/Huffman/Deflate e filtros)

Data: 2026-12-20. Escopo entregue (detalhes em `docs/codecs-livres.md` e
`docs/evolucao.md`): `native/gpurar_codec_api.h`, mini-header de payload de
16 bytes, registro com 31 codecs (9 implementados: alg1, alg2, rle=12, lzss=13,
lzw=14, lzrw=15, lzp=16, huffman=29, deflate=30), codecs próprios em
`native/gpurar_codecs_impl.h`, filtros delta/bcj_x86/shuffle4, API C
(`codec_total/info/id_por_nome/comprimir/descomprimir`, compressão ex com
nível/filtro), CLI Rust (`codecs`, `--algoritmo nome|id`, `--nivel`,
`--filtro`), `THIRD_PARTY_NOTICES.md` e a 12ª suíte `tests/test_codecs.py`.
Algoritmos são **CPU** nesta onda (GPU opcional fica para ondas seguintes;
`gpurar_cuda` presente com `--motor cuda` usa fallback CPU e reporta motor CPU).

### Benchmark (4 MiB misto, CLI `gpurar-native`, CPU, chunk 1 MiB, mediana de 7)

Dataset determinístico: 4 MiB de texto repetitivo + bytes 0..255 repetidos +
300 KiB pseudoaleatórios (seed 20261220), recortado em 4 MiB; cada execução
inclui startup da CLI e escrita em disco. Compressão e descompressão testadas
com roundtrip validado por hash; mediana de 7 execuções (Ryzen 7 5700X).

| codec | ID | razão | compressão (MiB/s) | descompressão (MiB/s) | observação |
|---|---:|---:|---:|---:|---|
| `rle` | 12 | 1,00× | 129,4 | 175,0 | PackBits; 4 chunks caíram em stored (payload >= chunk) |
| `lzss` | 13 | 5,26× | 141,7 | 133,4 | janela 4 KiB, match 3–18, hash chain 32 |
| `lzw` | 14 | 3,72× | 63,1 | 124,0 | 9–16 bits MSB-first; dicionário até 65.536 |
| `lzrw` | 15 | 4,75× | 143,0 | 152,8 | LZRW1-like, hash 12 bits de entrada única |
| `lzp` | 16 | 12,39× | 152,9 | 116,1 | contexto 4 B, tabela 64K, min match 8 |
| `huffman` | 29 | 1,42× | 64,3 | 63,1 | Huffman canônico estático por bytes (freqs u32) |
| `deflate` | 30 | 13,20× | 92,2 | 128,4 | Deflate RFC 1951 raw existente por chunk |

Saída do `rle` = 4.194.412 bytes (4 MiB + headers de chunks/arquivo) porque os
chunks foram armazenados sem compressão; as demais saídas foram gravadas em
diretório temporário da execução. Razões/tempos servem de linha de base para as
Ondas 1–3; números de outros datasets podem variar.

### Validação e testes

- `tests/test_codecs.py` (12ª suíte): **tudo certo** — registry/API C (31
  entradas, 9 implementados), mini-header, roundtrip e interoperabilidade nos
  dois sentidos com encoders/decoders Python puros para RLE PackBits, LZSS,
  LZW, LZRW, LZP, Huffman canônico e filtros delta/bcj/shuffle, mais Deflate
  contra `zlib` raw (`-15`), inclusive vazio, 1 byte, repetitivo, texto,
  estruturado, aleatório e BCJ; `max_out` menor rejeitado; 7 truncamentos por
  codec rejeitados sem crash; amostra de 118.240 B roundtrip; CLI `codecs`
  texto/JSON, `--algoritmo` por nome e número, `--filtro` via CLI, progresso
  em 3 chunks monotônico até 100%, erros esperados (lz4 planejado, nível
  inválido, filtro em alg1/alg2, nome desconhecido), alg1/alg2 preservados e
  fallback CPU com `gpurar_cuda` presente.
- **12 suítes Python verdes** (`test_roundtrip`, `test_arquivo`, `test_mtf_par`,
  `test_native`, `test_zip_deflate`, `test_cli`, `test_daemon`,
  `test_core_nativo`, `test_cuda_deflate`, `test_progresso_workers`,
  `test_fuzz_nativo`, `test_codecs`); `cargo test --release` do desktop: 3 ok.
- **Fuzz/ASan**: `native/fuzz_target.cpp` ampliado para sintetizar mini-header
  válido e chamar `codec_decode_payload` nos 7 codecs (teto 4096 B) e, no modo
  standalone, semear corpos válidos + 150 mutações/truncamentos por codec;
  `tools/build_fuzz_asan.ps1` compilou com MSVC `/fsanitize=address` e rodou
  seed 42 com 600 iterações + sementes: `fuzz standalone ok`, sem erros.
- **Builds afetados**: `gpurar_core.dll` (320.512 bytes), `gpurar_cuda.dll`
  (1.318.912 bytes), `gpurar-native.exe` (268.288 bytes) recompilados;
  `ci.yml` e `cuda.yml` executam `test_codecs.py`. Ação lint/YAML revalidada
  com actionlint/PyYAML.
- **Limitações assumidas na Onda 0**: codecs novos ainda sem aceleração GPU,
  sem níveis (`--nivel` só 0) e sem `workers>1` dentro do codec; `.gpurar`
  antigo (alg1/alg2) e Deflate/ZIP existentes permanecem inalterados; release
  local `dist/release/v0.2.0/` não foi regenerada nesta onda (fica para a
  Onda 5/produto); Python CLI/daemon/GUI ainda não expõem `--algoritmo` dos
  codecs novos (Onda 5).



## Fase 6 — Onda 1 (codecs LZ rápidos e frames LZ4/Snappy)

Data: 2026-12-21. Escopo entregue (detalhes em `docs/codecs-livres.md` e
`docs/evolucao.md`): `native/gpurar_codecs_lz_impl.h` com **LZ4** block raw
(níveis 0/1 fast e 2..12 HC), **Snappy** raw block, **LZF** (liblzf),
**FastLZ** níveis 1/2 (incluindo distância far do nível 2), **LZAV** v7.2
(`native/third_party/lzav.h` vendorizado, MIT, mref=5/formato 4), **LZJB**
próprio, **LZFX** (alias com streams 100% LZF) e **Lizard/LZ5** níveis 10..19
(codewords LZ4, blocos de 128 KiB/5 streams); registro IDs 3..10 implementado
(`gpu=1` em 3/4/5/9). Frames padrão via API C `gpurar_core_codec_frame_comprimir/
descomprimir` e CLI `gpurar-native codec <compress|decompress> ... --frame`:
**LZ4 frame** (magic 0x184D2204, FLG 0x6C, BD 0x40/blocos 64 KiB, content
size 8 B, header checksum xxh32>>8, endmark 0, content checksum xxh32;
decoder aceita blocos dependentes e frames concatenados) e **Snappy framing**
(stream identifier sNaPpY, chunks 0x00/0x01 com CRC32C mascarado, padding e
skippable; chunks reservados rejeitados). `--nivel` validado por codec (LZ4
0..12, FastLZ 1..2, Lizard 10..19; 0 = default) e `--frame` restrito a
`codec`/LZ4/Snappy. Codecs em CPU por padrão; a aceleração **GPU em lote**
de LZ4/Snappy/LZF/LZFX foi implementada depois e é usada com `--motor cuda`
(`auto` mantém CPU) — ver seção GPU em lote abaixo.

### Benchmark (4 MiB misto, CLI `gpurar-native`, CPU, chunk 1 MiB, mediana de 7)

Dataset determinístico: 4 MiB de texto repetitivo + bytes 0..255 repetidos +
300 KiB pseudoaleatórios (seed 20261221), recortado em 4 MiB; cada execução
inclui startup da CLI e escrita em disco; roundtrip validado por hash (Ryzen 7
5700X). `nivel 0` usa o default do codec; Lizard testado no nível 17.

| codec | ID | nível | razão | compressão (MiB/s) | descompressão (MiB/s) |
|---|---:|---:|---:|---:|---:|
| `lz4` | 3 | 0/1 | 13,21× | 170,6 | 148,8 |
| `lz4` | 3 | 9 (HC) | 13,21× | 171,0 | 150,6 |
| `snappy` | 4 | 0 | 8,67× | 185,0 | 150,5 |
| `lzf` | 5 | 0 | 11,73× | 155,9 | 148,6 |
| `fastlz` | 6 | 1 | 11,64× | 159,6 | 153,4 |
| `fastlz` | 6 | 2 | 11,18× | 168,3 | 155,3 |
| `lzav` | 7 | 0 | 13,78× | 204,0 | 179,8 |
| `lzjb` | 8 | 0 | 6,32× | 175,4 | 149,3 |
| `lzfx` | 9 | 0 | 11,73× | 155,3 | 150,7 |
| `lizard` | 10 | 17 | 13,78× | 185,3 | 152,1 |

Os codecs novos em geral têm throughput de parede similar (~150–185 MiB/s
comp/descomp) porque o tempo inclui startup da CLI, I/O em disco, CRC32 e
cópia de chunks; a razão é o diferencial principal nesta tabela (dados
repetitivos favorecem LZAV/Lizard/LZ4). O HC do LZ4 não aumentou a razão
nesse dataset (os matches longos já são encontrados pelo fast); em dados com
colisões de hash o HC tende a melhorar.

### Validação e testes

- `tests/test_codecs_lz.py` (13ª suíte): **tudo certo** — registro IDs 3..10
  implementados; roundtrip e interoperabilidade nos dois sentidos com
  referências Python puras para LZ4 block/frame (xxhash32), Snappy
  raw/framing (CRC32C), LZF/LZFX, FastLZ níveis 1/2 (incluindo distância far
  em 19.580 B), LZJB e Lizard níveis 10/17/19; LZAV validado por
  roundtrip/limites/filtros (header vendorizado é a referência); filtros
  delta/bcj/shuffle em todos os 8 codecs; `max_out` menor e 8 truncamentos
  rejeitados; frames LZ4/Snappy nos dois sentidos (inclusive vazio/1 B),
  corrupção de content checksum LZ4 e CRC32C Snappy rejeitada; CLI `.gpurar`
  para os 8 codecs (níveis LZ4 9, FastLZ 2, Lizard 19), `--algoritmo` numérico,
  filtros via CLI, progresso em 3 chunks até 100%, `codec` payload/frame,
  leitura de frames gerados pela referência Python e erros esperados.
- Validação local adicional (fora da suíte Python pura): LZ4 e Snappy
  conferidos contra os pacotes `lz4` e `python-snappy`; LZF/LZFX contra
  `liblzf`; FastLZ níveis 1/2 contra FastLZ de referência; Lizard níveis
  10/17/19 contra `lizard_ref.dll` compilada do repositório oficial (nos dois
  sentidos: Lizard de referência lendo nossos blocos e vice-versa).
- **13 suítes Python verdes** (`test_roundtrip`, `test_arquivo`, `test_mtf_par`,
  `test_native`, `test_zip_deflate`, `test_cli`, `test_daemon`,
  `test_core_nativo`, `test_cuda_deflate`, `test_progresso_workers`,
  `test_fuzz_nativo`, `test_codecs`, `test_codecs_lz`); `cargo test --release`
  do desktop: 3 ok.
- **Fuzz/ASan**: `native/fuzz_target.cpp` ampliado para os 15 codecs
  implementados (Ondas 0+1) e para `codec_lz4_frame_dec`/`codec_snappy_frame_dec`;
  `tools/build_fuzz_asan.ps1` (MSVC `/fsanitize=address`) compilou e rodou seed
  42 com 400 iterações + sementes válidas/mutadas: `fuzz standalone ok`, sem
  erros.
- **Builds afetados**: `gpurar_core.dll` (362.496 B), `gpurar_cuda.dll`
  (1.496.064 B) e `gpurar-native.exe` (275.456 B) recompilados localmente;
  `ci.yml` e `cuda.yml` executam `test_codecs_lz.py`.
  `ci.yml` e `cuda.yml` executam `test_codecs_lz.py`.
- **Limitações assumidas na Onda 1**: a GPU em lote de LZ4/Snappy/LZF/LZFX
  está implementada (ver seção seguinte), mas ainda é mais lenta que o CPU
  nesta máquina; o stream GPU difere do CPU (não byte-idêntico) e usa
  matching max_len=258; Lizard níveis 20..29 (LIZv1) e 30..49 (Huffman) não
  incluídos; LZ4 legacy frame (obsoleto) não incluído; níveis disponíveis:
  LZ4 0..12, FastLZ 1..2, Lizard 10..19 (demais codecs só default); Python
  CLI/daemon/GUI ainda não expõem os codecs novos (Onda 5); release local
  `dist/release/v0.2.0/` não regenerada nesta onda.



### GPU em lote (LZ4/Snappy/LZF/LZFX) — implementação, otimização e medição (2026-12-21)

- **Arquitetura**: no build CUDA, `gpurar_compress_cpp`/`gpurar_decompress_cpp`
  desviam chunks dos IDs 3 (LZ4), 4 (Snappy), 5 (LZF) e 9 (LZFX) para funções
  de lote em `native/gpurar_cuda.cu`; em qualquer falha/limite/device ausente o
  loop CPU normal é usado. A **compressão** chama o pipeline LZ77 CUDA
  existente (`gpurar_lz77_greedy` de `lz77_native.cu`, por chunk: hash + radix
  sort CUB + seleção gulosa disjunta) e converte os matches em stream
  LZ4/Snappy/LZF válido no host (`codec_*_body_from_matches`, matching
  `min_len` 4/4/3, `max_len` 258/258/264, janela 65535/65535/8192, cadeia
  64/64/64); filtros delta/bcj/shuffle são aplicados/revertidos no core
  antes/depois. A **descompressão** é paralela por posição: `k_parse_lz_jobs`
  (1 thread/chunk gera tokens start/len/offset/literal), `k_fill_lz_parents`
  (1 thread/byte faz busca binária no token; literais preenchem `out_init`,
  matches apontam `parent[p] = p - offset`), pointer jumping `k_jump_lz` em
  O(log N) rodadas com parada adaptativa (flag quando todos os parents viram
  raiz) e `k_gather_lz` (`out[p] = init[root[p]]`). Lotes de até 64 chunks /
  16 MiB de saída. Registro: `gpu=1` nos IDs 3/4/5/9.
- **Otimizações aplicadas nesta rodada**:
  - compressão: buffers de matches reutilizados entre chunks (sem zerar
    ~12 MiB por chunk) → LZ4 GPU ~146→161 MiB/s (+10%);
  - descompressão: substituído o kernel de 1 thread/chunk com cópia serial
    (~72 MiB/s no LZ4) pelo parser de tokens + expansão paralela por pointer
    jumping + gather, com parada adaptativa de rodadas → LZ4 ~72→199 MiB/s
    (+2,8×), Snappy ~67→173, LZF/LZFX ~61→178 (+2,9×); também foi tentada uma
    variante de fill cooperativo por bloco com memória compartilhada, mas ela
    regrediu ~6% e foi descartada (mantido o fill por posição com busca
    binária em arrays de tokens em cache).
- **Benchmark in-process (API C, 4 MiB misto, chunk 1 MiB, mediana de 5,
  Ryzen 7 5700X + RTX 3060)**: exclui startup/I/O da CLI; a CLI completa
  (startup ~6 ms + disco + CRC) fica ~2× mais lenta que estes números de CPU.

| codec | motor | compressão (MiB/s) | descompressão (MiB/s) | saída (B) |
|---|---|---:|---:|---:|
| lz4 | CPU | 327,9 | 261,8 | 317.387 |
| lz4 | CUDA em lote | 160,5 | 198,9 | 362.476 |
| snappy | CPU | 380,9 | 256,2 | 483.440 |
| snappy | CUDA em lote | 156,6 | 172,5 | 527.294 |
| lzf | CPU | 265,1 | 262,0 | 354.469 |
| lzf | CUDA em lote | 145,1 | 177,5 | 354.466 |

  Com chunks de 64 KiB (64 chunks em 4 MiB), a descompressão CUDA fica em
  195,7–217,5 MiB/s (LZ4 195,7 / Snappy 211,8 / LZF 217,5) contra
  250,7–268,8 MiB/s do CPU (~1,2–1,35× mais lenta); a compressão CUDA cai para
  61,3–76,8 MiB/s (CPU 232,0–328,5) pelo custo de CUB/launches por chunk. O
  stream GPU de LZ4/Snappy fica ~10–14% maior que o CPU neste dataset por usar
  `max_len=258` (custo do `k_cands` cresce com `max_len × cadeia`); LZF/LZFX
  usam `max_len=264` e mantêm a razão. A compressão GPU ainda é dominada pelo
  radix sort CUB do `gpurar_lz77_greedy` (~12–15 ms dos ~25 ms em 4 MiB) e a
  descompressão GPU ficou a ~1,3–1,5× do CPU (a 1,2–1,35× com chunks de
  64 KiB).
- **Testes GPU** (seção condicional em `tests/test_codecs_lz.py`, executada
  localmente e no `cuda.yml` quando há device): para IDs 3/4/5/9, compressão
  direta pela `gpurar_cuda` com chunk 32 KiB, verificação dos chunks gerados
  pelas referências Python, `ultimo_motor()=="gpu"` em compressão e
  descompressão, roundtrip CUDA; CLI `--motor cuda` em lote nos dois sentidos
  (GPU→GPU), decodificação GPU de saída CPU (GPU→CPU) e decodificação CPU de
  saída GPU (CPU→GPU); filtro delta em lote; fallback CPU para codec sem GPU
  (lzav) com `--motor cuda`. Resultado local: todos OK.
- **Decisão/limitação**: o lote CUDA é funcional e real (matching e
  descompressão na GPU), mas ainda é mais lento que o CPU nesta máquina; por
  isso `--motor auto` mantém CPU para IDs 3/4/5/9 e apenas `--motor cuda`
  explícito usa a GPU (não há ganho de desempenho a anunciar ainda). O stream
  comprimido pela GPU é válido no formato, mas não é byte-idêntico ao CPU. O
  batch CUDA também não é usado pelo comando `codec`/frames (CPU).
- **Próximas otimizações possíveis**: matcher GPU próprio para LZ4/Snappy/LZF
  sem o radix sort CUB (ex.: tabela hash por tiles com atualização em duas
  fases) para atacar o custo dominante da compressão; fusão fill+jump e
  redução de cópias host/device (pinned memory / escrita direta nos buffers de
  saída) para a descompressão; testes de `max_len`/cadeia para melhor
  compromisso razão×tempo no stream GPU.



## Fase 6 - Onda 2 (codecs modernos/entropia + complemento: Zstd, LZFSE/LZVN, Density, LZHAM e Lizard 20..49)

Data: 2026-12-21. Escopo entregue (detalhes em `docs/codecs-livres.md` e
`docs/evolucao.md`): `native/gpurar_codecs_modern_impl.h` com **Zstd 17**
(v1.5.7 vendorizado em `native/third_party/zstd/`, frame RFC 8878, níveis
1..19, 0=3), **LZFSE 24** e **LZVN 25** (Apple, vendorizados em
`native/third_party/lzfse/`, EOS validado; wrapper próprio
`gpurar_lzvn_decode.c`), **Density 27** (0.14.2 vendorizado em
`native/third_party/density/`, níveis 1=Chameleon/2=Cheetah/3=Lion,
0=Cheetah), **LZHAM 26** (1.0.1 vendorizado em `native/third_party/lzham/`,
domínio público) e **Lizard 10** ampliado para níveis 10..49 (2.2.0
vendorizado em `native/third_party/lizard/`, BSD-2-Clause; níveis 20..49
LIZv1 20..29 / LIZv1+Huffman 30..49, níveis 10..19 próprios preservados).
Licenças preservadas em `THIRD_PARTY_NOTICES.md` (Zstd BSD-3-Clause +
`PATENTS`; LZFSE/LZVN, Density e Lizard BSD; LZHAM domínio público). Codecs
CPU-only nesta onda (`gpu=0`), mini-header de 16 B, filtros
delta/bcj/shuffle e API C existentes. LZHAM é compilado em modo ANSI
single-thread (`LZHAM_ANSI_CPLUSPLUS=1`; dois ajustes mínimos de
portabilidade documentados em `THIRD_PARTY_NOTICES.md`), níveis 1..5 =
FASTEST..UBER (0=3), dicionário fixo 2^20 (1 MiB) e `table_update_rate=0`;
o decoder valida `OUTPUT_UNBUFFERED|COMPUTE_ADLER32`, bytes consumidos e
adler32 (rejeita truncamentos e bytes extras). O wrapper Density valida o
header antes do vendor, reserva 4 KiB extras de saída (ASan encontrou
overflow de 4 B na cauda do decoder 0.14.2) e verifica o roundtrip na
compressão com fallback Lion→Cheetah→Chameleon (o Lion 0.14.2 não
reconstruía o próprio stream em certos blocos grandes/mistos).

### Benchmark (4 MiB misto, CLI `gpurar-native`, CPU, chunk 1 MiB, mediana de 7)

Dataset determinístico: 4 MiB = ~1,85 MiB de texto repetitivo + ~1,85 MiB de
bytes 0..255 repetidos + 300 KiB pseudoaleatórios (seed 20261221), recortado
em 4 MiB; cada execução inclui startup da CLI e escrita em disco; roundtrip
validado por SHA-256 (Ryzen 7 5700X). `nivel 0` usa o default do codec (Zstd
3, LZHAM 3, Density 2); Zstd 19 é o nível máximo; Density 3 é Lion (com
verificação de roundtrip incluída no tempo); LZHAM 1/3/5 = FASTEST/DEFAULT/
UBER; Lizard 17 é a implementação própria (Onda 1) e 20..49 são o vendor.

| codec | ID | nível | saída (B) | razão | compressão (MiB/s) | descompressão (MiB/s) |
|---|---:|---:|---:|---:|---:|---:|
| `zstd` | 17 | 1 | 308.780 | 13,58× | 202,7 | 173,1 |
| `zstd` | 17 | 3 | 308.838 | 13,58× | 191,5 | 173,6 |
| `zstd` | 17 | 19 | 308.758 | 13,58× | 68,7 | 175,0 |
| `lzfse` | 24 | 0 | 314.438 | 13,34× | 107,5 | 170,1 |
| `lzvn` | 25 | 0 | 340.226 | 12,33× | 102,4 | 173,1 |
| `density` | 27 | 1 (Chameleon) | 2.375.432 | 1,77× | 151,3 | 165,8 |
| `density` | 27 | 2 (Cheetah) | 613.396 | 6,84× | 162,5 | 160,8 |
| `density` | 27 | 3 (Lion) | 460.732 | 9,10× | 125,9 | 142,8 |
| `lzham` | 26 | 1 | 311.622 | 13,46× | 11,8 | 161,1 |
| `lzham` | 26 | 3 | 311.622 | 13,46× | 11,5 | 159,0 |
| `lzham` | 26 | 5 | 311.622 | 13,46× | 11,5 | 160,1 |
| `lizard` | 10 | 17 (próprio) | 314.663 | 13,33× | 186,1 | 154,6 |
| `lizard` | 10 | 20 (LIZv1) | 309.612 | 13,55× | 208,3 | 178,7 |
| `lizard` | 10 | 29 (LIZv1) | 309.610 | 13,55× | 82,1 | 179,9 |
| `lizard` | 10 | 30 (Huffman) | 310.167 | 13,52× | 209,6 | 177,4 |
| `lizard` | 10 | 35 (Huffman) | 309.608 | 13,55× | 130,1 | 178,9 |
| `lizard` | 10 | 49 (Huffman) | 309.860 | 13,54× | 85,2 | 179,7 |

Observações honestas: o throughput de parede inclui startup da CLI (~6 ms),
I/O em disco, CRC32 e cópia de chunks; por isso fica abaixo dos números
in-process da Onda 1. O Zstd nível 19 não melhorou a razão neste dataset
altamente repetitivo (mesmos ~308,8 KB), custando ~3× mais tempo de
compressão que o nível 3. LZFSE/LZVN ficam em ~102-108 MiB/s de compressão
(encode mais pesado da Apple) e ~170-173 MiB/s de descompressão. Density
Chameleon é fraco em dados repetitivos (1,77×), Cheetah equilibra
razão/tempo (6,84×) e Lion chega a 9,10× no total, mas o wrapper detectou
que o Lion do vendor 0.14.2 não reconstruía o próprio stream em um dos 4
chunks (mistura de padrão + aleatório) e caiu para Cheetah nesse chunk
(saída total 460.732 B = 3 chunks Lion + 1 Cheetah; a verificação de
roundtrip na compressão está incluída no tempo). O cabeçalho do corpo
registra o algoritmo efetivo; o mini-header mantém o nível solicitado.
LZHAM tem razão alta (13,46× no dataset misto) e descompressão rápida
(~159-161 MiB/s), mas a compressão é **lenta (~11,5-11,8 MiB/s)** porque o
build ANSI é single-thread e o algoritmo (LZ + range coder) é voltado a
offline; os níveis 1/3/5 empataram em razão/tempo neste dataset altamente
repetitivo. Lizard 20..49 (vendorizado) melhora a razão em relação ao nível
17 próprio (13,55× vs 13,33×) e mantém descompressão rápida (~177-180
MiB/s); nv20/nv30 são os mais rápidos (~208-210 MiB/s comp), enquanto
nv29/nv49 privilegiam razão (~82-85 MiB/s comp).

### Validação e testes

- `tests/test_codecs_modern.py` (14ª suíte): **tudo certo** - registro/API C
  (IDs 17/24/25/26/27 implementados com `gpu=0` e níveis 1..19/0/0/1..5/1..3;
  Lizard 10..49; demais pendentes), roundtrip e formato em vazio, 1 B, 8 B,
  repetitivo, texto, estruturado, aleatório e BCJ; mini-header; níveis Zstd
  0/1/3/19 e rejeição de 20/23; LZHAM 0/1/2/3/4/5 e rejeição de 6/99;
  Density 0/1/2/3, streams distintos e rejeição de 4/99; LZFSE/LZVN sem
  níveis; filtros delta/bcj/shuffle em todos; `max_out` menor e 9
  truncamentos por codec rejeitados; corrupções estruturais rejeitadas sem
  crash (header curto e algoritmo inválido do Density, LZFSE sem EOS, LZVN
  vazio, LZHAM truncado/byte extra, Lizard nível inválido, byte extra no
  Zstd); regressão do fallback Lion→Cheetah em bloco misto 1 MiB (corpo
  alg=2, mini-header nível 3, roundtrip ok); seção Lizard 20..49 (níveis
  20/25/29/30/35/49 em todas as amostras, truncamentos, `max_out`, filtros e
  rejeição de níveis 9/50/99); Zstd nos dois sentidos contra o pacote Python
  `zstandard` (localmente instalado; se ausente, o cross-check opcional é
  pulado e resta a validação estrutural); CLI `.gpurar` para os 6 codecs
  (nível 19/0/0/3/3/35), `codec` payload com filtro por codec, JSON,
  progresso com chunk 0.02 MiB e erros esperados. LZFSE/LZVN/Density/LZHAM/
  Lizard 20..49 usam os próprios fontes vendorizados integrados ao core como
  referência de formato; localmente, uma DLL de referência completa do
  Lizard 2.2.0 (com `entropy/`) validou os níveis 10..49 nos dois sentidos
  (inclusive byte-idênticos em 20..49).
- **14 suítes Python verdes** (`test_roundtrip`, `test_arquivo`,
  `test_mtf_par`, `test_native`, `test_zip_deflate`, `test_cli`,
  `test_daemon`, `test_core_nativo`, `test_cuda_deflate`,
  `test_progresso_workers`, `test_fuzz_nativo`, `test_codecs`,
  `test_codecs_lz`, `test_codecs_modern`); `cargo test --release` do
  desktop: 3 ok.
- **Fuzz/ASan**: `native/fuzz_target.cpp` agora exercita 20 codecs (Ondas
  0+1+2: inclui 17, 24, 25, 26, 27 e seeds Lizard nível 35/LZHAM nível 5)
  e frames LZ4/Snappy; `tools/build_fuzz_asan.ps1` compilou os fontes
  vendorizados C/C++ (incluindo Lizard/LZHAM) com MSVC `/fsanitize=address`
  e rodou seed 42 com 400 iterações + sementes válidas/mutadas/truncadas:
  `fuzz standalone ok`. O ASan encontrou e cobrimos um overflow de 4 B na
  cauda do decoder Density 0.14.2 (slack de 4 KiB no buffer de saída); a
  suíte e o fuzz passam sem erros.
- **Builds afetados**: `gpurar_core.dll` (1.095.680 B), `gpurar_cuda.dll`
  (2.447.360 B; compila também os fontes C/C++ vendorizados via nvcc) e
  `gpurar-native.exe` (275.456 B; CLI Rust não mudou, foi revalidada);
  scripts de build Windows (core/CUDA/fuzz ASan) e Unix
  (`build_native_unix.sh`, C com `$CC`, LZHAM C++ com `$CXX` e objetos
  vendorizados ligados no core/CUDA) atualizados; `ci.yml` e `cuda.yml`
  executam `test_codecs_modern.py`. actionlint/PyYAML revalidados.
- **Limitações assumidas na Onda 2**: codecs modernos CPU-only (sem kernels
  CUDA novos); LZHAM compilado em ANSI single-thread
  (`LZHAM_ANSI_CPLUSPLUS=1`) com compressão lenta (~11-12 MiB/s na tabela) e
  descompressão rápida (~159-161 MiB/s), dicionário 1 MiB/table rate fixos;
  Lizard 20..49 usa o vendor (10..19 mantém implementação própria); a
  verificação de roundtrip do Density adiciona custo à compressão (~20-40%,
  incluído na tabela) em troca de garantir que nenhum chunk inválido seja
  gravado; o fallback Lion→Cheetah pode fazer o nível 3 usar Cheetah em dados
  patológicos (registrado no corpo); Python CLI/daemon/GUI ainda não expõem
  os codecs novos (Onda 5); release local `dist/release/v0.2.0/` não
  regenerada nesta onda.



## Fase 6 - Onda 3 (codecs de alto razao: Brotli, LZMA, LZMA2/xz, bzip2, PPMd e ZPAQ)

Data: 2026-12-21. Escopo entregue (detalhes em `docs/codecs-livres.md` e
`docs/evolucao.md`): `native/gpurar_codecs_alto_impl.h` e fontes vendorizados
em `native/third_party/` (licenças em `THIRD_PARTY_NOTICES.md`).

- **Brotli 18** — Brotli 1.1.0 vendorizado (`brotli/`, MIT), RFC 7932, janela
  lgwin=22, modo genérico, níveis 1..11 (0=6); encoder `BrotliEncoderCompress`
  e decoder streaming com validação de consumo/tamanho (rejeita truncado e
  bytes extras).
- **LZMA 19** — LZMA SDK/7-Zip 24.09 (domínio público, `lzma/`), formato
  **LZMA-alone** padrão (`.lzma`: header de 13 B com 5 B de propriedades + 8 B
  de tamanho original), níveis 1..9 (0=6), dicionário limitado pelo tamanho da
  entrada/64 MiB, stream sem end-mark (decoder valida props, dicionário,
  tamanho e consumo total; também lê LZMA-alone de referência com tamanho
  desconhecido + end-mark).
- **LZMA2 20** — LZMA2 do mesmo SDK em **container `.xz` próprio**: 1 bloco
  LZMA2 por chunk, CRC64 na codificação, índice/footer validados; o decoder
  aceita checks None/CRC32/CRC64/SHA256, blocos com pack/unpack size opcionais,
  múltiplos blocos, valida CRCs de header/bloco/index/footer, padding, props
  e dicionário LZMA2 (<=64 MiB) e cadeias de até 4 filtros: Delta (ID 3) e BCJ
  x86 (ID 4, com start offset de 4 B opcional) antes do LZMA2, aplicados em
  ordem reversa no decode (`Bra.c`/`Bra86.c`/`Delta.c` do SDK); filtros
  internos não suportados (ex.: ARM) são rejeitados com erro claro. Níveis
  1..9 (0=6).
- **bzip2 21** — bzip2 1.0.8 vendorizado (`bzip2/`, BSD-like; `huffman.c`
  renomeado `bz_huffman.c` para evitar colisão de `.obj` com Brotli), stream
  `BZh` padrão, níveis 1..9 (0=9); decode via API streaming valida
  `BZ_STREAM_END`, `avail_in==0` e sentinela de 1 B (rejeita truncado/extra).
- **PPMd 22** — PPMd var.I/Ppmd8 do 7-Zip SDK (domínio público), método
  RESTORE_METHOD_RESTART, níveis 1..5 mapeando ordem 4/6/8/12/16 e memória
  4/8/16/32/64 MiB (0=3); corpo começa por header interno próprio de 3 B
  (versão/ordem/memória); decoder valida header, marcador de fim, consumo e
  limite de memória (64 MiB).
- **ZPAQ 23** — libzpaq 7.15 (`zpaq/`, Unlicense/domínio público + divsufsort
  MIT), bloco ZPAQ nível 2 (`compressBlock`/`Decompresser`), níveis 1..5 (0=3),
  compilado com `NOJIT` (interpretador portável sem memória executável);
  `libzpaq::error` é fornecido pelo core como exceção (não encerra o
  processo); decoder limita memória declarada a 512 MiB, valida tamanho e
  SHA1 do segmento, usa `Reader` próprio e valida a assinatura de 13 B de cada
  bloco no início e entre blocos (posição lógica = bytes lidos menos o buffer
  do decoder): rejeita lixo/bytes extras antes/depois e aceita blocos ZPAQ
  válidos concatenados.

### Benchmark (mesmo dataset 4 MiB misto, CLI `gpurar-native`, CPU, chunk 1 MiB, mediana de 7)

Dataset determinístico: 4 MiB = ~1,85 MiB de texto repetitivo + ~1,85 MiB de
bytes 0..255 repetidos + 300 KiB pseudoaleatórios (seed 20261221), recortado
em 4 MiB; `nivel 0` usa o default do codec (Brotli 6, LZMA 6, LZMA2 6,
bzip2 9, PPMd 3, ZPAQ 3). Cada execução inclui startup da CLI e escrita em
disco; roundtrip validado por SHA-256 (Ryzen 7 5700X).

| codec | ID | nível | saída (B) | razão | compressão (MiB/s) | descompressão (MiB/s) |
|---|---:|---:|---:|---:|---:|---:|
| `brotli` | 18 | 1 | 309.797 | 13,54× | 205,7 | 156,9 |
| `brotli` | 18 | 6 | 308.466 | 13,60× | 140,5 | 144,4 |
| `brotli` | 18 | 11 | 308.322 | 13,60× | 6,5 | 145,3 |
| `lzma` | 19 | 1 | 313.640 | 13,37× | 76,6 | 117,5 |
| `lzma` | 19 | 6 | 313.422 | 13,38× | 38,0 | 115,5 |
| `lzma` | 19 | 9 | 313.422 | 13,38× | 30,1 | 114,4 |
| `lzma2` | 20 | 1 | 310.100 | 13,53× | 74,2 | 147,4 |
| `lzma2` | 20 | 6 | 310.060 | 13,53× | 38,1 | 147,8 |
| `lzma2` | 20 | 9 | 310.060 | 13,53× | 29,8 | 148,4 |
| `bzip2` | 21 | 1 | 337.657 | 12,42× | 8,8 | 90,2 |
| `bzip2` | 21 | 9 | 316.561 | 13,25× | 6,7 | 79,3 |
| `ppmd` | 22 | 1 | 327.437 | 12,81× | 38,2 | 34,1 |
| `ppmd` | 22 | 3 | 319.965 | 13,11× | 37,7 | 34,0 |
| `ppmd` | 22 | 5 | 319.967 | 13,11× | 37,8 | 33,5 |
| `zpaq` | 23 | 1 | 310.658 | 13,50× | 72,7 | 18,4 |
| `zpaq` | 23 | 3 | 310.716 | 13,50× | 17,0 | 13,9 |
| `zpaq` | 23 | 5 | 310.100 | 13,53× | 0,3 | 0,3 |

Observações honestas: Brotli nível 6 equilibra razão/tempo
(140,5/144,4 MiB/s, razão 13,60×);
o nível 11 fica em 6,5/145,3 MiB/s
(compressão bem mais lenta, ganho pequeno neste dataset repetitivo). LZMA e
LZMA2 tiveram razão/tempo próximos (38,0/115,5
e 38,1/147,8 MiB/s no nível 6); o
dicionário é reduzido ao tamanho do chunk (até 64 MiB), então níveis altos
não gastam memória excessiva em chunks pequenos. bzip2 nível 9 ficou em
6,7/79,3 MiB/s (razão 13,25×);
PPMd nível 3 em 37,7/34,0 MiB/s
(razão 13,11×); ZPAQ nível 3 em
17,0/13,9 MiB/s
(razão 13,50×; nível 5 em 0,3/0,3 MiB/s).
Os números incluem startup da CLI (~6 ms), I/O e CRC32; os codecs de
modelagem/context mixing (PPMd/ZPAQ) são naturalmente mais lentos para
comprimir e descomprimir, enquanto a descompressão de Brotli/LZMA/LZMA2 fica
em ~115-148 MiB/s e a de bzip2 em ~79-90 MiB/s.

### Validação e testes

- `tests/test_codecs_alto.py` (15ª suíte): **tudo certo** - registro/API C
  (IDs 18..23 implementados, faixa A, `gpu=0`, níveis 1..11/1..9/1..9/1..9/
  1..5/1..5; `lzh` 28 pendente), roundtrip/formato em vazio, 1 B, 8 B,
  repetitivo, texto, estruturado, aleatório e BCJ; níveis e rejeição de
  níveis inválidos; filtros delta/bcj/shuffle; `max_out` menor; 11
  truncamentos por codec; corrupções estruturais (LZMA props/tamanho,
  Brotli/bzip2 vazios, PPMd versão/ordem, ZPAQ lixo/prefixo lixo, 11
  corrupções de bytes no xz) e byte extra rejeitado nos 6 codecs (inclusive
  ZPAQ e streams gerados pelas referências Python); xz multi-bloco (3 blocos,
  checks None/CRC32/CRC64) e filtros internos Delta4, BCJ x86, BCJ x86 com
  start offset 16, Delta2+BCJ x86 e rejeição de filtro ARM; ZPAQ multi-bloco
  (2 blocos válidos concatenados, inclusive corpo > 64 KiB); interop nos dois sentidos em todas as
  amostras com `lzma` (LZMA-alone e xz) e `bz2` da stdlib e, quando instalado,
  com o pacote `brotli`; xz com checksums None/CRC32/CRC64/SHA256 lidos do
  Python; PPMd/ZPAQ validados por roundtrip/limites/fuzz; CLI Rust `.gpurar`
  para os 6 codecs (nível 11/9/9/9/5/3), `codec` payload com filtro, JSON,
  progresso/chunk 0.02 e erros esperados.
- **15 suítes Python verdes** (`test_roundtrip`, `test_arquivo`,
  `test_mtf_par`, `test_native`, `test_zip_deflate`, `test_cli`,
  `test_daemon`, `test_core_nativo`, `test_cuda_deflate`,
  `test_progresso_workers`, `test_fuzz_nativo`, `test_codecs`,
  `test_codecs_lz`, `test_codecs_modern`, `test_codecs_alto`); `cargo test
  --release` do desktop: 3 ok.
- **Fuzz/ASan**: `native/fuzz_target.cpp` agora exercita 26 codecs (Ondas
  0+1+2+3, incluindo 18..23, Lizard nível 35 e LZHAM nível 5) e frames
  LZ4/Snappy; `tools/build_fuzz_asan.ps1` compila os fontes C/C++
  vendorizados (incluindo Brotli, bzip2, LZMA SDK/Ppmd8, libzpaq, Lizard e
  LZHAM) com MSVC `/fsanitize=address`; seed 42 com 400 iterações + sementes
  válidas/mutadas/truncadas: `fuzz standalone ok`.
- **Builds afetados**: `gpurar_core.dll` (2.187.776 B), `gpurar_cuda.dll`
  (3.534.848 B; compila também os fontes C/C++ vendorizados via nvcc) e
  `gpurar-native.exe` (275.456 B; CLI Rust não mudou, foi revalidada);
  scripts de build Windows (core/CUDA/fuzz ASan) e Unix
  (`build_native_unix.sh`, C com `$CC`, LZHAM/ZPAQ C++ com `$CXX`, flags
  `Z7_ST`/`NOJIT`/`-Dunix`) atualizados; `ci.yml` e `cuda.yml` executam
  `test_codecs_alto.py`; `fuzz.yml` foi corrigido para compilar todos os
  fontes vendorizados via novo `tools/build_fuzz_asan.sh` (clang ASan +
  libFuzzer no Linux) em vez de apenas `fuzz_target.cpp`/`lz77_cpu.cpp`.
  actionlint/PyYAML revalidados.
- **Rodada de revisão/hardening (2026-12-21)**: além dos testes originais,
  ZPAQ passou a rejeitar lixo antes/depois e bytes extras (validação da
  assinatura de 13 B por bloco via Reader próprio/posição lógica, aceitando
  blocos concatenados), o decoder xz ganhou suporte a cadeias Delta/BCJ x86
  antes do LZMA2 (com start offset opcional) e multi-bloco, e a suíte ganhou
  interop reverso em todas as amostras, byte extra em streams de referência e
  testes de filtros internos/multi-bloco. `tools/build_fuzz_asan.sh` foi
  regenerado com os fontes `Bra.c`/`Bra86.c`/`Delta.c`.
- **Limitações assumidas na Onda 3**: codecs CPU-only (sem kernels CUDA
  novos); xz no encode emite 1 bloco LZMA2 puro por chunk com CRC64 (o
  decoder lê Delta/BCJ x86 + LZMA2, mas o encoder não emite filtros internos
  do xz; os filtros do projeto são aplicados pelo core); filtros xz além de
  Delta/BCJ x86 (ex.: ARM/IA64/SPARC) são rejeitados; LZMA é LZMA-alone com
  header de 13 B; PPMd é var.I/Ppmd8 com header interno de 3 B; ZPAQ é bloco
  nível 2 em interpretador `NOJIT`; Brotli default é nível 6; Python
  CLI/daemon/GUI ainda não expõem os codecs novos (Onda 5); release local
  `dist/release/v0.2.0/` não regenerada nesta onda.

## Fase 6 - Onda 4 (formatos legados e contêineres: LZH/LHA, .Z, gzip, standalone, tar/untar e ZIP extras)

Data: **2026-12-21**. Escopo entregue (sem novos kernels CUDA; CPU-only como as
Ondas 2 e 3):

- **LZH/LHA (codec 28)** em `native/gpurar_codecs_onda4_impl.h`: decoder
  vendorizado **lhasa 0.4.0** (`native/third_party/lhasa/`, ISC) para
  `-lh0-..-lh7-`, `-lhx-`, `-lk7-`, `-lz4-`, `-lz5-`, `-lzs-` e
  `-pm0-..-pm2-`; encoder próprio `-lh5-` (LZ77 janela 16 KiB + Huffman por
  bloco) com fallback `-lh0-`, arquivo LHA level 0 de um único arquivo
  (`dados`, CRC16, terminador NUL). O decoder valida cabeçalho/CRC16/tamanho,
  exige arquivo regular único e rejeita múltiplos arquivos ou bytes extras
  não-padding (aceita terminador NUL e padding 0x1A do PMarc). Sem níveis;
  filtros delta/bcj/shuffle do mini-header preservados.
- **Contêineres standalone** (`native/gpurar_container_api.h` + implementação em
  `native/gpurar_codecs_onda4_impl.h`), exportados no core e no CUDA com
  prefixos `gpurar_core_`/`gpurar_cuda_`: IDs 1 gzip, 2 bzip2, 3 xz, 4 lzma,
  5 zstd, 6 brotli, 7 lz4 frame, 8 lzfse, 9 z (`.Z`), 10 zpaq e 11 lzh;
  `container_total`, `container_nome`, `container_id_por_nome`,
  `container_detectar` (magic), `container_comprimir` e
  `container_descomprimir` com `max_out`, callbacks e erros textuais.
- **`.Z` (Unix compress/LZW)**: encoder/decoder próprios (9..16 bits, block
  mode; decoder também aceita non-block); sem checksum nativo; validado por
  encoder Python de referência (9/12/16 bits block/non-block) e pelo
  `gzip -dc` no encoder. **gzip (RFC 1952)**: wrapper próprio sobre o Deflate
  do core (header 10 B sem FNAME, CRC32+ISIZE; decoder aceita FEXTRA/FNAME/
  FCOMMENT/FHCRC e membros concatenados). bzip2 e Zstd aceitam membros/frames
  concatenados; xz aceita multi-bloco no stream (um stream por arquivo);
  LZMA-alone com tamanho desconhecido decodifica em streaming pelo marcador
  de fim; Brotli não tem magic (auto pela extensão `.br`).
- **ZIP leitura extra**: `gpurar/zipmod.py` (`ler_zip`/`ler_zip_gpu`) e a CLI
  Rust `unzip` leem métodos 12 (bzip2), 14 (LZMA) e 93 (Zstandard, com
  fallback ctypes do codec nativo 17 em Python sem `compression.zstd`), além
  de 0/8; validam CRC32/tamanho e rejeitam criptografia, método desconhecido e
  caminho inseguro. Escrita ZIP continua stored/Deflate.
- **CLI Rust**: `container <compress|decompress> ... --formato auto|nome`
  (extensão na compressão, magic/extensão na descompressão), níveis e JSON;
  `tar`/`untar` ustar (criação de arquivos regulares, nomes <=100 B, com
  gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse por extensão `.tar.*` ou
  `--formato`; extração segura contra `..`/absolutos/backslash/symlink/
  hardlink/dispositivo/PAX/GNU longname, valida checksum, exige blocos finais
  zero e aplica `--limite-mib`).

### Benchmark (mesmo dataset 4 MiB misto das Ondas 2/3, CLI `gpurar-native`, CPU, mediana de 7)

`container` sem chunk (arquivo único; `gzip`/`bzip2`/`xz`/`lzma`/`zstd`/
`brotli`/`lz4`/`lzfse`/`zpaq`/`lzh` níveis default) e `lzh-codec` via
`.gpurar --algoritmo lzh` (chunk 1 MiB). Os tempos incluem startup da CLI
(~6 ms), I/O e CRC32; dados do JSON bruto em `bench_onda4.py` (temporário):

| formato | bytes | razão | compressão MiB/s | descompressão MiB/s |
|---|---:|---:|---:|---:|
| gzip (Deflate do core) | 325620 | 12,88× | 87,8 | 131,7 |
| bzip2 (nv default 9) | 314279 | 13,35× | 6,5 | 94,4 |
| xz (nv default 6) | 308932 | 13,58× | 33,4 | 229,7 |
| lzma (nv default 6) | 312426 | 13,42× | 31,9 | 158,8 |
| zstd (nv default 3) | 308004 | 13,62× | 316,6 | 243,5 |
| brotli (nv default 6) | 310450 | 13,51× | 160,2 | 195,4 |
| lz4 frame (nv default 0) | 335033 | 12,52× | 211,8 | 183,3 |
| lzfse | 313130 | 13,39× | 129,4 | 230,7 |
| .Z (maxbits 16, block) | 529433 | 7,92× | 86,2 | 133,7 |
| zpaq (nv default 3) | 309170 | 13,57× | 15,0 | 11,8 |
| lzh container (lh5) | 327628 | 12,80× | 96,9 | 121,2 |
| lzh via `.gpurar` (chunk 1 MiB) | 327421 | 12,81× | 80,4 | 93,1 |

O `.Z` fica atrás por ser LZW clássico (sem janela de 16 KiB/32 KiB com
matches longos), enquanto os formatos modernos reutilizam os codecs das Ondas
2/3 e mantêm throughput de descompressão alto (xz/LZMA2 229,7 MiB/s; Zstd
243,5; Brotli 195,4; LZFSE 230,7). ZPAQ continua lento por modelagem/context
mixing (`NOJIT`); LZH/LHA equilibra razão (~12,8×) e velocidade (97/121 MiB/s).

### Validação e testes

- `tests/test_formatos.py` (16ª suíte): **tudo certo** — registro/API C
  (LZH 28 implementado, faixa A, gpu=0, sem níveis, filtros 0xF; 11 contêineres
  e aliases), LZH roundtrip/formato/níveis(0)/filtros/`max_out`/12 truncamentos/
  corrupções/byte extra não-zero rejeitado + 8 fixtures históricas do lhasa
  (`lh0`, `lh1`, `lh5`, `lh6`, `lh7`, `lz5`, `pm2`, `lfn`, com CRC32/tamanho),
  `.Z` contra encoder Python (9/12/16 bits, block/non-block) e `gzip -dc`,
  contêineres roundtrip/detecção por magic/`max_out`/níveis inválidos/byte
  extra rejeitado (exceto `.Z`, sem checksum/framing) e referências Python
  `gzip`/`bz2`/`lzma`/xz (checks None/CRC32/CRC64/SHA256)/`zstandard`/
  `brotli`/`lz4.frame` (opcionais), gzip com FEXTRA+FNAME+FCOMMENT+FHCRC e
  membros concatenados, ZIP stored/deflate/bzip2/LZMA/Zstd no `zipmod` (Python
  3.14 com `compression.zstd` e fallback `_zstd_nativo`) e `zipmod` rejeitando
  CRC/criptografia/método desconhecido, CLI `container` (auto compress/
  decompress, JSON, nível, erros), CLI `unzip` (métodos 12/14/93, criptografia,
  `../`), CLI `tar`/`untar` (tar/bzip2/xz/lzma/zstd/brotli/lz4/lzfse +
  tarfile Python + diretório/arquivo vazio + casos maliciosos traversal/
  symlink + checksum/truncado/lixo pós-bloco + `--limite-mib 1` + erros) e
  `.gpurar`/`codec` com `--algoritmo lzh` (filtros delta/shuffle).
- **16 suítes Python verdes** (`test_roundtrip`, `test_arquivo`,
  `test_mtf_par`, `test_native`, `test_zip_deflate`, `test_cli`, `test_daemon`,
  `test_core_nativo`, `test_cuda_deflate`, `test_progresso_workers`,
  `test_fuzz_nativo`, `test_codecs`, `test_codecs_lz`, `test_codecs_modern`,
  `test_codecs_alto`, `test_formatos`); `cargo test --release` do desktop:
  3 ok; `actionlint` e PyYAML ok nos 4 workflows + `.github/actionlint.yaml`.
- **Fuzz/ASan**: `native/fuzz_target.cpp` agora exercita 27 codecs (Ondas
  0+1+2+3+4, incluindo 28 LZH) e os 11 decoders de contêiner (`container_
  detectar`/`container_decompress_interno` com teto 4096); fontes lhasa
  adicionados a `tools/build_fuzz_asan.ps1`/`.sh` (C/C++ vendorizados e
  `lha_arch_win32/unix`). `tools/build_fuzz_asan.ps1` compilou os fontes
  vendorizados (incluindo lhasa) com MSVC `/fsanitize=address`; seed 42 com
  400 iterações + sementes válidas/mutadas/truncadas: `fuzz standalone ok`
  (`fuzz ASan ok`).
- **Builds afetados**: `gpurar_core.dll` (2.283.008 B), `gpurar_cuda.dll`
  (3.609.088 B; compila também lhasa/contêineres vendorizados via nvcc) e
  `gpurar-native.exe` (310.784 B; novos comandos container/tar/untar e unzip
  extras); scripts Windows/Unix (`build_gpurar_core.ps1`,
  `build_gpurar_cuda.ps1`, `build_fuzz_asan.ps1`, `build_native_unix.sh`,
  `build_fuzz_asan.sh` via gerador) atualizados com fontes/include paths do
  lhasa; `ci.yml` e `cuda.yml` executam `tests/test_formatos.py`;
  `fuzz.yml` regenerado com o build ASan/libFuzzer incluindo lhasa.
- **Limitações assumidas na Onda 4**: CPU-only; `.Z` sem checksum (truncamento
  pode gerar prefixo válido; `max_out` limita); gzip aceita nível 0..9 mas o
  Deflate do core é guloso (nível não altera o parser); encoder LZH só
  LH5/LH0 de arquivo único (`dados`), decoder não aceita múltiplos arquivos/
  diretórios; xz standalone lê multi-bloco de um stream (sem streams
  concatenados) e codifica 1 bloco LZMA2 puro/chunk com CRC64; LZFSE sem
  checksum (valida magic/EOS/limites) e Zstd sem checksum externo podem não
  detectar corrupções que ainda formem stream válido; `tar` não preserva
  uid/gid/permissões/mtime na extração nem lê PAX/GNU longname/links; CAB e
  7z não entregues (LZX/MS-XCA são Faixa B fora do escopo atual; 7z adiado);
  Python CLI/daemon/GUI ainda não expõem os codecs/contêineres novos (Onda 5);
  release local `dist/release/v0.2.0/` não regenerada nesta onda.

## Fase 6 - Onda 5 (produto e hardening: Python/daemon/GUI, perfis, progresso/cancelamento/limites, packaging)

Data: **2026-12-21**.

### O que foi entregue

- `gpurar/codecs.py`: wrapper ctypes do catálogo/API C (codecs embutidos,
  frames LZ4/Snappy, contêineres standalone, `.gpurar` nativo, `info_gpurar`,
  validação de nível/filtro, perfis fixos `rapido`=LZ4 nv0, `equilibrado`=Zstd
  nv3 e `maximo`=LZMA2 nv9, progresso cooperativo e cancelamento).
- Núcleo: `gpurar_core_cancelar`/`gpurar_cuda_cancelar` + flag atômica
  verificada entre chunks em `gpurar_compress_cpp`/`gpurar_decompress_cpp`;
  exceções em callbacks Python propagam após pedir cancelamento à flag C.
- CLI Python: `codecs [--json]`, `codec <compress|decompress>` (payload/frame),
  `container <compress|decompress>` (auto por extensão/magic, 11 formatos),
  `compress` com `--algoritmo/--nivel/--filtro/--perfil/--motor` e
  `decompress --limite-mib`; `inflate --limite-mib`; `zip/unzip --progresso`;
  `unzip --limite-mib`; JSON com `codec/algoritmo/nivel/filtro/perfil`.
- Daemon JSON-RPC: comandos `codecs`, `codec`, `container`, propagação de
  progresso/cancelamento (inclusive compressão nativa) e limites.
- GUI Python (Tk): seletores de perfil/algoritmo/nível/filtro/limite e log com
  codec; GUI Tauri: perfis LZ4/Zstd/LZMA2, seletor ampliado de algoritmos
  (1..30), campos nível/filtro e validação correspondente em `jobs.rs`.
- CLI Rust: `compress --perfil rapido|equilibrado|maximo` com overrides
  explícitos e JSON com `nivel/filtro/perfil`.
- Packaging: `MANIFEST.in` ampliado (headers/C/avisos vendorizados); wheel
  `gpu_rar-0.2.0-py3-none-win_amd64.whl` (3.128.673 B) e sdist
  `gpu_rar-0.2.0.tar.gz` (5.102.576 B) validados; release local regenerada em
  `dist/release/v0.2.0/` com wheel, `gpurar-native-0.2.0-win-x64.zip`,
  `gpurar-desktop-0.2.0-win-x64.zip`, CHANGELOG e SHA256SUMS (bundles NSIS/MSI/
  Inno e Authenticode não gerados nesta execução).

### Benchmark comparativo com referências Python (4 MiB misto, in-process, mediana de 7)

Mesmo dataset das Ondas 2/3/4; medição in-process (sem startup da CLI) do nosso
`gpurar.codecs.container_*` contra as bibliotecas Python (`zlib`/`gzip`,
`bz2`, `lzma`, `zstandard`, `brotli`, `lz4.frame`). Valores em MiB/s (nosso
compressão/descompressão vs referência compressão/descompressão) e bytes
gerados:

| formato | nosso comp | nosso dec | ref comp | ref dec | bytes nosso | bytes ref |
|---|---:|---:|---:|---:|---:|---:|
| gzip (zlib 9) | 103,7 | 188,1 | 284,6 | 1706,9 | 325620 | 322989 |
| bzip2 (9) | 6,4 | 122,4 | 6,2 | 137,0 | 314279 | 314279 |
| xz (preset 6) | 37,7 | 565,2 | 40,2 | 402,0 | 308932 | 309104 |
| lzma-alone (preset 6) | 39,8 | 272,9 | 42,5 | 231,8 | 312426 | 312434 |
| zstd (nv 3) | 1867,8 | 744,9 | 2862,3 | 2869,6 | 308004 | 308004 |
| brotli (q 6) | 219,3 | 274,3 | 180,1 | 384,0 | 310450 | 310450 |
| lz4 frame (nv 0) | 323,5 | 377,4 | 7207,2 | 2166,0 | 335033 | 325277 |

Leitura: bzip2 fica praticamente empatado com a referência (nosso decoder
~11% atrás, compressão ~3% à frente); xz/LZMA têm descompressão ~41%/18% mais
rápida que o `lzma` Python (e compressão ~6% atrás); Brotli comprime ~22% mais
rápido com decoder ~29% mais lento; Zstd referencia é ~1,5x/3,8x mais rápido
(nosso wrapper usa o mesmo `zstd.c` vendorizado, sem otimizações de build);
gzip e sobretudo LZ4 referência são bem mais rápidos (zlib/liblz4 otimizados);
os tamanhos de saída dos formatos padronizados são iguais ou muito próximos
(Zstd bytes idênticos; bzip2 idêntico). Os números de CLI com startup/I/O da
Onda 4 estão na seção anterior.

### Validação e testes

- `tests/test_produto.py` (17ª suíte): **tudo certo** — `gpurar.codecs`
  (catálogo 31 codecs/11 contêineres/3 perfis, resolução/filtros/validações),
  payload roundtrip em todos os codecs implementados ID>=3, frames LZ4/Snappy,
  11 contêineres, progresso cooperativo + cancelamento nativo (flag limpa),
  CLI Python (`codecs --json/texto`, perfis rapido/equilibrado/maximo com
  verificação do header/algoritmo, overrides algoritmo/nível/filtro, erros,
  progresso nativo, `--limite-mib` em `.gpurar`/inflate/ZIP, `codec`
  payload/filtros/frames, `container` nos 11 formatos + auto, `zip/unzip`
  progresso/limite e métodos 12/14/93), GUI Python (`_params_job` e
  `_linha_log` com codec/nível/filtro) e daemon (`codecs`/`codec`/`container`/
  perfil e cancelamento nativo em andamento).
- **17 suítes Python verdes**: `test_roundtrip`, `test_arquivo`,
  `test_mtf_par`, `test_native`, `test_zip_deflate`, `test_cli`, `test_daemon`,
  `test_core_nativo`, `test_cuda_deflate`, `test_progresso_workers`,
  `test_fuzz_nativo`, `test_codecs`, `test_codecs_lz`, `test_codecs_modern`,
  `test_codecs_alto`, `test_formatos`, `test_produto`; `cargo test --release`
  do desktop (jobs.rs com perfil/nível/filtro): 3 ok; `node --check` no
  `app.js`, `actionlint` e PyYAML ok.
- **Fuzz/ASan**: `native/fuzz_target.cpp` mantém 27 codecs + 11 contêineres;
  `tools/build_fuzz_asan.ps1 -Seed 42 -Iteracoes 400` recompilou com a flag de
  cancelamento: `fuzz standalone ok` / `fuzz ASan ok` (seed 42, 400 iterações + sementes válidas/mutadas/truncadas).
- **Builds afetados**: `gpurar_core.dll` (2.283.008 B; nova exportação
  `gpurar_core_cancelar`), `gpurar_cuda.dll` (3.609.600 B) e
  `gpurar-native.exe` (311.296 B; `--perfil` + JSON). Wheel 3.128.673 B e
  sdist 5.102.576 B validados (extração do wheel e execução de `codecs` com
  DLLs incluídas; sdist contém `gpurar/codecs.py`, headers da Onda 4/5 e
  fontes lhasa).
- **Limitações assumidas da Onda 5**: codecs modernos/contêineres CPU-only no
  wrapper Python (`container` sempre core CPU; `--motor cuda` vale para
  `.gpurar`/alg1-2 e codecs LZ suportados pelo CUDA); perfis fixos; wrapper
  Python não expõe `tar/untar` (usar CLI Rust); GUI Tauri depende da CLI nativa
  e rejeita IDs fora de 1..30; CAB/7z adiados; kernels CUDA para codecs
  modernos e assinatura Authenticode da release local ficam para decisão/
  infraestrutura futura.

## Fase 6 - Backlog de hardening (pós-Onda 5)

Data: **2026-12-21**.

### O que foi entregue

- **Paridade Python do TAR ustar** (`gpurar/tarmod.py`): `escrever_tar`
  (arquivos regulares, cabeçalho ustar com checksum e dois blocos finais),
  `extrair_tar_seguro` (valida checksum/tamanho/blocos finais e extrai apenas
  arquivos regulares e diretórios) e `pasta_untar_padrao`. Rejeita travessia
  (`..`), caminhos absolutos, backslash/drive, symlink/hardlink/dispositivo,
  PAX/GNU longname, checksum inválido, truncamento e lixo não-zero após o
  trailer; aplica limite total de expansão.
- **CLI Python, daemon e GUI Tk** ganharam `tar`/`untar` (wrapper em
  `gpurar/ops.py`): `tar` aceita um ou mais arquivos regulares, `--formato`
  `auto|tar|gzip|bzip2|xz|lzma|zstd|brotli|lz4|lzfse`, `--nivel`, `-o` e
  `--progresso`; `untar` detecta formato por magic/extensão, aceita
  `--formato`, `--limite-mib` e `--progresso`, com JSON `formato`, `arquivos`,
  `n_arquivos`, `tar_bytes` e `entrada/entrada_bytes/saida_bytes`.
- **Fuzz/ASan**: `native/fuzz_target.cpp` passou a gerar sementes válidas dos
  11 contêineres standalone (via `container_compress_interno`) e 80 mutações/
  truncamentos de cada uma antes do laço de codecs, aumentando a cobertura das
  APIs de contêiner no ASan/libFuzzer.
- **CI**: `tests/test_hardening.py` incluído em `.github/workflows/ci.yml` e
  `cuda.yml`.

### Validação e testes

- `tests/test_hardening.py` (18ª suíte): TAR direto + interop `tarfile`
  (Python e nosso), casos maliciosos (traversal, absoluto, symlink, hardlink,
  fifo, char), checksum inválido, truncamento, lixo após trailer, 9 formatos
  (`tar`, gzip, bzip2, xz, zstd, brotli, lz4, lzfse, lzma) via CLI com JSON,
  `--progresso`, erros esperados, limite de expansão, GUI (`_OPERACOES`,
  `_params_job`, `_linha_log`), daemon JSON-RPC (`tar`/`untar` gzip) e smoke de
  packaging; **tudo certo**.
- **Suítes afetadas**: `test_cli.py`, `test_daemon.py`, `test_formatos.py`,
  `test_produto.py`, `test_hardening.py` e `test_fuzz_nativo.py` verdes;
  `cargo test --release` desktop 3 ok; `node --check desktop/ui/app.js` ok;
  YAML dos workflows válido.
- **Fuzz/ASan**: `tools/build_fuzz_asan.ps1 -Seed 42 -Iteracoes 400`
  recompilado com as sementes de contêineres: `fuzz standalone ok` /
  `fuzz ASan ok`.

## Fase 6 - Onda CUDA moderna 1 (LZVN, ID 25, em lote)

Data: **2026-12-21**.

### O que foi entregue

- **Descompressão LZVN na GPU** (`native/gpurar_cuda.cu`):
  `dev_parse_lzvn_tokens` (1 thread/chunk) interpreta o stream LZVN com a
  mesma semântica do decoder vendor: literais (`sml_l` 0xE1..0xEF, `lrg_l`
  0xE0), matches combinados (`sml_d`, `med_d` 0xA0..0xBF, `lrg_d`, `pre_d`
  com distância anterior), matches só com distância anterior (`sml_m`
  0xF1..0xFF, `lrg_m` 0xF0), `nop` (0x0E/0x16), EOS de 8 bytes (0x06 + 7
  zeros) exigido no fim exato do corpo, validação de distância/limites e
  emissão de tokens literal/match no formato já usado pelo pipeline
  `k_fill_lz_parents` + `k_jump_lz` (pointer jumping) + `k_gather_lz`.
  Saída descomprimida é byte-idêntica à original; falhas/truncamentos/
  corrupções retornam `false` e caem no caminho CPU do core (que rejeita o
  erro com mensagem clara). Otimizações: `k_jump_lz` faz 4 passos de pointer
  jumping por rodada (4^r) com parada adaptativa; buffers de dispositivo
  (`comp`/`out`/`init` e pool único para tokens/parent/arrays de jobs) são
  persistentes entre grupos/chamadas; grupos vão até 256 chunks / 16 MiB.
- **Compressão LZVN na GPU**: dois caminhos em `compress_batch_lz_gpu`:
  - **chunks <= 64 KiB**: `k_encode_lzvn_chunks` (1 thread/bloco, 256
    threads para inicializar a tabela, hash table de 8192 buckets `uint16_t`
    em shared memory, candidato mais recente, matches 4..258, janela 65535)
    emite o stream LZVN direto no dispositivo com literais embutidos,
    `sml_d`/`lrg_d`, `pre_d`/`sml_m`/`lrg_m` e EOS; uma chamada cobre todos
    os chunks (buffers de dispositivo persistentes) e evita o custo por
    chunk de sorts/scans/CUB e sincronizações.
  - **chunks > 64 KiB**: pipeline LZ77 CUDA (`gpurar_lz77_greedy`:
    `min_len=4`, `max_len=258`, `janela=65535`, `cadeia=64`) e emissor no
    host `codec_lzvn_body_from_matches` (literais embutidos, `sml_d`/`lrg_d`,
    `pre_d`/`sml_m`/`lrg_m`, EOS).
  O stream gerado é LZVN válido (aceito pelo vendor CPU e pelo decoder GPU),
  mas não é byte-idêntico ao encoder vendor (matching/hash/pending próprios,
  como na GPU em lote da Onda 1).
- **Integração**: hooks do lote CUDA em `gpurar_compress_cpp`/
  `gpurar_decompress_cpp` agora incluem alg 25; CLI Rust (`suporta_gpu_lz`)
  aceita 25 em `compress`/`decompress --motor cuda`; registro
  `gpurar_codecs_impl.h` marca `gpu=1` no LZVN (descrição atualizada).
- **Correção no wrapper Python** (`gpurar/codecs.py`): `_configurar` agora
  aceita a DLL CUDA aliasando os símbolos `gpurar_cuda_*` para
  `gpurar_core_*`, corrigindo `usar_cuda=True`/`--motor cuda` no wrapper e na
  CLI Python.

### Otimização do lote LZVN (pós-onda CUDA moderna 1)

Comparação antes/depois (mesmo dataset 4 MiB misto, API C, mediana de 7):

| chunk | GPU comp antes | GPU comp depois | GPU desc antes | GPU desc depois | CPU comp/desc |
|---|---:|---:|---:|---:|---:|
| 32 KiB | 42,6 | 235-240 | 190,4 | 282-290 | 139-141 / 328-337 |
| 64 KiB | 75,1 | 158 | 210,4 | 281-286 | 147 / 327-341 |
| 1 MiB | 148,2 | 150-154 | 183,3 | 259-267 | 146-147 / 331-332 |

- Ganhos: compressão GPU ~5,5x em 32 KiB, ~2,1x em 64 KiB e ~1,0x em 1 MiB;
  descompressão GPU ~1,5x em 32/64 KiB e ~1,45x em 1 MiB. A compressão GPU
  passou a superar o CPU nos três tamanhos; a descompressão ainda fica
  ~10-20% atrás do CPU, com saída byte-idêntica.
- Tradeoff de razão nos chunks pequenos: o matcher hash sequencial gera
  stream ~5-9% maior que o vendor/CPU em 32/64 KiB (397.510 vs 364.011 B e
  370.242 vs 350.575 B); em 1 MiB o caminho CUB mantém ~0,19% (340.805 vs
  340.175 B). Os bytes de saída são validados pelo decode roundtrip.

### Benchmark in-process (API C, 4 MiB misto, mediana de 7)

Dataset determinístico (1.853.552 B de texto repetitivo + 1.853.552 B de
bytes 0..255 repetidos + 300 KiB pseudoaleatórios, seed 20261221). Valores em
MiB/s (mediana de 7, aquecimento 1) e tamanho do `.gpurar` gerado:

| chunk | CPU comp | GPU comp | CPU desc | GPU desc (GPU→GPU) | GPU desc (CPU→GPU) | bytes CPU | bytes GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 KiB | 139,3 | 235,4 | 336,9 | 290,4 | 282,0 | 364.011 | 397.510 |
| 64 KiB | 147,3 | 158,1 | 340,6 | 281,2 | 280,7 | 350.575 | 370.242 |
| 1 MiB | 146,6 | 150,1 | 331,2 | 266,9 | 261,8 | 340.175 | 340.805 |

### Validação e testes

- `tests/test_codecs_modern.py` ganhou a seção `[GPU em lote LZVN (25):
  CUDA]`: compressão direta pela DLL CUDA (chunk 32 KiB, `motor="gpu"`),
  cada chunk não-stored validado pelo decoder vendor CPU (`core`), roundtrip
  GPU→GPU, roundtrip com chunk 64 KiB (kernel sequencial) e 128 KiB (pipeline
  CUB), CPU→GPU de stream vendor com `motor="gpu"`, filtro delta em lote,
  rejeição de 4 streams truncados/corrompidos e CLI Rust `--motor cuda`
  (GPU→GPU, GPU→CPU, CPU→GPU e delta) — **tudo certo**.
- `tests/test_produto.py`: roundtrip do wrapper Python `usar_cuda=True`
  (LZVN em lote) com validação CPU/CUDA.
- Builds: `gpurar_core.dll` 2.283.008 B, `gpurar_cuda.dll` 3.655.168 B,
  `gpurar-native.exe` 311.296 B.
- **Limitações**: o lote CUDA de LZVN só vale para `.gpurar`/alg 25 no build
  CUDA; o comando genérico `codec` (payload único) e os demais codecs
  modernos seguem CPU-only; `--motor auto` mantém CPU (GPU só com
  `--motor cuda` explícito). O stream comprimido GPU não é byte-idêntico ao
  vendor; em chunks <=64 KiB o matcher hash é ~5-9% menos eficiente em razão.
  Zstd/Brotli/LZMA/LZHAM/PPMd/ZPAQ/Density não foram levados à GPU nesta
  onda por serem sequenciais em range/entropia/modelo/estado no nível de
  bloco/fluxo (paralelizam apenas entre chunks via `workers`/threads).

## Fase 6 - Onda CUDA moderna 2 (filtros e CRC em GPU)

Data: **2026-12-21**.

### O que foi entregue

- **Kernels CUDA de filtros** em `native/gpurar_cuda.cu` (`namespace
  gpurar_gpu`):
  - `delta`: encode paralelo (`out[i]=in[i]-in[i-1]`) e decode via
    `cub::DeviceScan::InclusiveSum<uint8_t>` (soma mod 256).
  - `shuffle4`: `k_filtro_shuffle4_enc`/`dec` com transposição em shared
    memory por tile de 256 grupos; cauda `n%4` copiada por D2D.
  - `BCJ x86`: compactação de candidatos `E8/E9` (`k_bcj_count`,
    `cub::DeviceScan::InclusiveSum` das contagens por bloco de 256 B,
    `k_bcj_scatter` com ballot/rank), seleção gulosa no host sobre os
    candidatos (garante espaçamento >=5; fallback CPU se candidatos >
    n/8) e `k_bcj_apply` (1 thread por match selecionado) sobre cópia
    D2D do buffer; encode/revert byte-idênticos ao loop CPU.
- **CRC32 e CRC64 em GPU**: `k_crc32_segments`/`k_crc64_segments` (1 thread
  por segmento de 512 B, tabela em shared memory) + combinação GF(2) com
  matriz fixa de 512 B e `combine` genérico para a cauda; polinômios
  zlib `0xEDB88320` (CRC32) e CRC-64/XZ `0xC96C5795D7870F42` (CRC64).
  Cauda <512 B calculada em CPU com a mesma tabela.
- **API C exportada** em `gpurar_cuda.dll`: `gpurar_cuda_filtro_gpu`
  (encode/decode), `gpurar_cuda_crc32_gpu` e `gpurar_cuda_crc64_gpu`
  (host pointers; incluem H2D/D2H; fallback CPU para entradas pequenas).
- **Integração nos codecs modernos** (somente quando a DLL CUDA está em
  uso, ex.: `usar_cuda=True` no wrapper Python ou `--motor cuda`):
  `codec_aplicar_filtro_otimizado`/`codec_reverter_filtro_otimizado`
  chamam a GPU para delta/BCJ/shuffle em buffers >=256 KiB;
  `gpurar_xz_digest` usa CRC32/CRC64 GPU em dados >=256 KiB (CRC64/XZ
  default e CRC32 aceito no decode); `crc32_buf` usa CRC32 GPU >=256 KiB,
  acelerando também os chunks `.gpurar` >=256 KiB (ex.: chunk 1 MiB) e a
  API `crc32` nas builds CUDA. `SHA-256` permanece CPU (Merkle-Damgard
  sequencial por mensagem; Gpu não traria ganho em fluxo único).
- **Buffers persistentes** de dispositivo (entrada/saída, tmp CUB,
  contagens/offsets/candidatos/selecionados, buffers de CRC) para evitar
  alocação por chamada.

### Benchmark (4 MiB misto com chamadas E8/E9, host API, mediana de 7-9)

Filtros/CRC via API C (GPU inclui H2D + kernel + D2H; CPU em C++/O2 com os
mesmos loops do core):

| operação | CPU | GPU | razão |
|---|---:|---:|---:|
| delta encode | 2,71 ms (1474 MiB/s) | 2,52 ms (1585 MiB/s) | 1,07x |
| delta decode | 2,65 ms (1509 MiB/s) | 2,53 ms (1580 MiB/s) | 1,05x |
| BCJ encode | 3,02 ms (1325 MiB/s) | 2,57 ms (1558 MiB/s) | 1,18x |
| BCJ decode | 3,02 ms (1325 MiB/s) | 2,60 ms (1541 MiB/s) | 1,16x |
| shuffle4 encode | 2,01 ms (1995 MiB/s) | 2,47 ms (1618 MiB/s) | 0,81x (CPU mais rapido) |
| shuffle4 decode | 1,79 ms (2237 MiB/s) | 2,50 ms (1599 MiB/s) | 0,72x (CPU mais rapido) |
| CRC32 | 7,39 ms (541 MiB/s) | 0,86-1,65 ms (2,5-4,6 GiB/s) | 4,5-8,6x |
| CRC64 | 7,29 ms (548 MiB/s) | 1,37 ms (2926 MiB/s) | 5,3x |

Leitura: filtros em buffer host são limitados pela cópia H2D/D2H; delta e
BCJ têm ganho pequeno (5-18%), shuffle fica ~20-40% mais lento que o CPU
quando o buffer está no host (o kernel existe/é testado, mas o hook só é
ativo com CUDA explícito); CRC32/CRC64 têm ganho grande (4,5-8,6x) e
compensam a transferência. Em `.gpurar` LZVN com chunk 1 MiB, o CRC32 GPU
reduziu a descompressão GPU de ~15,4 ms para ~9,7 ms (405-413 MiB/s contra
311-312 MiB/s do CPU na mesma rodada; compressão GPU 191 MiB/s contra
118 MiB/s do CPU). Nos codecs modernos (Zstd/xz), os testes confirmam que
os filtros/CRC GPU produzem bytes idênticos aos do CPU (inclusive xz
decodificado pela stdlib `lzma`).

### Validação e testes

- `tests/test_codecs_modern.py`: seção `[GPU: filtros delta/BCJ/shuffle e
  CRC32/CRC64 em CUDA]` - 8 amostras (vazio a 151 KiB com padrão BCJ) por
  filtro contra `filtro_enc`/`filtro_dec` de referência; CRC32 em 9 tamanhos
  (0..1 MiB) contra `zlib.crc32`; CRC64 contra vetor `123456789` =
  `0x995DC9BBDF1939FA` e referência Python em 8 tamanhos - **tudo certo**.
- `tests/test_produto.py`: wrapper `usar_cuda=True` com Zstd + filtros
  delta/BCJ/shuffle byte-idênticos ao CPU, xz/LZMA2 com CRC64 GPU
  byte-idêntico e decodificado pela stdlib `lzma`, xz + filtro BCJ e
  `.gpurar` LZVN chunk 1 MiB com CRC32 GPU - **tudo certo**.
- **18 suítes Python verdes**; builds `gpurar_core.dll` (2.283.008 B) e
  `gpurar_cuda.dll` (3.759.104 B + guarda de tamanho) ok.
- **Limitações**: SHA-256 segue CPU (sequencial); shuffle/BCJ/delta em
  buffer host têm ganho limitado ou negativo por causa das cópias (delta/BCJ
  levemente mais rápidos, shuffle mais lento; filtros só rodam na GPU com
  DLL CUDA/opt-in); BCJ em dados com >~12,5% de bytes E8/E9 cai no CPU;
  buffers >2 GiB no filtro e >4 GiB em CRC caem no CPU; kernels são usados
  somente em builds com `GPURAR_CUDA_BUILD` (core CPU puro permanece igual).

## Fase 6 - Onda CUDA moderna 3 (fusão de filtros e CRC no lote LZ)

Data: **2026-12-21**.

### O que foi entregue

- **Compressão LZVN <=64 KiB com filtro fundido na GPU**:
  `compress_batch_lz_gpu` recebe `filtro`; em `compress_lzvn_small_gpu` a
  entrada original é copiada uma única vez para `g_le.in`,
  `filtro_aplicar_chunks_dev` filtra por chunk no dispositivo (delta em um
  kernel `k_filtro_delta_enc_chunks` com reset em cada chunk; BCJ com
  `bcj_gpu_dev` ciente de fronteiras de chunk e deslocamento local E8/E9;
  shuffle com `filtro_dev` por chunk) e o kernel de encoding lê o buffer
  filtrado no dispositivo. Elimina o `filt_buf` host e o H2D/D2H extra do
  filtro; para os demais caminhos LZ (>64 KiB ou LZ4/Snappy/LZF/LZFX) o
  filtro de compressão continua no host (o stream é montado no host).
- **Descompressão com filtro reverso fundido no lote (todos os codecs LZ
  em lote: LZ4, Snappy, LZF, LZFX e LZVN)**: `decompress_batch_lz_gpu`
  recebe o filtro por job; após `k_gather_lz`, o filtro é revertido no
  dispositivo para `d_init` antes do D2H (sem H2D/D2H extra):
  - delta uniforme: um `cub::DeviceScan::InclusiveSum` sobre o grupo +
    `k_job_bases`/`k_delta_fix` (prefixo global corrigido por chunk);
  - BCJ uniforme: versão layout (`k_bcj_count_layout`,
    `k_bcj_scatter_layout`, `k_bcj_apply_layout`) com offsets/tamanhos por
    job no dispositivo e seleção gulosa resetando por job;
  - shuffle uniforme/misto ou qualquer job não uniforme: `filtro_dev` por
    job (delta/BCJ/shuffle) e cópia D2D para jobs sem filtro.
  O core não reverte mais filtros no host no caminho GPU (fallback CPU
  continua cobrindo falhas/entradas não suportadas).
- **CRC32 de todos os chunks fundido na GPU**:
  `crc32_chunks_gpu_host` constrói descritores de segmentos de 512 B por
  chunk, executa `k_crc32_segs_desc` numa única chamada (1 H2D + 1 kernel +
  1 D2H) e combina por chunk com a matriz fixa de 512 B + `combine`
  genérico na cauda. Usado no caminho GPU da compressão (substitui
  `crc32_buf` por chunk) e no caminho GPU da descompressão (valida todos os
  CRC32 em lote antes dos eventos de progresso; fallback CPU por chunk se
  o helper falhar).
- **Testes atualizados**: `tests/test_codecs_modern.py` valida os filtros
  delta/BCJ/shuffle fundidos no lote LZVN (compressão e reversão no
  dispositivo, incluindo stream vendor CPU->GPU) e mantém os testes diretos
  de filtros/CRC; `test_codecs_lz.py`/`test_produto.py` exercitam o lote
  LZ4/Snappy/LZF/LZFX e o `.gpurar` com filtros/CRC.

### Benchmark (4 MiB, API C, mediana de 5-7, MiB/s)

Dataset misto padrão (`bench_lzvn_gpu.py`, sem filtro):

| chunk | CPU comp | GPU comp | CPU desc | GPU desc (GPU→GPU) | GPU desc (CPU→GPU) |
|---|---:|---:|---:|---:|---:|
| 32 KiB | 111,9 | 323,9 | 305,0 | 502,1 | 461,0 |
| 64 KiB | 122,1 | 204,9 | 315,9 | 485,2 | 470,8 |
| 1 MiB | 137,8 | 179,7 | 307,3 | 419,5 | 404,9 |

Dataset com chamadas E8/E9 (`bench_lzvn_filtros.py`), chunks de 32 KiB:

| filtro | CPU comp | GPU comp | CPU desc | GPU desc (GPU→GPU) | GPU desc (CPU→GPU) |
|---|---:|---:|---:|---:|---:|
| none | 122,9 | 287,5 | 317,1 | 459,6 | 456,3 |
| delta | 126,4 | 371,8 | 251,2 | 415,8 | 456,8 |
| BCJ | 86,2 | 358,3 | 278,7 | 401,8 | 397,8 |
| shuffle | 103,5 | 280,3 | 299,8 | 331,7 | 341,4 |

- Ganhos da fusão/CRC em relação à rodada anterior (32 KiB, mesmo dataset
  sem filtro): GPU compressão 235-240 -> 324 MiB/s; GPU descompressão
  282-290 -> 461-502 MiB/s (o CRC32 por lote deixa a GPU ~1,5-1,6x acima do
  CPU). Com filtros em 32 KiB a compressão GPU fica em 280-372 MiB/s contra
  86-126 do CPU e a descompressão fundida em 332-460 MiB/s contra 251-317.
- Em chunks de 1 MiB o dataset filtrado mostrou compressão GPU 146-158 MiB/s
  (BCJ/none/delta; shuffle 92) contra 112-126 do CPU e descompressão GPU
  196-239 MiB/s contra 255-322 do CPU (neste dataset o parser/pointer jumping
  domina e o caminho CUB de compressão não funde o filtro; os filtros no
  dispositivo continuam corretos e a fusão de CRC beneficia ambos).
- Buffers fusionados evitam o par H2D/D2H do filtro (~1-2 ms em 4 MiB) e
  deixam os kernels de filtro rodarem sobre dados já no dispositivo.

### Validação e testes

- **18 suítes Python verdes**; `test_codecs_modern.py` (filtros fundidos
  delta/BCJ/shuffle + CPU->GPU revert + CRC/filtros diretos),
  `test_codecs_lz.py` (LZ4/Snappy/LZF/LZFX + delta em lote) e
  `test_produto.py` (wrapper CUDA com filtros/CRC em codecs modernos e
  `.gpurar` chunk 1 MiB) passam; `test_hardening.py` ok com a release.
- Builds: `gpurar_core.dll` 2.283.008 B; `gpurar_cuda.dll` 3.801.088 B;
  `gpurar-native.exe` 311.296 B.
- **Limitações**: fusão de filtro na compressão só para LZVN <=64 KiB
  (demais algoritmos/streams montados no host ainda filtram no CPU); fusão
  de filtro na descompressão cobre todos os codecs LZ em lote, mas
  shuffle/misto usa um kernel por job; BCJ com >~12,5% de bytes E8/E9 cai
  no fallback CPU; chunks >64 KiB no LZVN não têm filtro fundido na
  compressão (mas CRC32/CRC64 e reversão de filtro na descompressão são
  GPU); SHA-256 permanece CPU.

## Fase 6 - Onda CUDA moderna 4 (fusão de filtro na compressão de todos os codecs LZ em lote)

Data: **2026-12-21**.

### O que foi entregue

- **Fusão de filtro estendida a LZ4 (3), Snappy (4), LZF (5), LZFX (9) e
  LZVN >64 KiB**: `gpurar_compress_cpp` no caminho GPU passa a entregar a
  entrada original + `filtro` a `compress_batch_lz_gpu` (sem `filt_buf`
  host). No dispositivo, `filtro_aplicar_chunks_dev` aplica delta/BCJ/
  shuffle por chunk sobre a cópia única da entrada; `gpurar_lz77_greedy_dev`
  (novo export de `lz77_native.cu`, com o pipeline LZ77+CUB aceitando
  ponteiro de dispositivo em vez de copiar cada chunk) casa direto sobre o
  buffer filtrado; o conversor de matches usa uma única cópia D2H dos bytes
  filtrados (para literais) — sem filter CPU/H2D extra por chunk.
- **LZVN <=64 KiB** continua com o kernel sequencial integralmente no
  dispositivo (sem cópia intermediária de volta para literais).
- **Testes**: `tests/test_codecs_lz.py` cobre LZ4/Snappy/LZF/LZFX com
  delta/BCJ/shuffle fundidos (12 casos: roundtrip GPU, `motor="gpu"` e
  chunks validados contra decoders Python + `filtro_enc/dec`); os testes de
  LZVN fundido seguem em `tests/test_codecs_modern.py`.

### Benchmark (4 MiB com chamadas E8/E9, chunks 32 KiB, API C, mediana de 5)

Compressão CPU (core, filtro CPU + codec CPU) x GPU (CUDA, filtro fundido):
| codec | filtro delta CPU -> GPU (MiB/s) | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 195,9 -> 32,8 | 211,7 -> 41,0 | 206,5 -> 30,4 |
| snappy | 317,6 -> 39,3 | 266,2 -> 40,4 | 254,7 -> 30,3 |
| lzf | 202,0 -> 32,6 | 155,9 -> 33,0 | 166,1 -> 25,8 |
| lzfx | 202,5 -> 36,1 | 164,2 -> 36,2 | 179,4 -> 27,3 |
| lzvn | 91,3 -> 346,8 | 77,2 -> 300,1 | 70,1 -> 259,5 |

Leitura: a fusão foi concluída e validada byte a byte (corpo do codec =
codec(filtro(chunk))), eliminando o filtro CPU/H2D por chunk no caminho
CUDA. Em LZVN <=64 KiB o kernel sequencial no dispositivo continua muito
mais rápido que o CPU; em LZ4/Snappy/LZF/LZFX a compressão GPU segue
dominada pelo pipeline LZ77+CUB por chunk (já mais lento que o CPU desde a
Onda 1; chunks de 32 KiB amplificam sorts/scans/launches) — a fusão não
muda o matcher, apenas remove o custo/transferência do filtro host, então
esses codecs continuam recomendados em CPU (`--motor auto`).

### Validação

- **18 suítes Python verdes**; novos 12 casos de filtros fundidos em
  `test_codecs_lz.py` passam; `test_codecs_modern.py` (LZVN fundido +
  filtros/CRC diretos) e `test_produto.py` (wrapper CUDA, xz/LZMA2 CRC64,
  `.gpurar` 1 MiB) seguem verdes.
- Builds: `gpurar_core.dll` 2.283.008 B; `gpurar_cuda.dll` 3.801.600 B.
- **Limitações**: a lentidão de compressão dos codecs LZ rápidos em GPU
  permanece (matcher CUB por chunk); em chunk 32 KiB a GPU fica ~5-8x atrás
  do CPU nesses quatro codecs; para LZ4/Snappy/LZF/LZFX/LZVN>64 KiB ainda
  há uma cópia D2H única do buffer filtrado para montar literais no host
  (o stream é montado no host); a fusão total sem cópia D2H só no LZVN
  <=64 KiB (encoder no dispositivo).

## Fase 6 - Onda CUDA moderna 5 (matcher/encoder sequencial em GPU para LZ4/Snappy/LZF/LZFX <=64 KiB)

Data: **2026-12-21**.

### O que foi entregue

- Novo caminho de compressão em `native/gpurar_cuda.cu` para **LZ4 (3),
  Snappy (4), LZF (5) e LZFX (9)** em chunks `<= 64 KiB`, substituindo o
  pipeline LZ77+CUB por chunk:
  - `k_encode_lz_chunks<ALG>`: 1 thread por bloco (256 threads só para
    inicializar a tabela), tabela hash de 8192 buckets `uint16_t` em shared
    memory, candidato mais recente, hash de 4 bytes, matches >=4;
  - emissores no dispositivo para os formatos completos:
    - **LZ4 block**: token literais/match, extensão 255, offset 16-bit,
      match limitado a 258 e regras de últimas 5 literais/12 bytes finais;
    - **Snappy block**: varint do tamanho + tags de literal (extensão
      1..4 B) + cópias tipo 2 (até 64 B por tag, offset 16-bit);
    - **LZF/LZFX**: literais 1..32 B, match 3..264 B, offset <=8192,
      extensão de comprimento (ctrl 7 + byte extra).
  - uma chamada cobre todos os chunks; filtro delta/BCJ/shuffle continua
    fundido no dispositivo (`filtro_aplicar_chunks_dev`); saída inteira no
    dispositivo e copiada uma vez (buffer fixo `chunk + chunk/4 + 512`);
    fallback para o pipeline CUB anterior se o limite de saída/entrada não
    se aplicar.
- **Resultado**: elimina sorts/scans CUB e sincronizações por chunk na
  compressão de chunks pequenos; em 32 KiB a compressão GPU passou a
  superar o CPU nos quatro codecs (e no LZVN), com stream LZ4 ~3% maior,
  Snappy praticamente igual e LZF/LZFX/LZVN ~10% maiores (hash 4 bytes /
  candidato único).

### Benchmark (4 MiB com E8/E9, API C, mediana de 5, MiB/s, CPU x GPU)

Chunks de 32 KiB (filtro fundido):
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 244,4 -> 325,5 | 212,4 -> 349,9 | 184,2 -> 283,6 |
| snappy | 303,7 -> 304,8 | 262,7 -> 321,1 | 255,1 -> 330,5 |
| lzf | 218,4 -> 351,3 | 198,3 -> 389,7 | 200,0 -> 331,2 |
| lzfx | 219,4 -> 391,1 | 195,2 -> 390,7 | 197,3 -> 304,2 |
| lzvn | 124,2 -> 353,5 | 111,0 -> 343,6 | 107,2 -> 273,8 |

Chunks de 64 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 274,1 -> 186,2 | 240,8 -> 203,5 | 215,9 -> 179,5 |
| snappy | 296,7 -> 192,1 | 230,2 -> 169,1 | 235,5 -> 198,9 |
| lzf | 233,8 -> 243,1 | 205,2 -> 232,8 | 201,2 -> 229,5 |
| lzfx | 233,8 -> 245,6 | 216,4 -> 254,1 | 207,3 -> 242,5 |
| lzvn | 133,1 -> 204,1 | 113,7 -> 200,9 | 115,9 -> 193,3 |

Leitura: em 32 KiB o kernel sequencial supera o CPU em todos os filtros
(1,0-2,0x; LZVN 2,5-3,1x), resolvendo o gargalo do matcher CUB por chunk.
Em 64 KiB há 64 blocos (1 thread/bloco) e o custo por thread dobra; LZF/LZFX
e LZVN seguem mais rápidos que o CPU, LZ4/Snappy ficam ~1,2-1,5x atrás.
Chunks >64 KiB seguem no pipeline LZ77+CUB anterior.

### Validação

- `tests/test_codecs_lz.py`: todos os testes de GPU existentes (LZ4/Snappy/
  LZF/LZFX + filtros fundidos delta/BCJ/shuffle) passam com o novo encoder,
  com chunks validados pelos decoders Python de referência; **18 suítes
  Python verdes**.
- Build: `gpurar_cuda.dll` 3.842.048 B; `gpurar_core.dll` 2.283.008 B.
- **Limitações**: encoder sequencial em 1 thread/bloco só para `<=64 KiB`;
  hash de 8192 buckets/candidato único gera stream ~3-10% maior que o CPU
  (Snappy ~igual); lotes de 64 KiB ficam atrás do CPU em LZ4/Snappy;
  `--motor auto` segue CPU (CUDA explícito); chunks >64 KiB ainda usam CUB.

## Fase 6 - Onda CUDA moderna 6 (otimização de 64 KiB e razão do encoder sequencial GPU)

Data: **2026-12-21**.

### O que foi entregue

- **Divisão em duas metades para Snappy/LZF/LZFX em chunks >32 KiB**:
  `k_encode_lz_chunks_split<ALG>` usa 2 threads/bloco (tabela hash de 8192
  `uint16_t` por metade, 32 KiB de shared memory), cada thread codifica sua
  metade com a mesma tabela/hash de um chunk de 32 KiB. Como os tags de
  Snappy e LZF são auto-delimitados (e distâncias são relativas ao ponto
  atual), as metades são concatenadas no host: LZF/LZFX `corpo0||corpo1`;
  Snappy `varint(n)||tags0||tags1` (o header é emitido só uma vez).
  LZ4 **não** permite concatenar blocos independentes (não há marcador de
  fim; o último token só termina literais se estiver no fim do stream),
  então LZ4 em 64 KiB continua em 1 thread/bloco, agora com tabela de
  **16384 buckets** (`k_encode_lz_chunks<3,14>`, 32 KiB shared) para
  melhorar a razão sem perder a ocupação (64 blocos).
- **LZF/LZFX com hash de 3 bytes** (`dev_lz_hash3`, matches >=3), usando a
  janela de 8192 e comprimento 3..264.
- **Testes**: `tests/test_codecs_lz.py` agora valida chunks de **32 KiB e
  64 KiB** com filtros none/delta/BCJ/shuffle nos quatro codecs (32 casos),
  conferindo corpo com decoders Python de referência, filtro reverso,
  roundtrip e `motor="gpu"`.

### Benchmark (4 MiB com E8/E9, API C, mediana de 5, MiB/s, CPU x GPU)

Chunks de 32 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 188,6 -> 318,7 | 170,1 -> 308,2 | 166,1 -> 273,9 |
| snappy | 270,1 -> 308,0 | 219,5 -> 288,6 | 211,7 -> 269,8 |
| lzf | 183,5 -> 368,4 | 159,0 -> 328,4 | 156,2 -> 308,9 |
| lzfx | 204,8 -> 358,4 | 160,3 -> 350,6 | 179,4 -> 276,9 |
| lzvn | 103,3 -> 284,2 | 76,4 -> 293,3 | 76,8 -> 281,7 |

Chunks de 64 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 235,4 -> 184,1 | 187,3 -> 187,9 | 186,2 -> 184,3 |
| snappy | 287,6 -> 261,6 | 245,9 -> 246,5 | 232,0 -> 248,4 |
| lzf | 199,0 -> 277,2 | 170,8 -> 235,9 | 174,7 -> 262,5 |
| lzfx | 206,7 -> 294,9 | 177,7 -> 268,2 | 174,1 -> 251,7 |
| lzvn | 111,4 -> 198,2 | 85,6 -> 192,3 | 86,6 -> 182,3 |

Leitura: com o split, Snappy 64 KiB subiu de ~169-199 para 246-262 MiB/s
(praticamente empatado com o CPU; shuffle até 7% à frente); LZF/LZFX
64 KiB passaram a 236-295 MiB/s (1,4-1,5x o CPU); LZ4 64 KiB ficou ~igual
ao CPU em BCJ/shuffle (~184-188) e ~1,3x atrás em delta (1 thread, sem
split); LZVN 64 KiB 182-198 MiB/s (1,8-2,3x CPU). Em 32 KiB a GPU segue à
frente em todos os filtros (1,1-3,8x). Tamanhos de stream em 64 KiB
(~4 MiB, filtro delta): LZ4 +3%, Snappy +3%, LZF/LZFX +0,5%, LZVN +9%.
- **Limitações**: split só para Snappy/LZF/LZFX (LZ4 precisa fluxo único);
  chunks >64 KiB seguem no CUB; hash de candidato único/buckets limitados
  mantêm o stream alguns % maior que os encoders CPU; `--motor auto` segue
  CPU.
- **Validação**: 32 casos novos/estendidos em `test_codecs_lz.py` verdes;
  **18 suítes Python verdes**; build `gpurar_cuda.dll` 3.893.248 B.

## Fase 6 - Onda CUDA moderna 7 (razao do encoder sequencial GPU: atualizacao de hash e matches longos)

Data: **2026-12-21**.

### O que foi entregue

- **Atualizacao da tabela hash dentro dos matches (passo 4)** nos encoders
  sequenciais GPU (`k_encode_lz_chunks`, `k_encode_lz_chunks_split` e
  `k_encode_lzvn_chunks`): ao consumir um match, as posicoes internas
  `pos+1, pos+5, ...` tambem entram na tabela, melhorando a qualidade dos
  matches seguintes (especialmente em dados estruturados/repetitivos).
- **Remocao do limite artificial de 258 bytes** em LZ4 e LZVN: matches longos
  passam a ser emitidos como um unico match (extensoes LZ4 / `match_rest`
  LZVN), reduzindo tokens e distancias redundantes. A simulacao previa
  mostrou ~2-3% de ganho so com isso em LZ4.
- **LZVN com tabela maior em 64 KiB**: `k_encode_lzvn_chunks<SHIFT>` usa
  8192 buckets `uint16_t` em shared para chunks <=32 KiB e **16384 buckets**
  (32 KiB shared) para chunks de 64 KiB; hash4 compartilhado
  (`dev_lz_hash4`); LZF/LZFX com hash4 (matches >=3).
- **Testes**: `tests/test_codecs_modern.py` passou a validar os filtros
  delta/BCJ/shuffle fundidos no lote LZVN tambem em **64 KiB** (6 casos) e
  `test_codecs_lz.py` cobre 32/64 KiB x 4 codecs x 4 filtros (32 casos).

### Benchmark (4 MiB com E8/E9, API C, MiB/s, CPU -> GPU, delta/BCJ/shuffle)

Chunks de 32 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 234,9 -> 334,8 | 206,3 -> 297,8 | 196,5 -> 271,7 |
| snappy | 308,2 -> 366,0 | 264,5 -> 307,9 | 254,4 -> 294,2 |
| lzf | 197,8 -> 339,3 | 195,1 -> 338,6 | 194,6 -> 293,4 |
| lzfx | 222,7 -> 355,2 | 191,1 -> 316,9 | 188,3 -> 282,4 |
| lzvn | 123,5 -> 333,9 | 105,4 -> 340,1 | 102,7 -> 282,0 |

Chunks de 64 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 264,0 -> 186,9 | 232,4 -> 175,2 | 227,9 -> 155,0 |
| snappy | 309,5 -> 234,3 | 264,3 -> 226,9 | 276,8 -> 230,3 |
| lzf | 231,8 -> 273,1 | 198,6 -> 261,1 | 202,7 -> 269,2 |
| lzfx | 229,6 -> 268,9 | 191,3 -> 250,0 | 198,6 -> 278,3 |
| lzvn | 132,6 -> 190,8 | 115,1 -> 188,9 | 108,6 -> 176,8 |

Tamanhos do stream GPU vs CPU (~4 MiB, filtro none / delta):
| codec | 32 KiB none / delta | 64 KiB none / delta |
|---|---:|---:|
| lz4 | -4,4% / -3,2% | -4,1% / -2,0% |
| snappy | -2,0% / -1,0% | 0,0% / +1,7% |
| lzf / lzfx | -3,0% / -2,9% | -0,9% / -2,3% |
| lzvn | +0,1% / +2,9% | +0,1% / +3,1% |

Leitura: LZ4/LZF/LZFX agora geram streams **menores que o encoder CPU**
(-0,9% a -4,4%), Snappy fica igual ou melhor em 32 KiB e ~1-2% maior em
64 KiB (split perde matches que cruzam a metade), e LZVN caiu de +6-10%
para +0,1% (none) / +3% (delta). A velocidade segue vantajosa em 32 KiB
(1,2-3,2x o CPU) e em LZF/LZFX/LZVN 64 KiB (~1,5-2x); LZ4/Snappy 64 KiB
ficam ~1,2-1,5x atras do CPU (1 thread / split). `--motor auto` segue CPU.
- **Limitacoes**: atualizacao de hash e candidato unico (greedy) mantem
  stream Snappy 64 KiB ~1-2% maior; chunks >64 KiB seguem no CUB.
- **Validacao**: 38 casos de filtros/chunks nos testes de codecs LZ/LZVN;
  **18 suites Python verdes**; build `gpurar_cuda.dll` 3.925.504 B.

## Fase 6 - Onda CUDA moderna 8 (velocidade em 64 KiB: LZ4 split+merge e 2 warps)

Data: **2026-12-21**.

### O que foi entregue

- **LZ4 em 64 KiB: split em 2 warps + tabela pre-preenchida + merge no host**
  (`k_encode_lz4_chunks_split` + `lz4_merge_split_host`): a primeira metade
  e a segunda rodam em warps distintos (threads 0 e 32). Antes de codificar,
  as 256 threads preenchem em paralelo uma tabela de 4096 buckets com a
  ultima posicao de cada hash da primeira metade (`atomicMax` em `uint32`);
  a tabela da segunda metade recebe esse estado, entao matches que cruzam o
  meio do chunk sao encontrados pelo caminho normal (sem custo de lookup
  extra por posicao). O host funde os streams LZ4: prefixo de A + token
  combinado (literal final de A + primeiro literal de B + match de B) +
  resto de B. Inclui casos de borda (metades <13 B, segunda metade vazia,
  chunks parciais).
- **Split de Snappy/LZF/LZFX em warps distintos**: as duas metades agora
  usam thread 0 e thread 32 (em vez de lanes 0/1 do mesmo warp), evitando
  divergencia SIMT entre as metades; padding de 32 entradas entre as tabelas.
- **Testes**: `test_codecs_lz.py` ganhou 19 casos de borda do LZ4 split
  64 KiB (tamanhos 1..131073, inclusive impares/parciais e com filtro delta).

### Benchmark (4 MiB com E8/E9, API C, MiB/s, CPU -> GPU, delta/BCJ/shuffle)

Chunks de 64 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 269,6 -> 276,8 | 224,6 -> 295,2 | 228,7 -> 246,9 |
| snappy | 326,1 -> 282,2 | 258,7 -> 280,9 | 276,9 -> 300,9 |
| lzf | 230,2 -> 362,3 | 196,3 -> 311,4 | 190,0 -> 289,0 |
| lzfx | 211,8 -> 312,7 | 202,1 -> 290,0 | 197,8 -> 291,1 |
| lzvn | 115,1 -> 190,7 | 110,5 -> 185,7 | 113,7 -> 180,6 |

Chunks de 32 KiB (sem regressao; kernel inalterado):
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 234,6 -> 297,6 | 211,1 -> 294,0 | 200,6 -> 277,9 |
| snappy | 310,5 -> 287,2 | 267,9 -> 279,5 | 246,3 -> 264,1 |
| lzf | 207,4 -> 390,1 | 186,3 -> 348,6 | 194,4 -> 296,1 |
| lzfx | 218,6 -> 357,5 | 190,4 -> 364,4 | 190,8 -> 286,5 |
| lzvn | 123,0 -> 367,1 | 110,6 -> 368,1 | 103,2 -> 290,3 |

Tamanhos do stream GPU vs CPU (~4 MiB, filtro none / delta):
| codec | 32 KiB none / delta | 64 KiB none / delta |
|---|---:|---:|
| lz4 | -4,4% / -3,2% | -3,6% / -1,6% |
| snappy | -2,0% / -1,0% | 0,0% / +1,7% |
| lzf / lzfx | -3,0% / -2,9% | -0,9% / -2,3% |
| lzvn | +0,1% / +2,9% | +0,1% / +3,1% |

Leitura: em 64 KiB o LZ4 subiu de ~155-187 para **247-295 MiB/s** (mais
rapido que o CPU em BCJ/shuffle e ~igual em delta) mantendo stream menor
que o CPU (-3,6% none / -1,6% delta); Snappy 64 KiB ficou em 281-301 MiB/s
(perto do CPU), LZF/LZFX em 289-362 MiB/s (~1,4-1,7x o CPU) e LZVN em
181-191 MiB/s (~1,6-1,9x o CPU). Em 32 KiB a GPU segue 1,2-3,6x a frente.
- **Limitacoes**: LZ4 64 KiB usa 4096 buckets por metade (perda de ~0,5%
  de razao vs tabela unica de 16384); Snappy 64 KiB segue ~1-2% maior que
  o CPU em delta; chunks >64 KiB seguem no CUB; `--motor auto` segue CPU.
- **Validacao**: 19 casos de borda LZ4 split + 32 casos 32/64 KiB x
  codecs x filtros; **18 suites Python verdes**; build `gpurar_cuda.dll`
  3.951.616 B.

## Fase 6 - Onda CUDA moderna 9 (velocidade do LZVN 64 KiB: split em 2 warps)

Data: **2026-12-21**.

### O que foi entregue

- **LZVN em 64 KiB com split em 2 warps + tabela pre-preenchida**
  (`k_encode_lzvn_chunks_split` + `dev_enc_lzvn_range`): a 1a metade e a 2a
  metade rodam em warps distintos (threads 0 e 32), com tabelas de 4096
  buckets cada. As 256 threads preenchem em paralelo uma tabela temporaria
  com a ultima posicao de cada hash da 1a metade (`atomicMax` em `uint32`);
  a tabela da 2a metade e inicializada com esse estado, entao matches que
  cruzam o meio do chunk sao encontrados pelo caminho normal do encoder
  (posicoes absolutas dentro do chunk). O host concatena o stream de A sem
  o EOS de 8 bytes (`0x06` + 7 zeros) + stream completo de B. A
  concatenacao e valida porque literais nao usam `d_prev` e o primeiro
  match explicito de B (sml_d/lrg_d) sobrescreve `d_prev` antes de qualquer
  `pre_d`.
- **Encoder LZVN generalizado** (`dev_enc_lzvn_range`): codifica a faixa
  `[start,total)` com posicoes/distancia absolutas, compartilhado pelo
  kernel de 32 KiB (tabela 8192 buckets) e pelo split de 64 KiB.
- **Testes**: `test_codecs_modern.py` ganhou 16 casos de borda do LZVN
  split 64 KiB (tamanhos 1..131073, inclusive impares/parciais e filtro
  delta em 65537/131073), alem dos loops existentes de 32/64 KiB com
  filtros delta/BCJ/shuffle validados pelo decoder vendor CPU.

### Benchmark (4 MiB com E8/E9, API C, MiB/s, CPU -> GPU, delta/BCJ/shuffle)

Chunks de 64 KiB:
| codec | delta CPU -> GPU | BCJ CPU -> GPU | shuffle CPU -> GPU |
|---|---:|---:|---:|
| lz4 | 260,7 -> 224,6 | 234,7 -> 267,7 | 224,0 -> 234,6 |
| snappy | 319,5 -> 272,6 | 275,8 -> 258,2 | 270,6 -> 243,7 |
| lzf | 230,3 -> 308,2 | 199,6 -> 304,3 | 201,9 -> 285,4 |
| lzfx | 224,3 -> 330,4 | 197,7 -> 290,2 | 200,0 -> 293,4 |
| lzvn | 132,2 -> 280,9 | 99,8 -> 282,1 | 111,6 -> 254,5 |

Leitura: o LZVN 64 KiB subiu de ~181-191 para **254-282 MiB/s** (2,1-2,8x
o CPU), com o encoder ainda ganhando dos codecs LZ4/Snappy em 64 KiB; a
variacao tipica entre execucoes e ~10-15%. Os demais codecs nao mudaram de
kernel (32 KiB inalterado).
- **Tamanhos 64 KiB GPU vs CPU (~4 MiB, none/delta)**: lz4 -3,6%/-1,6%;
  snappy 0,0%/+1,7%; lzf/lzfx -0,9%/-2,3%; **lzvn +0,6%/+3,7%** (era
  +0,1%/+3,1% em thread unica; o split perde parte dos matches entre
  metades, recuperados em grande parte pela tabela pre-preenchida).
- **Limitacoes**: LZVN split usa 4096 buckets por metade; chunks >64 KiB
  seguem no CUB; `--motor auto` segue CPU.
- **Validacao**: 16 casos de borda LZVN split + loops 32/64 KiB com
  filtros; **18 suites Python verdes**; build `gpurar_cuda.dll` 3.972.608 B.

## Fase 6 - Onda CUDA moderna 10 (descompressao em lote: parser, fill, pointer jumping e filtros)

Data: **2026-12-21**.

### O que foi entregue

- **Tokenizacao no host para poucos chunks grandes** (`host_parse_lz_tokens`,
  reutilizando `dev_parse_*` marcadas `__host__ __device__`): quando o grupo
  tem **<=32 chunks** (ex.: 1 MiB em 4 MiB), os corpos comprimidos sao
  tokenizados na CPU em paralelo (ate 8 threads) e os tokens sobem por
  `cudaMemcpyAsync` para os arrays do pool. O parser CUDA serial por chunk
  usava apenas 4 lanes de um warp no caso 1 MiB e dominava o tempo (~4-10 ms
  em 4 MiB). Grupos com muitos chunks (32/64 KiB) continuam no parser CUDA
  (paralelo por lane).
- **Indice grosso de tokens para o fill** (`k_build_lz_buckets` +
  `k_fill_lz_parents`): 1 bucket por bloco de 64 bytes guarda o indice do
  token inicial; o fill por byte troca a busca binaria (log ntok) por um
  acesso ao bucket + avanco curto entre tokens vizinhos.
- **Pointer jumping com salto de raizes** (`k_jump_lz`): posicoes ja
  resolvidas (`parent[p] == p`) copiam apenas o proprio indice, evitando 4
  leituras aleatorias por rodada (e mantendo a parada adaptativa).
- **Reversao shuffle4 em lote num unico launch**
  (`k_filtro_shuffle4_dec_jobs`): prefixo de blocos por job em device +
  kernel com blocos globais; antes era um `filtro_dev`/launch por chunk
  (ate 128 launches em 32 KiB).
- **Saida direta e sem zero-init**: para grupos <=16 jobs o D2H vai direto
  para cada `outs[j]` (sem buffer `h_out` intermediario + copia); `h_out`
  usa alocacao sem inicializacao.
- **Testes**: os loops existentes de 32/64 KiB x filtros, bordas de LZ4/LZVN
  em 64 KiB, `.gpurar` 1 MiB no wrapper e corrupcao/truncamento exercitam
  os caminhos CPU-parse, GPU-parse, buckets, jump e shuffle batch; **18
  suites Python verdes**.

### Benchmark de descompressao (4 MiB, API C, mediana intercalada old/new)

| chunk | media 20 casos (5 codecs x 4 filtros) old | new | ganho |
|---|---:|---:|---:|
| 32 KiB | 429,1 MiB/s | **462,3** MiB/s | +8% |
| 64 KiB | 392,0 MiB/s | **412,1** MiB/s | +5% |
| 1 MiB | 255,6 MiB/s | **411,2** MiB/s | **+61%** |

Destaques em 1 MiB (old -> new, MiB/s): lz4 none 360,0 -> 452,0; lz4
shuffle 262,6 -> 423,2; snappy shuffle 236,9 -> 444,1; lzf shuffle
190,9 -> 408,8; lzfx shuffle 185,6 -> 391,9; lzvn none 257,4 -> 410,6;
lzvn bcj 238,9 -> 412,8. Em 32/64 KiB o ganho vem do fill por bucket, salto
de raizes e shuffle em lote (shuffle +5-13%).
- **GPU x CPU (mesma maquina, execucao separada)**: GPU ficou em 1,4-2,2x o
  CPU em 32/64 KiB na maioria dos casos e ~1,3-1,9x em 1 MiB (CPU
  177-314 MiB/s, com variacao de ~10-15% entre execucoes).
- **Limitacoes**: a tokenizacao CPU cria threads por grupo <=32 chunks e
  paga H2D dos tokens (~1-3 MB em 4 MiB); BCJ ainda usa count/scan/apply
  proprios; o caminho sem filtro ainda copia 4 MiB D2H + copias do core/Python;
  `--motor auto` segue CPU.
- **Build**: `gpurar_cuda.dll` 3.991.552 B.

## Fase 6 - Produto Python: codecs modernos e conteineres no CLI/daemon/GUI Tk

Data: **2026-12-21**.

### O que foi entregue

- **CLI Python `codec` e `container` com `--device/--motor`**
  (`auto`/`cpu`/`cuda`): quando `cuda` e pedido, o wrapper `gpurar.codecs`
  carrega a DLL CUDA (`usar_cuda=True`, filtros/CRC/GPU no wrapper) e o
  resultado reporta `device` (`cpu`/`cuda`) e `motor`
  (`nativo_cpu`/`nativo_cuda`); valor invalido e rejeitado. `ops.op_codec` e
  `ops.op_container` aceitam `device` e validam a opcao.
- **GUI Tk com operacoes de codecs e conteineres**:
  - novas operacoes **Comprimir/Descomprimir (codec)** (payload interno ou
    frame LZ4/Snappy via checkbox `Frame LZ4/Snappy (codec)`) e
    **Comprimir/Descomprimir (conteiner)**;
  - seletor **Formato conteiner/TAR** (`auto`, `tar`, `gzip`, `bzip2`, `xz`,
    `lzma`, `zstd`, `brotli`, `lz4`, `lzfse`, `z`, `zpaq`, `lzh`) e lista de
    algoritmos carregada dinamicamente do catalogo (fallback estatico com
    todos os 31 codecs);
  - `tar`/`untar` da GUI agora propagam `formato`, `nivel` e `limite_mib`;
    `_params_job` envia `acao`, `formato`, `frame`, `algoritmo`, `nivel`,
    `filtro`, `limite_mib` e `device`; `_adicionar`/`_add_job`/`_valores`
    mapeiam operacoes compostas para os comandos `codec`/`container`;
    `_saida_sugerida` sugere extensoes (`.codec`/`.frame`, `.zst`, `.tar.zst`,
    remocao da extensao na descompressao); log mostra codec/contêiner/formato/
    device.
- **Testes**: `tests/test_produto.py` ganhou cobertura de `--device cpu` em
  `codec`/`container`, `--device/--motor cuda` condicional ao device,
  `--device` invalido, propagacao de parametros da GUI para codec/container/
  tar/untar, sugestao de saida, linhas de log e catalogo de operacoes; smoke
  manual da janela Tk (`App(root)`) ok.

### Validacao

- **18 suites Python verdes**, incluindo `test_produto.py`, `test_cli.py`,
  `test_daemon.py` e `test_hardening.py`.
- Sem mudanca de formato `.gpurar` nem de binarios nativos; wheel/release
  regeneradas com o Python atualizado.

## Fase 6 - Desktop Tauri: codecs modernos, conteineres e TAR

Data: **2026-12-21**.

### O que foi entregue

- **Backend Rust (`desktop/src-tauri/src/jobs.rs`)**: `JobSpec` ganhou
  `formato` e `frame`; `montar_args` suporta:
  - `codec_compress` / `codec_decompress`: `gpurar-native codec
    <compress|decompress> entrada -o saida --algoritmo ID --nivel N
    [--filtro F | --frame] [--limite-mib L]`;
  - `container_compress` / `container_decompress`: `gpurar-native container
    <compress|decompress> entrada -o saida --formato FMT [--nivel N |
    --limite-mib L]`;
  - `tar` / `untar`: `gpurar-native tar ... -o saida.tar[.ext] --formato FMT
    --nivel N` e `untar ... -o pasta --formato FMT --limite-mib L`;
  - validacoes de formato (aliases gz/bz2/zst/br/lha etc.), frame so em
    codec, frame sem filtro, codec apenas com algoritmos implementados >= 3.
- **Frontend (`desktop/ui/`)**: modo de adicao ganhou **Criar TAR/Extrair
  TAR**, **Comprimir/Descomprimir codec (payload/frame)** e
  **Comprimir/Descomprimir conteiner**; TAR agrupa arquivos como ZIP;
  seletor **Formato conteiner/TAR** (`auto`, `tar`, `gzip`, `bzip2`, `xz`,
  `lzma`, `zstd`, `brotli`, `lz4`, `lzfse`, `z`, `zpaq`, `lzh`), checkbox
  **Frame LZ4/Snappy**, lista completa de algoritmos (inclui LZFX 9, LZRW
  15, LZP 16, LZVN 25, Huffman 29), deteccao automatica de extensoes
  (`.tar.*`, `.tgz`, `.codec`/`.frame`, conteineres), sugestao de saida por
  operacao/formato/frame, log/historico com formato e motor.
- **Testes**: `jobs.rs` cobre montagem de argumentos e rejeicoes novas; teste
  de integracao executa a CLI nativa local para roundtrip de codec frame
  LZ4, container zstd e tar/untar gzip. `node --check desktop/ui/app.js` ok;
  smoke de IDs do frontend (36 IDs presentes no HTML) ok.

### Validacao

- `cargo test --release --manifest-path desktop/src-tauri/Cargo.toml`: **3
  testes ok**.
- **18 suites Python verdes**; release local regenerada com desktop Tauri
  atualizado (exe + UI embutida + gpurar_cuda.dll 3.991.552 B).

## Fase 6 - Assinatura Authenticode e instaladores Windows

Data: **2026-12-21**.

### O que foi entregue

- **Release Windows completa com instaladores** (`tools/gerar_release.ps1`
  sem `-PularTauri`/`-PularInno`):
  - Tauri NSIS (`npx --yes @tauri-apps/cli@2.13.1 build --bundles nsis,msi`,
    usando NSIS 3.13/WixTools 3.14 locais): `gpu-rar_0.2.0_x64-setup.exe`
    (2,57 MB) e `gpu-rar_0.2.0_x64_en-US.msi` (4,27 MB);
  - Inno Setup 7.1.1 (`tools/compilar_instalador.ps1 -Tipo desktop`):
    `gpurar-desktop-setup-0.2.0.exe` (4,38 MB);
  - alem de wheel, ZIPs desktop/CLI nativa, CHANGELOG.md e SHA256SUMS.txt.
- **Pipeline Authenticode validado ponta a ponta** com
  `tools/testar_assinatura.ps1` em copias de **4 tipos de artefato**:
  instalador NSIS, MSI (WiX), instalador Inno Setup e `gpurar-desktop.exe`.
  O teste gera certificado self-signed temporario em `CurrentUser\My`,
  exporta PFX, define `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD`,
  chama `tools/assinar_windows.ps1` (signtool do Windows SDK, SHA256 +
  timestamp DigiCert), verifica `Get-AuthenticodeSignature` e remove o
  certificado. Resultado: `SignerCertificate`/Subject/Thumbprint conferem;
  `Status=UnknownError` e esperado por ser self-signed fora da raiz confiavel.
- **Assinatura real**: a release local atual permanece **sem assinatura**
  porque nao ha certificado de CA no ambiente; basta definir
  `WINDOWS_CERT_PFX_BASE64` + `WINDOWS_CERT_PASSWORD` (PFX de code signing)
  no ambiente e rodar `tools/gerar_release.ps1` para `tools/assinar_windows.ps1`
  assinar todos os `.exe`/`.msi` da pasta de saida. Para confianca SmartScreen
  e necessario certificado OV/EV emitido por CA confiavel (nao incluido no
  repositorio).
- **Validacao**: `testar_assinatura.ps1` ok nos 4 artefatos; `test_hardening.py`
  ok com a release completa (8 arquivos na pasta de release); 18 suites
  Python verdes; `cargo test --release` 3 ok.
- **Limitacoes**: instaladores gerados sem assinatura de CA; MSI/NSIS/Inno
  nao foram instalados silenciosamente nesta rodada (apenas compilados com
  sucesso/verificacao do empacotador); portatil Python (`-ComPortatil`) nao
  foi regenerado.

## Fase 6 - CAB (MS-CAB) leitura NONE/MSZIP

Data: **2026-12-21**.

- **Implementado**: `gpurar/cab.py` (parser CAB + CFDATA) com suporte a
  `tcompTYPE_NONE` e `tcompTYPE_MSZIP` (CK + Deflate raw por bloco, saída
  limitada a 32768 bytes/bloco); rejeição explícita de Quantum, LZX e
  multi-volume (`prev/next`). Valida MSCF, versão, `cbCabinet`, offsets,
  reserve header/folder/data, nomes seguros (sem `..`/absoluto/drive) e limite
  total (`--limite-mib`). `ops.op_uncab`, CLI Python `uncab`, CLI Rust `uncab`,
  GUI Tk "Extrair CAB", desktop Tauri operação `uncab`.
- **Testes**: `tests/test_cab.py` (NONE/MSZIP, reserve, erros de assinatura/
  versão/LZX/Quantum/multi-volume/truncado/limite/traversal, `ops.op_uncab`,
  CLI Python/Rust JSON). 18 suítes anteriores + `test_cab.py` verdes.
- **Limitações**: sem Quantum/LZX (Faixa B/C), sem multi-volume, sem escrita
  de CAB, sem verificação de checksum CFDATA.

## Fase 6 - 7z (leitor faseado) e neural VER6

Data: **2026-12-23**.

### 7z

- **Implementado**: `native/un7z.c` sobre o LZMA SDK 24.09 (public domain,
  vendorizado em `native/third_party/lzma`), com export no core
  (`gpurar_core_7z_listar`/`gpurar_core_7z_extrair`), wrapper
  `gpurar/sevenzip.py` (prefere o core, fallback para `un7z.exe`),
  `ops.op_un7z`, CLI Python `un7z`, CLI Rust `un7z`, GUI Tk e desktop.
- **Codecs validados por fixture real**: Copy, LZMA, LZMA2, BCJ, BCJ2,
  Delta e PPMd7 (`Z7_PPMD_SUPPORT`). Solido (bloco unico com 3 arquivos)
  tambem validado.
- **Seguranca**: rejeita caminhos inseguros (`..`, absoluto, drive),
  aplica `--limite-mib`, e rejeita 7z com codec desconhecido com erro claro.
- **AES-256 (fatia)**: suporte a senha para 7z com dados criptografados
  (AES-256-CBC + KDF SHA-256, via `SzSetPassword`/`7zAes.c`); funciona para
  extração/listagem quando o cabeçalho não está criptografado (`-mhe-`).
  Cabeçalho criptografado (`-mhe=on`) ainda falha na abertura.
- **Testes**: `tests/test_7z.py` (listagem, extracao, limite, criptografado,
  core DLL direto, CLI Python/Rust e fixtures PPMd/solido/BCJ/BCJ2/Delta).
- **Limitacoes**: AES apenas com cabeçalho não criptografado (`-mhe=on` pendente),
  sem multi-volume, sem escrita de 7z.

### Neural (NEUR1, VER6)

Configuracao default (`ctx=16`, `hidden=64`, `lr=0.01`, schedule 1.0->0.7,
seed 42), 2 KB / 1 KB:

| caso | mix=False | mix=True (default) |
|---|---:|---:|
| texto repetitivo | 14,89x | **17,68x** |
| log repetitivo | 9,06x | **12,19x** |
| codigo | 4,09x | **5,26x** |
| JSON | 12,86x | **15,41x** |
| binario 1 KB | 1,10x | **3,16x** |

zlib -9 segue muito melhor em custo total (ex.: ~33x no texto, instantaneo).

**Variantes** (`--variante`, mix=True; medido em 2 KB / 1 KB):

| variante | ctx/hidden | melhor caso |
|---|---|---|
| equilibrado (default) | 16/64 | geral |
| texto | 64/128 | texto 18,33x |
| log | 32/64 | log 13,30x, JSON 15,55x |
| rapido | 8/32 | binario 3,35x, log 13,30x |

Nenhuma variante domina todas as categorias: `texto` cai para 9,57x em log,
por exemplo. Experimentos que nao ganharam (revertidos): lr 0,02/0,005,
schedule 1.0->0.5, 2 passos/byte, betas Adam 0,999, especialista ordem-4 e
calibracao SSE por temperatura (a APM por acuracia ganhou).


## Fase 6 - bzip2 GPU (opção C, BWT CUDA)

Data: **2026-12-23**.

Implementação mínima da opção C de `docs/decision-cuda-codecs.md`: o
`blocksort.c` vendorizado (bzip2 1.0.8) ganhou hook opcional
`GPURAR_BZIP2_GPU`; quando ativo, o SA cíclico (BWT) é calculado na GPU e o
restante do pipeline (MTF/RLE/Huffman/CRC/header) permanece no código vendor.
O stream gerado é bzip2 padrão (`bz2.decompress` valida).

- CUDA: `native/gpurar_cuda.cu` (`bz2_bwt_sort_gpu`/`gpurar_bz2_gpu_bwt_hook`),
  prefix-doubling + CUB `DeviceRadixSort::SortPairs`/`DeviceScan::InclusiveSum`;
  fallback CPU para `n < 256 KB`, bloco constante ou ausência de device.
- Build: hook habilitado só em `gpurar_cuda.dll`; `gpurar_core.dll` segue CPU.
- Validação: `tests/test_codecs_alto.py` cobre roundtrip vs `bz2`, CPU==GPU,
  blocos >900 KB, periódico, zeros, aleatório, <256 KB, níveis 1..9,
  truncamento/corrupção/`max_out`/`--limite-mib`.

Benchmark A/B (`tools/bench_bzip2_gpu.py`, Ryzen 7 5700X + RTX 3060, nível 9,
mediana, warmup):

| caso | 100 KB | 1 MB | 8 MB |
|---|---:|---:|---:|
| texto | 1,01x | 4,69x | 7,02x |
| log | 1,00x | 4,01x | 3,73x |
| json | 1,00x | 3,24x | 2,74x |
| código | 1,00x | 4,44x | 7,05x |
| aleatório | 1,00x | 1,21x | 1,09x |

Leitura: ganho forte para blocos grandes/compressíveis (critério >1,2x atendido
no caso-alvo). Blocos <256 KB caem no CPU (sem regressão); aleatório grande
fica ~neutro.
