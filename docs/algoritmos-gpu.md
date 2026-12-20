# Compressão e descompressão de arquivos em GPU — levantamento de algoritmos

Projeto **gpu-rar** · alvo inicial: RTX 3060 (Ampere, sm_86, 12 GB) · 2026

---

## 1. Por que GPU?

A GPU tem muito mais largura de banda de memória (~360 GB/s na RTX 3060 contra
~50 GB/s de uma CPU DDR4 dual-channel típica) e milhares de threads. Isso
favorece algoritmos de **throughput** e **paralelismo de dados**. Porém,
compressão é cheia de **dependências sequenciais** (um símbolo depende do
anterior), o que é o oposto do que a GPU gosta. O levantamento abaixo mapeia,
para cada família de algoritmos, o que já paraleliza bem e o que ainda é
pesquisa.

Regra prática: a GPU vence quando há (a) muitos dados independentes
(blocos/chunks), (b) operações de `map`/`scan`/`sort`/`gather`, e
(c) transferência amortizada. Ela perde quando o passo é estritamente serial
(decodificação Huffman clássica, estado rANS único) ou quando o volume é
pequeno (overhead de launch + PCIe domina).

## 2. Taxonomia dos algoritmos

| Família | Exemplos | Ideia central |
|---|---|---|
| Dicionário (LZ) | LZ77/LZSS, LZ4, Snappy, Deflate, zstd, Brotli, LZMA | substituir repetições por referências (offset, comprimento) |
| Transformada de bloco | BWT (bzip2) | reordenar para agrupar símbolos iguais |
| Entropia | Huffman, rANS/tANS, aritmética | codificar símbolos de acordo com frequência |
| Filtros numéricos | delta, zigzag, frame-of-reference, bit-packing, bitshuffle, byte-transpose, XOR (Gorilla), FPC | remover redundância estrutural antes da entropia |
| Leve / fixo | RLE, dicionário estático, VLE | esquemas simples e rápidos |
| Modelagem | PPM, context mixing | prever o próximo símbolo |
| Com perda (científico) | SZ, ZFP, cuSZ | fora do escopo (queremos sem perdas) |

Pipelines reais combinam famílias: **zstd** = LZ77 + Huffman + FSE/ANS;
**bzip2** = BWT + MTF + RLE + Huffman; **gzip** = LZ77 + Huffman.

## 3. Mapeabilidade para GPU por etapa

### 3.1 Família LZ (LZ4/Snappy/Deflate/zstd)

O casamento de strings é **auto-referente** (a janela deslizante depende das
posições anteriores), o que serializa o compressor. Estratégias usadas:

- **Blocos independentes** (chunking): divide a entrada em blocos de
  64 KiB–1 MiB, cada um comprimido em paralelo por um bloco da GPU. Perde um
  pouco de razão de compressão, ganha escala. É o que `nvCOMP` faz.
- **Duas passadas**: hash de k-mers em paralelo → match especulativo →
  serialização/prefix-sum dos tokens.
- **Decodificação**: cada token é independente se o destino for calculado por
  prefix-sum (offsets de saída); cópias de match são coalescíveis.

Implementações: `nvCOMP` (LZ4, Snappy, GDeflate, Deflate, Gzip, Zstd),
CULZSS (Ozsoy et al.), LZSS paralelo. A descompressão é normalmente mais
rápida que a compressão na GPU.

### 3.2 BWT (bzip2)

- **Suffix array**: problema clássico de GPU (radix sort / prefix doubling /
  SA-IS paralelo). Muito paralelizável. Libs: libcubwt, CUDPP, cuda_bzip2.
- **MTF**: serial na forma clássica, mas existe MTF paralelo baseado em scan
  (Patel et al., InPar'12). O **MTF inverso** (o gargalo do bzip2) foi
  paralelizado por Weißenberger & Schmidt (ICPP'24): cada bloco de ranks
  define uma permutação de posições da lista; um scan de permutações
  (Hillis-Steele) propaga o estado entre blocos e os símbolos saem por
  gather. É a base da `mtf_decode` paralela deste protótipo.
- **BWT inverso**: o mapeamento LF é serial por natureza; alternativas são
  list-ranking/pointer-jumping em O(log n) passos (usado neste protótipo),
  decodificação especulativa por chunks, ou inversão por composição de
  permutações.

Referências: Patel et al. 2012 (CUDPP compress, 2,78× mais lento que bzip2 na
época), Deshpande & Narayanan 2015 (2,9× de speedup com sort GPU), bzip2-cuda,
Weißenberger & Schmidt 2024 (iBWT + iMTF paralelos, bzip2 100% em GPU,
código em github.com/weissenberger/bzip2gpu).

### 3.3 Codificação de entropia

| Codificador | Encode GPU | Decode GPU | Observações |
|---|---|---|---|
| Huffman | fácil (tabela + prefix-sum dos bits) | difícil (dependência serial) | decodificadores massivamente paralelos: gpuhd (Weißenberger & Schmidt, ICPP'18), gap arrays (ICPP'20), otimizações para cuSZ (IPDPS'22) |
| rANS | intercalar N estados (N-way) | intercalar N estados | é o padrão de fato; nvCOMP ANS/gANS |
| tANS | tabela de estados | tabela de estados | decodificação com lookup em paralelo |
| Aritmética | difícil | difícil | raramente portada |

A técnica central é **intercalar estados independentes** (ex.: 4–32 lanes) e
processar cada lane numa thread.

### 3.4 Filtros numéricos (científico, séries temporais, colunas)

Extremamente GPU-friendly: são `map`, `scan` e permutações de memória.

- delta + zigzag, frame-of-reference, bit-packing (for/bitpack), bitshuffle
  (transpose de bits), byte-transpose (shuffle), XOR com valor anterior
  (Gorilla), dicionário (Cascaded).
- nvCOMP: **Bitcomp** (floats científicos), **Cascaded** (colunar/analytics).
- Literatura: ASPLOS'25 (Hönig et al.) reporta >500 GB/s no RTX 4090 em
  compressão de floats científicos mantendo boa razão.

### 3.5 Leves / VLE / RLE

- **RLE**: trivialmente paralelo (detecção de fronteiras + prefix-sum);
  decodificação com `repeat_interleave`/scatter.
- **VLE/Huffman encode**: PAVLE (Balevic et al., 2008) reporta 35–50× sobre
  Huffman serial.

## 4. Bibliotecas e stacks

| Ferramenta | O que oferece | Licença |
|---|---|---|
| **nvCOMP** (NVIDIA) | LZ4, Snappy, GDeflate, Deflate, Gzip, Zstd, ANS, Bitcomp, Cascaded; API C/C++ e Python; Decompression Engine (DE) em Blackwell | proprietária, uso gratuito |
| **CUDALibrarySamples** | benchmarks oficiais de nvCOMP | BSD-3 |
| **libcubwt** | BWT/suffix array em CUDA | MIT |
| **bzip2-cuda / cuda_bzip2 / gpuhd** | BWT, Huffman decode | GPL/open |
| **CUDPP** (histórico) | scan/sort e compressão BWT | BSD |
| **cuSZ** | compressão científico com perda | BSD |
| **PyTorch / CuPy** | primitivas (sort, cumsum, gather, scatter, repeat_interleave) para construir algoritmos | BSD/Apache |

No Windows, `nvCOMP` e `libcubwt` exigem CUDA Toolkit + MSVC. O caminho mais
rápido para um protótipo é usar primitivas vetorizadas de um framework
(PyTorch), que foi a escolha deste projeto.

## 5. Desafios arquiteturais

1. **Sequencialidade** na decodificação (LZ, Huffman, rANS) → intercalar
   estados, decodificar por blocos, list-ranking.
2. **Razão × throughput**: quanto mais modelagem (contexto adaptativo), menos
   paralelo.
3. **Overhead de lançamento** de kernel (~5–10 µs): muitos kernels pequenos
   matam o ganho; busque fusão de kernels.
4. **Transferência PCIe** (H2D/D2H ~10–25 GB/s efetivos): compense com
   pinned memory, streams e pipeline sobreposto; meça o tempo total.
5. **Divergência de warp** e acessos não coalescidos na descompressão.
6. **Tamanho do bloco** (trade-off razão × paralelismo × ocupação).
7. **Formato**: buckets de bits em memória (int64 vs int32), alinhamento.

## 6. Resultados reportados (ordem de grandeza)

| Caso | Resultado reportado |
|---|---|
| nvCOMP LZ4 (A100, exemplo oficial) | 90 GB/s compressão · 313 GB/s descompressão |
| Decompression Engine (Blackwell) | até 600 GB/s descompressão |
| Huffman decode GPU (gpuhd, TITAN V) | ~10× o decoder Huffman do zstd na CPU |
| BWT GPU (Patel 2012 / Deshpande 2015) | 2,78× mais lento que bzip2 → 2,9× mais rápido |
| iBWT + iMTF paralelos (ICPP'24, A100) | até 2400 MB/s combinados; bzip2 > 11,6 GB/s em H100 |
| Floats científicos GPU (ASPLOS'25, RTX 4090) | >500 GB/s |
| Filtros numéricos (bitpack/shuffle) | limitados pela banda da memória (~centenas de GB/s) |

Atenção: números dependem de dataset, tamanho de bloco, versão e se as
transferências H2D/D2H estão incluídas.

## 7. Estratégia recomendada para o gpu-rar

1. **Curto prazo (este protótipo)**: construir as etapas que mapeiam bem em
   primitivas paralelas (RLE, bit-packing, delta+zigzag, byte-shuffle, BWT com
   suffix array por doubling e BWT inverso por list-ranking, MTF por blocos
   com inversa paralela por scan de permutações, Huffman com encode/decode
   paralelos via gap array, rANS intercalado e LZ77 com matching paralelo) e
   medir CPU × GPU no mesmo código, com baselines nativas da CPU (zlib, brotli,
   zstd, lz4).
2. **Médio prazo**: pipeline híbrido `filtro numérico → RLE → ANS` na GPU;
   LZ por blocos; overlap de transferências com streams.
3. **Longo prazo**: kernels CUDA nativos (nvcc) ou integrar `nvCOMP` quando o
   toolkit estiver instalado; formato de arquivo próprio com header + chunks.

## 8. Referências

- NVIDIA, *nvCOMP documentation* (architecture, algorithm selection, Python API), 2026.
- NVIDIA, *Speeding Up Data Decompression with nvCOMP and the Blackwell Decompression Engine*, 2025.
- Patel, Zhang, Mak, Davidson, Owens, *Parallel lossless data compression on the GPU*, InPar 2012.
- Deshpande, Narayanan, *Fast Burrows Wheeler Compression Using All-Cores*, IPDPSW 2015.
- Weißenberger, Schmidt, *Massively Parallel Huffman Decoding on GPUs*, ICPP 2018.
- Weißenberger, Schmidt, *Massively Parallel Inverse Block-sorting Transforms for bzip2 Decompression on GPUs*, ICPP 2024 (github.com/weissenberger/bzip2gpu).
- Funasaka, Nakano, Ito, *Light loss-less data compression with GPU implementation*, ICA3PP 2016.
- Balevic et al., *Parallel variable-length encoding on GPGPUs* (PAVLE), 2008/2010.
- Ozsoy et al., *CULZSS: LZSS lossless data compression on CUDA*, 2012.
- Hönig et al., *Efficient Lossless Compression of Scientific Floating-Point Data on CPUs and GPUs*, ASPLOS 2025.
- Dingwentao, *GPU-lossless-compression* (survey de implementações), GitHub.
