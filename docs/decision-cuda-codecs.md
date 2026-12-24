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
