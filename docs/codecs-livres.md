# Codecs livres e de patentes expiradas — plano de inclusão (Fase 6)

Plano para incorporar ao gpu-rar **todos os algoritmos de compressão sem perdas
não proprietários ou com patentes expiradas**, complementando o levantamento
técnico/de GPU em `docs/algoritmos-gpu.md`, mantendo o compromisso do projeto
com:

- núcleo nativo em C++/CUDA sem dependência de Python/torch no caminho quente;
- `.gpurar` alg1/alg2 **byte-idênticos** ao estado atual e compatíveis com
  arquivos já gerados;
- saídas validadas por decodificadores de referência (zlib, bzip2, xz, zstd,
  lz4, brotli, etc.) quando o formato for padronizado;
- limites anti-bomba, fuzz/ASan e fallback CPU em todo decoder novo;
- nenhuma licença GPL/AGPL copiada para o núcleo ou para os binários
  distribuídos;
- documentação fiel de status legal, licenças e limitações.

> **Aviso**: este documento é um levantamento técnico de licenças e patentes em
> fontes públicas (snapshot de **2026-12-20**), não é parecer jurídico. Antes de
> uma distribuição comercial, revisar a matriz da seção 4 com assessoria legal,
> principalmente os itens da Faixa B (seção 4.2).

## 0. Status de execução

Decisões tomadas em **2026-12-20**: iniciar pela **Onda 0**; estratégia
**híbrida** (próprio nos codecs simples/GPU + referência permissiva vendorizada
nos complexos); escopo **somente Faixa A** por enquanto (LZO clean-room e
decoders LZX/MS-XCA ficam fora; contêineres legados só serão reavaliados na
Onda 4).

**Onda 0 — concluída** (`tests/test_codecs.py`, 12ª suíte):

- `native/gpurar_codec_api.h` (IDs 0–31, filtros, struct `gpurar_codec_info` e
  layout do mini-header de 16 bytes) e registro/catálogo com 31 entradas
  (implementados na Onda 0: IDs 1, 2, 12, 13, 14, 15, 16, 29, 30; após a
  Onda 1: também 3..10; demais planejados/fora do escopo).
- Mini-header `versao/codec_id/nivel/filtro/flags/reservado/tamanho_original`
  aplicado aos codecs novos; alg1/alg2 seguem sem mini-header e byte-idênticos.
- Codecs próprios implementados em `native/gpurar_codecs_impl.h` (incluído no
  core e no CUDA): **12 rle** (PackBits), **13 lzss** (janela 4 KiB, match
  3–18), **14 lzw** (9–16 bits MSB, clear=256/end=257), **15 lzrw**
  (LZRW1-like), **16 lzp** (hash 4 bytes/64K, min match 8), **29 huffman**
  (canônico estático por bytes) e **30 deflate** (RFC 1951 raw, reutilizando
  `deflate_compress_cpp`/`deflate_decompress_cpp`). O codificador
  aritmético/range clássico e o módulo separado `gpurar_codecs` (para bibliotecas
  vendorizadas das ondas seguintes) ficam para as Ondas 2–3; nesta onda os
  codecs pequenos entram no próprio `gpurar_core`/`gpurar_cuda`.
- Filtros reversíveis **delta**, **bcj_x86** (variante própria com skip de 5
  bytes) e **shuffle4** aplicados antes/depois do codec e registrados no
  mini-header.
- API C: `codec_total`, `codec_info_por_indice`, `codec_info_por_id`,
  `codec_id_por_nome`, `codec_comprimir`, `codec_descomprimir` e
  `gpurar_compress_ex_progresso` (nível/filtro), exportadas no core e no CUDA.
- CLI Rust: `gpurar-native codecs [--json]`, `compress --algoritmo <nome|id>`,
  `--nivel`, `--filtro none|delta|bcj|shuffle`; `.gpurar` antigo continua
  decodificando igual e `alg1/alg2` continuam funcionando; codecs novos usam
  CPU (com `gpurar_cuda` presente, `--motor cuda` cai para CPU).
- Harness de referência em `tests/test_codecs.py`: encoders/decoders Python
  puros para RLE PackBits, LZSS, LZW, LZRW, LZP, Huffman, filtros e zlib raw
  Deflate, validando **nos dois sentidos** (core ↔ referência), truncamentos,
  `max_out`, CLI, JSON, progresso em vários chunks e erros esperados.
- Fuzz/ASan: `native/fuzz_target.cpp` agora sintetiza mini-header e exercita os
  7 corpos de codec (com teto 4096 B), incluindo sementes válidas mutadas no
  modo standalone; `tools/build_fuzz_asan.ps1` validado sem erros.
- `THIRD_PARTY_NOTICES.md` criado (nenhum código de terceiros vendorizado nesta
  onda); CI ganhou `tests/test_codecs.py` em `ci.yml` e `cuda.yml`.

**Onda 1 — concluída (CPU/frames + GPU em lote funcional para `.gpurar`) em
2026-12-21** (`tests/test_codecs_lz.py`, 13ª suíte; GPU em lote de
LZ4/Snappy/LZF/LZFX implementada em `gpurar_cuda`, funcional mas ainda mais
lenta que o CPU nesta máquina — `--motor auto` mantém CPU e `--motor cuda`
força):

- Implementados em `native/gpurar_codecs_lz_impl.h` (incluído no core/CUDA):
  **3 lz4** (block raw padrão + níveis 0/1 fast e 2..12 hash-chain HC),
  **4 snappy** (raw block padrão), **5 lzf** (stream liblzf padrão),
  **6 fastlz** (stream padrão níveis 1/2, incluindo distância far do nível 2),
  **7 lzav** (`native/third_party/lzav.h` v7.2 vendorizado, MIT, mref=5/formato
  4), **8 lzjb** (mapa de 8 tokens, janela 1023, implementação própria),
  **9 lzfx** (alias com streams 100% compatíveis com LZF, como na referência) e
  **10 lizard** (Lizard/LZ5 níveis 10..19 com codewords LZ4 no formato de 5
  streams de blocos de 128 KiB).
- **Frames padrão** via API C `gpurar_core_codec_frame_comprimir/
  descomprimir` e CLI `gpurar-native codec <compress|decompress> ... --frame`:
  **LZ4 frame** (magic 0x184D2204, FLG 0x6C, BD 0x40/blocos 64 KiB
  independentes, content size 8 B, header checksum xxh32>>8, endmark 0,
  content checksum xxh32; decoder aceita também B.Indep=0 e frames
  concatenados; frame legacy obsoleto não implementado) e **Snappy framing**
  (stream identifier `sNaPpY`, chunks 0x00 comprimido/0x01 uncompressed com
  CRC32C mascarado em LE32, padding/skippable, chunks reservados rejeitados).
- **CLI**: `gpurar-native codec` para payload interno/frames; `codecs` e
  `--algoritmo` refletem a Onda 1; `--nivel` com validação por codec (LZ4
  0..12, FastLZ 1..2, Lizard 10..19; 0 = default) e `--frame` restrito a
  LZ4/Snappy. `.gpurar` aceita todos os IDs 3..10 com filtros delta/bcj/
  shuffle, `--progresso` e `--limite-mib`; alg1/alg2 preservados.
- **Testes**: referências Python puras para LZ4 block/frame (xxhash32),
  Snappy raw/framing (CRC32C), LZF/LZFX, FastLZ 1/2 (incluindo far), LZJB e
  Lizard 10..19, com validação nos dois sentidos, filtros, níveis,
  truncamentos e `max_out`; validação local adicional contra lz4/python-snappy
  e DLLs de referência de liblzf, FastLZ e Lizard. LZAV validado por
  roundtrip/limites/filtros usando o próprio header vendorizado.
- **Limitações assumidas**: a GPU em lote de LZ4/Snappy/LZF/LZFX está
  implementada e testada (matching LZ77 CUDA por chunk + montagem do stream no
  host; descompressão paralela por posição com parser de tokens + pointer
  jumping O(log N) e parada adaptativa), mas ainda é **mais lenta
  que o CPU** nesta máquina (ver `docs/resultados.md`); `--motor auto` mantém
  CPU para esses codecs e `--motor cuda` força a GPU (o stream GPU é válido no
  formato, porém não é byte-idêntico ao CPU e usa max_len=258 no matching).
  Lizard níveis 20..29 (LIZv1) e 30..49 (Huffman) não incluídos; LZ4 legacy
  frame não incluído; `nivel` 0 é default nos codecs com faixa de níveis;
  Python CLI/daemon/GUI ainda não expõem `--algoritmo` dos codecs novos
  (Onda 5).

**Onda 2 - concluída em 2026-12-21 (Zstd, LZFSE, LZVN, Density + complemento
LZHAM e Lizard 20..49)** (`tests/test_codecs_modern.py`, 14ª suíte):

- Vendorizados sob licenças permissivas em `native/third_party/` e
  incluídos no core/CUDA: **Zstd v1.5.7** (`zstd/zstd.c`, `zstd.h`,
  `zstd_errors.h`, `LICENSE` BSD-3-Clause e `PATENTS` preservados; arquivo
  único amalgamado com include local ajustado), **LZFSE/LZVN** da Apple
  (`lzfse/` fontes C sem alterações + `gpurar_lzvn_decode.c` próprio para
  expor `lzvn_decode_buffer` com validação de EOS/consumo; `LICENSE`
  BSD-3-Clause), **Density 0.14.2** (`density/` fontes C de
  Chameleon/Cheetah/Lion + `LICENSE.md` BSD-3-Clause), **Lizard 2.2.0**
  (`lizard/` fontes `lib/` + `entropy/` C, BSD-2-Clause; níveis 20..49 =
  LIZv1/Huffman vendorizados, 10..19 próprios preservados) e **LZHAM 1.0.1**
  (`lzham/` domínio público, núcleo `lzhamcomp`/`lzhamdecomp`/`lzhamlib`
  compilado em modo ANSI `LZHAM_ANSI_CPLUSPLUS=1` sem threads internos).
- Codecs/registro em `native/gpurar_codecs_modern_impl.h`: **17 zstd**
  (frame RFC 8878 padrão; níveis 1..19, 0=3; `compressBound`,
  `ZSTD_compress`, `ZSTD_decompress`, validação de frame/truncamento e
  `findFrameCompressedSize`), **24 lzfse** (bloco/formato padrão, exige
  EOS `bvx$`), **25 lzvn** (stream raw padrão, EOS `0x06`), **27 density**
  (níveis 1=Chameleon, 2=Cheetah, 3=Lion; 0=Cheetah), **26 lzham** (stream
  raw LZHAM com adler32; níveis 1..5 = FASTEST..UBER, 0=3; dicionário 1 MiB
  e `table_update_rate=0` fixos) e **10 lizard** ampliado para níveis 10..49
  (10..19 próprios/LZ4; 20..49 LIZv1/Huffman vendorizados; 0=17). Mini-header
  de 16 B, filtros delta/bcj/shuffle e API C existentes valem para todos;
  CPU-only nesta onda (`gpu=0`, para IDs 17/24/25/26/27 e 10; o LZVN 25
  recebeu GPU em lote na Onda CUDA moderna 1, 2026-12-21).
- Correções/robustez no wrapper Density: validação do cabeçalho do corpo
  (a versão 0.14.2 faz `free(context)` nulo com header curto/algoritmo
  inválido), margem de 4 KiB na saída (o caminho lento do decoder não
  limita escritas de 4 bytes — achado com ASan) e **verificação de
  roundtrip na compressão** com fallback Lion→Cheetah→Chameleon (o Lion do
  vendor 0.14.2 não reconstruía o próprio stream em certos blocos
  grandes/mistos; o cabeçalho do corpo registra o algoritmo efetivo,
  mantendo o nível solicitado no mini-header). Zstd também rejeita dados
  extras após o frame e LZFSE/LZVN rejeitam truncamentos/EOS ausente. O
  wrapper LZHAM valida ainda bytes consumidos e o adler32 embutido
  (`OUTPUT_UNBUFFERED|COMPUTE_ADLER32`), rejeitando truncamentos e bytes
  extras; o wrapper Lizard 20..49 valida nível (10..49), tamanho exato e
  `expected==0` (stream só com o byte de nível).
- **Testes** (`tests/test_codecs_modern.py`, 14ª suíte): registro/API C
  (IDs 17/24/25/26/27 implementados e lizard 10..49; demais pendentes),
  roundtrip/formato em vazio, 1 B, 8 B, repetitivo, texto, estruturado,
  aleatório e BCJ; níveis (Zstd 0/1/3/19 e rejeição de 20/23; LZHAM
  0/1/2/3/4/5 e rejeição de 6/99; Density 0/1/2/3 e rejeição de 4/99;
  LZFSE/LZVN sem níveis), filtros delta/bcj/shuffle em todos, `max_out`
  menor, 9 truncamentos por codec, corrupções estruturais (header curto e
  algoritmo inválido do Density, LZFSE sem EOS, LZVN vazio, LZHAM truncado
  ou com byte extra, Lizard com nível inválido, byte extra no Zstd) e
  regressão do fallback Lion→Cheetah em bloco misto de 1 MiB; seção Lizard
  20..49 (níveis 20/25/29/30/35/49 em todas as amostras, truncamentos,
  `max_out`, filtros e rejeição de níveis 9/50/99); interoperabilidade Zstd
  nos dois sentidos com o pacote Python `zstandard` quando instalado
  (localmente presente; CI usa validação estrutural/roundtrip) e formato
  LZFSE/LZVN verificado por magics/EOS; CLI Rust `.gpurar` para os 6 codecs
  (nível 19/0/0/3/3/35), `codec` payload com filtro, `--json`, progresso/
  chunk 0.02 e erros esperados.
- **Benchmark** (4 MiB misto, CLI `gpurar-native`, CPU, chunk 1 MiB,
  mediana de 7, Ryzen 7 5700X; números completos em `docs/resultados.md`):
  Zstd nível 1 202,7/173,1 MiB/s (razão 13,58×), nível 3 191,5/173,6
  (13,58×), nível 19 68,7/175,0 (13,58×), LZFSE 107,5/170,1 (13,34×),
  LZVN 102,4/173,1 (12,33×), Density Chameleon 151,3/165,8 (1,77×),
  Cheetah 162,5/160,8 (6,84×), Lion 125,9/142,8 (9,10×, com fallback
  Cheetah em 1 dos 4 chunks e verificação de roundtrip incluída no tempo);
  complemento no mesmo dataset: LZHAM níveis 1/3/5 11,8/161,1, 11,5/159,0 e
  11,5/160,1 MiB/s (13,46×; compressão lenta single-thread, descompressão
  rápida), Lizard nv17 186,1/154,6 (13,33×), nv20 208,3/178,7 (13,55×),
  nv29 82,1/179,9 (13,55×), nv30 209,6/177,4 (13,52×), nv35 130,1/178,9
  (13,55×) e nv49 85,2/179,7 (13,54×).
- **Limitações assumidas da Onda 2**: todos os codecs modernos são CPU-only
  (sem kernels CUDA novos; Zstd/LZFSE vendorizados já trazem FSE/ANS
  internos, sem primitivas FSE/tANS/rANS próprias novas nesta rodada); o
  LZHAM foi compilado no modo ANSI single-thread (`LZHAM_ANSI_CPLUSPLUS=1`)
  para portabilidade determinística, então a compressão é lenta (~11-12
  MiB/s no benchmark) enquanto a descompressão fica em ~159-161 MiB/s; o
  dicionário (1 MiB) e `table_update_rate` são fixos no formato do codec
  (não expostos por `--nivel`); a compressão do Density inclui verificação
  de roundtrip (~20-40% mais lenta) em troca de nunca gravar chunk inválido;
  Lizard 20..49 usa o vendor (sem implementação própria) e 10..19 mantém a
  implementação própria; Python CLI/daemon/GUI ainda não expõem os codecs
  novos (Onda 5); release local `dist/release/v0.2.0/` não regenerada.

**Onda 3 - concluída em 2026-12-21 (Brotli, LZMA, LZMA2/xz, bzip2, PPMd e
ZPAQ)** (`tests/test_codecs_alto.py`, 15ª suíte):

- Vendorizados sob licenças permissivas/domínio público em
  `native/third_party/` e incluídos no core/CUDA: **Brotli 1.1.0** (`brotli/`,
  MIT; `c/common`, `c/dec`, `c/enc` + `c/include`), **LZMA SDK/7-Zip 24.09**
  (`lzma/`, domínio público; fontes C de LZMA, LZMA2, PPMd var.I/Ppmd8,
  CRC32/CRC64/SHA256 e CpuArch, compilados com `Z7_ST` single-thread),
  **bzip2 1.0.8** (`bzip2/`, BSD-like; `huffman.c` renomeado `bz_huffman.c`
  só para evitar colisão de `.obj` com Brotli no build em lote) e **libzpaq
  7.15** (`zpaq/`, Unlicense/domínio público + divsufsort MIT; compilado com
  `NOJIT`).
- Codecs/registro em `native/gpurar_codecs_alto_impl.h`: **18 brotli**
  (RFC 7932, janela lgwin=22, modo genérico; níveis 1..11, 0=6), **19 lzma**
  (LZMA-alone com header padrão de 13 B; níveis 1..9, 0=6; dicionário
  limitado pelo tamanho da entrada/64 MiB), **20 lzma2** (LZMA2 do SDK em
  container `.xz` próprio de 1 bloco por chunk, CRC64 na codificação; níveis
  1..9, 0=6), **21 bzip2** (stream `BZh` padrão; níveis 1..9, 0=9), **22 ppmd**
  (PPMd var.I/Ppmd8, método RESTART; níveis 1..5 mapeando ordem 4/6/8/12/16 e
  memória 4/8/16/32/64 MiB, 0=3; header interno próprio de 3 B
  versão/ordem/memória) e **23 zpaq** (bloco ZPAQ nível 2 via
  `compressBlock`/`Decompresser`; níveis 1..5, 0=3). Mini-header de 16 B,
  filtros delta/bcj/shuffle e API C existentes valem para todos; CPU-only
  nesta onda (`gpu=0`, IDs 18..23), exceto o BWT do bzip2 que ganhou hook CUDA opcional em 2026-12-23 (ver `docs/decision-cuda-codecs.md`; `gpu=1` no registro).
- Robustez/limites: Brotli usa decoder em streaming e exige `avail_in==0`/
  tamanho exato (rejeita truncamentos e bytes extras); bzip2 usa API
  streaming (`BZ_STREAM_END`, `avail_in==0`, sentinela de 1 B); LZMA valida
  propriedades, dicionário (4 KiB..64 MiB), tamanho do header/entrada
  consumida e marcador de fim; LZMA2/xz valida CRCs de header/bloco/index/
  footer, padding, tamanho declarado, prop/ordem/dicionário LZMA2 (<=64 MiB),
  checksums None/CRC32/CRC64/SHA256 (decodificação), múltiplos blocos/índice
  e cadeias de até 4 filtros: Delta (ID 3) e BCJ x86 (ID 4, start offset de
  4 B opcional) antes do LZMA2, aplicados em ordem reversa na decodificação
  (`Bra.c`/`Bra86.c`/`Delta.c` do SDK), rejeitando filtros internos não
  suportados; PPMd valida header, fim de stream/consumo e limita memória a
  64 MiB; ZPAQ captura `libzpaq::error` como exceção (sem `exit`), limita
  memória declarada a 512 MiB, valida tamanho/SHA1 do segmento e a
  assinatura de 13 B de cada bloco, rejeitando lixo antes/depois e aceitando
  blocos válidos concatenados (Reader próprio + posição lógica).
- **Testes** (`tests/test_codecs_alto.py`, 15ª suíte): registro/API C (IDs
  18..23 implementados, `gpu=0`, níveis 1..11/1..9/1..9/1..9/1..5/1..5;
  `lzh` 28 pendente), roundtrip/formato em vazio, 1 B, 8 B, repetitivo, texto,
  estruturado, aleatório e BCJ; níveis e rejeição de níveis inválidos; filtros
  delta/bcj/shuffle; `max_out` menor; 11 truncamentos por codec; corrupções
  estruturais (LZMA props/tamanho, Brotli/bzip2 vazios, PPMd versão/ordem,
  ZPAQ lixo/prefixo lixo, 11 corrupções de bytes no xz) e byte extra
  rejeitado nos 6 codecs (inclusive ZPAQ e streams das referências Python);
  xz multi-bloco (3 blocos, checks None/CRC32/CRC64) e filtros internos
  Delta4, BCJ x86 (sem/com start offset 16), Delta2+BCJ x86 e rejeição de
  filtro ARM; ZPAQ multi-bloco (2 blocos válidos concatenados, inclusive corpo > 64 KiB); interop nos
  dois sentidos em todas as amostras com `lzma` (LZMA-alone e xz) e `bz2` da
  stdlib e, quando instalado, com o pacote `brotli` (localmente presente; no
  CI sem o pacote, a validação de Brotli é roundtrip/formato); xz com
  checksums None/CRC32/CRC64/SHA256 lidos do Python; PPMd/ZPAQ validados por
  roundtrip/limites/fuzz (sem padrão externo obrigatório); CLI Rust `.gpurar`
  para os 6 codecs (nível 11/9/9/9/5/3), `codec` payload com filtro, JSON,
  progresso/chunk 0.02 e erros esperados.
- **Benchmark** (mesmo dataset 4 MiB misto, CLI `gpurar-native`, CPU, chunk
  1 MiB, mediana de 7; tabela completa em `docs/resultados.md`): brotli nv6 140,5/144,4 (razao 13,60x); brotli nv11 6,5/145,3 (razao 13,60x); lzma nv6 38,0/115,5 (razao 13,38x); lzma2 nv6 38,1/147,8 (razao 13,53x); bzip2 nv9 6,7/79,3 (razao 13,25x); ppmd nv3 37,7/34,0 (razao 13,11x); zpaq nv3 17,0/13,9 (razao 13,50x).
- **CI/fuzz**: `ci.yml` e `cuda.yml` passam a rodar
  `tests/test_codecs_alto.py`; o job ASan/libFuzzer de `fuzz.yml` agora usa
  `tools/build_fuzz_asan.sh` para compilar também os fontes vendorizados
  (antes compilava só `fuzz_target.cpp`/`lz77_cpu.cpp`, o que não linkava os
  decoders das Ondas 2-3 no Linux).
- **Limitações assumidas da Onda 3**: CPU-only (sem kernels CUDA novos);
  LZMA2/xz no encode usa 1 bloco LZMA2 puro por chunk com CRC64 (o decoder
  lê cadeias Delta/BCJ x86 + LZMA2, mas o encoder não emite filtros internos
  do xz; os filtros do projeto são aplicados pelo core); filtros xz além de
  Delta/BCJ x86 (ex.: ARM/IA64/SPARC) são rejeitados; LZMA usa LZMA-alone
  (não `.lzma` raw sem header); PPMd usa var.I/Ppmd8 com header interno
  próprio (não é var.H nem stream externo padronizado); ZPAQ é bloco nível 2
  `libzpaq` em interpretador (`NOJIT`); Brotli default é nível 6;
  Python CLI/daemon/GUI ainda não expõem os codecs novos (Onda 5); release
  local `dist/release/v0.2.0/` não regenerada.


**Onda 4 - concluída em 2026-12-21 (formatos legados e contêineres)**
(`tests/test_formatos.py`, 16ª suíte):

- Vendorizado **lhasa 0.4.0** (`native/third_party/lhasa/`, ISC) e adicionado
  o codec **28 lzh** (`native/gpurar_codecs_onda4_impl.h`): o decoder lhasa lê
  arquivos LHA/LZH (`-lh0-..-lh7-`, `-lhx-`, `-lk7-`, `-lz4-`, `-lz5-`,
  `-lzs-`, `-pm0-..-pm2-`); o encoder próprio gera `-lh5-` (LZ77 janela 16 KiB
  + Huffman por bloco) ou `-lh0-` (stored) em arquivo LHA level 0 de um único
  arquivo (`dados`) com CRC16 e terminador NUL. O decoder exige um arquivo
  regular, valida cabeçalho/CRC16/tamanho e rejeita múltiplos arquivos ou bytes
  extras não-padding (aceita terminador NUL e padding 0x1A de PMarc). Sem
  níveis (0); filtros delta/bcj/shuffle do mini-header preservados.
- Novo header e API C de contêineres standalone (`native/gpurar_container_api.h`,
  implementação em `native/gpurar_codecs_onda4_impl.h`): IDs 1 **gzip**, 2
  **bzip2**, 3 **xz**, 4 **lzma**, 5 **zstd**, 6 **brotli**, 7 **lz4 frame**,
  8 **lzfse**, 9 **z** (`.Z`/compress LZW), 10 **zpaq** e 11 **lzh**;
  exportados no core e no CUDA (`container_total`, `container_nome`,
  `container_id_por_nome`, `container_detectar`, `container_comprimir`,
  `container_descomprimir`).
- **`.Z` (Unix compress/LZW)**: encoder/decoder próprios (9..16 bits, block
  mode; o decoder aceita também stream non-block), sem checksum nativo;
  validado por encoder de referência Python (9/12/16 bits block/non-block) e
  pelo `gzip -dc` (referência independente) no encoder; rejeita magic/flags/
  maxbits inválidos e respeita `max_out`.
- **gzip (RFC 1952)**: wrapper próprio sobre o Deflate do core (header de
  10 B sem FNAME, CRC32+ISIZE; decoder aceita FEXTRA/FNAME/FCOMMENT/FHCRC,
  membros concatenados e valida CRC32/ISIZE). **bzip2/xz/LZMA/Zstd/Brotli/LZ4
  frame/LZFSE/ZPAQ** reutilizam os codecs vendorizados da Onda 2/3 em
  streaming quando o tamanho não é conhecido; bzip2 e gzip aceitam membros
  concatenados; Zstd aceita frames concatenados; xz aceita multi-bloco no
  stream (um stream `.xz` por vez); Brotli não tem magic (auto pela extensão
  `.br` na CLI); entradas com bytes extras/truncamento/corrupção detectável
  são rejeitadas e `max_out` limita a expansão em todos.
- **ZIP leitura extra**: `gpurar/zipmod.py` (`ler_zip`/`ler_zip_gpu`) e a CLI
  Rust `unzip` leem os métodos 12 (bzip2), 14 (LZMA, header ZIP + stream raw
  convertido para LZMA-alone) e 93 (Zstandard; em Python 3.12 sem
  `compression.zstd` cai no codec nativo 17 via ctypes), além de 0/8;
  validam tamanho/CRC32, rejeitam entrada criptografada, método desconhecido e
  caminho inseguro. Escrita ZIP continua só stored/Deflate.
- **CLI Rust**: novo comando `container <compress|decompress>` com
  `--formato auto|<nome>` (extensão na compressão, magic/extensão na
  descompressão), níveis e JSON; novos `tar`/`untar` (ustar; criação só de
  arquivos regulares, nomes <=100 B, com gzip/bzip2/xz/lzma/zstd/brotli/lz4/
  lzfse por extensão `.tar.*` ou `--formato`; extração segura que rejeita
  `..`/absolutos/backslash/symlink/hardlink/dispositivo/tipos PAX/GNU
  longname, valida checksum, exige blocos finais zero e aplica
  `--limite-mib`; pastas são criadas/aceitas na extração).
- **Testes** (`tests/test_formatos.py`): registro/API C, LZH roundtrip/
  formato/filtros/níveis/truncamentos/bytes extras + 8 fixtures históricas do
  lhasa (lh0..lh7/lz5/pm2/lfn com CRC32 e tamanho), `.Z` contra encoder Python
  e `gzip` (quando presente), contêineres roundtrip/detecção/`max_out`/níveis
  inválidos/bytes extras/referências Python (gzip, bz2, lzma/xz, zstandard,
  brotli, lz4.frame; `lz4`/`zstandard`/`brotli` opcionais), gzip com todos os
  flags do header e membros concatenados, ZIP 12/14/93 no Python e Rust,
  tar/untar + tarfile Python + segurança/limites, CLI JSON/erros e
  `.gpurar`/`codec` com `--algoritmo lzh`. **16 suítes Python verdes** e
  `cargo test --release` 3 ok; fuzz/ASan ampliado para 27 codecs (inclui 28) e
  os 11 decoders de contêiner.
- **Limitações assumidas da Onda 4**: CPU-only (sem kernels CUDA novos);
  `.Z` não tem checksum (um truncamento pode produzir prefixo válido; o teto
  `max_out` continua valendo); gzip aceita nível 0..9 mas o Deflate do core é
  guloso (nível não altera o parser); encoder LZH só gera `-lh5-`/`-lh0-` de
  arquivo único `dados` (sem pastas/múltiplos arquivos; decoder também não
  aceita múltiplos arquivos); xz standalone lê um stream (multi-bloco no
  stream, sem streams concatenados) e codifica 1 bloco LZMA2 puro por chunk
  com CRC64; LZMA-alone com tamanho desconhecido é decodificado em streaming
  pelo marcador de fim; LZFSE não tem checksum e valida magic/EOS/limites;
  Zstd/LZFSE sem checksum externo podem não detectar alterações que ainda
  formem stream válido; `tar` não preserva uid/gid/permissões/mtime na
  extração nem lê PAX/GNU longname/links; CAB e 7z não foram entregues nesta
  rodada (LZX/MS-XCA são Faixa B fora do escopo atual; 7z fica para avaliação
  futura); na Onda 4 Python CLI/daemon/GUI ainda não expunham os codecs/contêineres
  novos (resolvido na Onda 5 abaixo); release local foi regenerada na Onda 5.

**Onda 5 - concluída em 2026-12-21 (produto e hardening)** (`tests/test_produto.py`, 17ª suíte):

- Núcleo: nova API `gpurar_core_cancelar(int32_t ativo)` (e
  `gpurar_cuda_cancelar` no CUDA), flag atômica consultada entre chunks em
  `gpurar_compress_cpp`/`gpurar_decompress_cpp`; callbacks nativos cooperativos
  agora propagam exceções (cancelamento do daemon) via flag C.
- `gpurar/codecs.py`: wrapper ctypes do catálogo/API C para codecs embutidos
  (payload e frames LZ4/Snappy), `.gpurar` nativo (compressão por chunks),
  contêineres standalone, filtros, validação de níveis/filtros, `info_gpurar`
  (codec/nível/filtro do header) e três perfis: **rapido** = LZ4 (ID 3,
  nível 0), **equilibrado** = Zstd (ID 17, nível 3) e **maximo** = LZMA2
  (ID 20, nível 9).
- **CLI Python** (`gpurar`): novos comandos `codecs [--json]`,
  `codec <compress|decompress>` (payload/frame), `container
  <compress|decompress>` (auto por extensão/magic para os 11 formatos da Onda
  4), `compress` com `--algoritmo nome|id`, `--nivel`, `--filtro`,
  `--perfil rapido|equilibrado|maximo` e `--motor` (alias de `--device`),
  `decompress --limite-mib`, `inflate --limite-mib`, `zip/unzip --progresso`
  e `unzip --limite-mib`; saídas JSON incluem `codec`, `algoritmo`, `nivel`,
  `filtro`, `perfil`; ZIP métodos 12/14/93 também pela CLI Python.
- **Daemon JSON-RPC**: comandos `codecs`, `codec` e `container`, parâmetros de
  perfil/algoritmo/nível/filtro/limite, progresso nos novos comandos e
  cancelamento cooperativo (inclusive interrompendo compressão nativa
  `.gpurar` em andamento); `unzip` propaga progresso e respeita limite.
- **GUI Python (Tk)**: seletores de perfil (com aplicação do perfil aos campos
  de algoritmo/nível/filtro), algoritmo (todos os codecs implementados), nível,
  filtro e limite; `_params_job` encaminha opções; log/resultado mostram
  codec/nível/filtro. **GUI Tauri** (`desktop/ui` + `desktop/src-tauri/src/jobs.rs`):
  perfis remapeados para LZ4/Zstd/LZMA2 (com nível/filtro), seletor ampliado de
  algoritmos, campos de nível/filtro, validação de IDs 1..30 e
  `--nivel/--filtro` na CLI nativa.
- **CLI Rust**: `compress --perfil rapido|equilibrado|maximo` com overrides
  explícitos de `--algoritmo/--nivel/--filtro`; JSON inclui
  `nivel/filtro/perfil`.
- **Empacotamento**: `MANIFEST.in` ampliado para headers/C/avisos vendorizados;
  wheel `gpu_rar-0.2.0-py3-none-win_amd64.whl` (3.128.673 B) e sdist
  `gpu_rar-0.2.0.tar.gz` (5.102.576 B) validados (novo módulo `codecs.py`,
  headers da Onda 4/5 e fontes lhasa presentes); release local regenerada em
  `dist/release/v0.2.0/`.
- **Testes** (`tests/test_produto.py`, 17ª suíte): wrapper (31 codecs, 11
  contêineres, 3 perfis, payload/frames/contêineres, progresso/cancelamento
  nativo, erros de opções), CLI Python (perfis/header/overrides/erros,
  progresso nativo, limites `.gpurar`/inflate/ZIP, `codec`, `container` nos 11
  formatos, ZIP progress e métodos 12/14/93), GUI Python (`_params_job`,
  `_linha_log`), daemon (`codecs`/`codec`/`container`/perfil/cancelamento
  nativo) e CLI Rust/desktop (`cargo test` com perfil/nível/filtro). **17
  suítes Python verdes**; `cargo test --release` 3 ok; `actionlint`/PyYAML ok.
- **Benchmark comparativo** (mesmo dataset 4 MiB misto, in-process, mediana de
  7; tabela em `docs/resultados.md`): nosso vs referências Python (`zlib`/
  `gzip`, `bz2`, `lzma`, `zstandard`, `brotli`, `lz4.frame`): bzip2 ~igual;
  xz/LZMA descompressão ~40%/18% mais rápida; Brotli compressão +22%; gzip e
  LZ4 referências mais rápidas (zlib/liblz4 otimizados); Zstd referência ~1,5x
  na compressão e ~3,8x na descompressão. Razões idênticas/ próximas nos
  formatos padronizados.
- **Limitações assumidas da Onda 5**: codecs modernos/contêineres continuam
  CPU-only no núcleo Python (`container` usa o core CPU; `--motor cuda` só se
  aplica a `.gpurar`/alg1-2 e codecs LZ suportados pelo CUDA); o wrapper Python
  `codecs` carrega `gpurar_core` (ou `gpurar_cuda` quando pedido); perfis são
  presets fixos (LZ4 0, Zstd 3, LZMA2 9); GUI Tauri valida IDs 1..30 e deixa o
  núcleo rejeitar codecs planejados; CAB/7z seguem fora (LZX/MS-XCA Faixa B;
  7z adiado); release local foi gerada com wheel/CLI zip/desktop zip (sem bundles NSIS/MSI/Inno nem assinatura Authenticode nesta execução).

- **Backlog de hardening (concluído em 2026-12-21, `tests/test_hardening.py`,
  18ª suíte)**: paridade Python do `tar`/`untar` ustar da CLI Rust
  (`gpurar/tarmod.py` + subcomandos na CLI Python, daemon JSON-RPC e GUI Tk),
  com escrita ustar válida (checksum/dois blocos finais), extração segura
  (rejeita traversal, absolutos, symlink/hardlink/dispositivo/PAX/GNU
  longname, checksum inválido, truncamento e lixo após o trailer) e
  `--limite-mib`; formatos tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse com
  `auto` por extensão/magic e progresso JSON. `native/fuzz_target.cpp` passou
  a gerar sementes válidas dos 11 contêineres standalone e mutações/
  truncamentos delas no ASan/libFuzzer; CI passou a rodar `test_hardening.py`.

- **Onda CUDA moderna 1 - LZVN (ID 25) em lote (concluída em 2026-12-21)**:
  `dev_parse_lzvn_tokens` + pointer jumping (4 passos por rodada, buffers de
  dispositivo persistentes, grupos até 256 chunks) para descompressão
  paralela byte-idêntica (semântica vendor completa: literais, matches
  combinados, `pre_d`, match-only, `nop`, EOS de 8 bytes exatos);
  compressão em chunks <=64 KiB com `k_encode_lzvn_chunks` (1 thread/bloco,
  hash de 8192 buckets `uint16_t` em shared memory) gerando stream em uma
  chamada, e chunks >64 KiB via matcher LZ77 CUDA + emissor próprio
  `codec_lzvn_body_from_matches` (literais embutidos, `pre_d`/`sml_m`/
  `lrg_m`). Registro `gpu=1` no ID 25; CLI Rust `--motor cuda`; wrapper
  Python `usar_cuda=True` corrigido (alias `gpurar_cuda_*`); testes CUDA em
  `test_codecs_modern.py` (32/64/128 KiB) e `test_produto.py`; benchmark em
  `docs/resultados.md`: compressão GPU 235-240/158/150-154 MiB/s (supera o
  CPU 139-141/147/146-147) e descompressão GPU 282-290/281-286/259-267 MiB/s
  (CPU 328-341/327-341/331), com stream ~5-9% maior em chunks pequenos e
  ~0,2-0,3% em 1 MiB. Demais codecs modernos (Zstd/Brotli/LZMA/LZHAM/PPMd/
  ZPAQ/Density) permanecem CPU-only por serem sequenciais em range/entropia/
  modelo/estado; aceleram apenas por chunks/workers em CPU.

- **Onda CUDA moderna 2 - filtros e CRC em GPU (concluída em 2026-12-21)**:
  kernels CUDA para delta (CUB `InclusiveSum<uint8_t>` no decode), shuffle4
  (tiles em shared), BCJ x86 (compactação de candidatos E8/E9 + CUB scan +
  seleção gulosa + kernel de transformação) e CRC32/CRC64 (segmentos de
  512 B em shared + combinação GF(2)). API C `gpurar_cuda_filtro_gpu`,
  `gpurar_cuda_crc32_gpu`, `gpurar_cuda_crc64_gpu`; hooks em builds CUDA
  para filtros de codecs modernos (>=256 KiB), `gpurar_xz_digest`
  (CRC32/CRC64) e `crc32_buf` (chunks `.gpurar` grandes). Benchmark 4 MiB:
  delta/BCJ 1,05-1,18x mais rápidos, shuffle ~0,72-0,81x (H2D/D2H domina),
  CRC32 4,5-8,6x e CRC64 5,3x mais rápidos. Testes CUDA em
  `test_codecs_modern.py` e `test_produto.py` (Zstd filtros, xz/LZMA2 CRC64
  vs stdlib `lzma`, `.gpurar` chunk 1 MiB). Limitações: SHA-256 segue CPU
  (sequencial); filtros só com CUDA opt-in; BCJ cai no CPU com >~12,5% de
  bytes E8/E9.

- **Onda CUDA moderna 3 - fusão de filtros e CRC no lote LZ (concluída em
  2026-12-21)**: compressão LZVN <=64 KiB com filtro no dispositivo
  (`filtro_aplicar_chunks_dev`) e encoding do buffer filtrado sem H2D/D2H
  extra; descompressão dos codecs LZ em lote com reversão de filtro no
  dispositivo (delta em lote via CUB scan + correção por job, BCJ layout
  batch, shuffle/misto por job); CRC32 de todos os chunks em lote
  (`crc32_chunks_gpu_host`/`k_crc32_segs_desc`) na compressão e verificação
  da descompressão. Benchmark 4 MiB: 32 KiB GPU 324 MiB/s comp e 461-502
  decomp sem filtro (CPU 112/305); com filtros 280-372 comp e 332-460 decomp
  (CPU 86-126/251-317). Testes em `test_codecs_modern.py`, `test_codecs_lz.py`
  e `test_produto.py`; 18 suítes verdes. Limitações: fusão de filtro na
  compressão só LZVN <=64 KiB; em 1 MiB filtrado a descompressão GPU ficou
  atrás do CPU; SHA-256 permanece CPU.

- **Onda CUDA moderna 4 - fusão de filtro na compressão de todos os codecs
  LZ em lote (concluída em 2026-12-21)**: `gpurar_compress_cpp` passa
  entrada original + filtro ao lote CUDA também para LZ4/Snappy/LZF/LZFX e
  LZVN >64 KiB; `filtro_aplicar_chunks_dev` filtra no dispositivo e
  `gpurar_lz77_greedy_dev` (novo export de `lz77_native.cu`) casa direto do
  buffer de dispositivo, sem H2D por chunk. Uma cópia D2H única do buffer
  filtrado alimenta a montagem host de literais/stream (LZVN <=64 KiB não
  tem cópia intermediária). Testes em `test_codecs_lz.py` (12 casos com
  delta/BCJ/shuffle contra decoders Python). Benchmark 4 MiB filtrado, 32
  KiB: lz4 30-41 MiB/s GPU x 196-212 CPU; snappy 30-40 x 255-318; lzf
  26-33 x 156-202; lzfx 27-36 x 164-203 (matcher LZ77+CUB por chunk domina);
  lzvn 260-347 x 70-91 (GPU 3-4x mais rápida). 18 suítes verdes.

- **Onda CUDA moderna 5 - matcher/encoder sequencial em GPU (LZ4/Snappy/
  LZF/LZFX <=64 KiB, concluída em 2026-12-21)**: `k_encode_lz_chunks<ALG>`
  (1 thread/bloco, hash 8192 buckets `uint16_t` em shared memory, hash4,
  matches >=4) gera os streams LZ4 block, Snappy block e LZF/LZFX completos
  no dispositivo, com filtros fundidos e cópia única de saída. Em 32 KiB:
  lz4 244-212-184 -> 326-350-284 MiB/s; snappy 304-263-255 -> 305-321-331;
  lzf 218-198-200 -> 351-390-331; lzfx 219-195-197 -> 391-391-304; lzvn
  124-111-107 -> 354-344-274 (CPU -> GPU, delta/BCJ/shuffle). Em 64 KiB
  LZF/LZFX/LZVN superam o CPU e LZ4/Snappy ficam ~1,2-1,5x atrás; >64 KiB
  seguem no CUB. Streams ~3-10% maiores (Snappy ~igual). Testes de
  `test_codecs_lz.py` validam contra decoders Python; 18 suítes verdes.

- **Onda CUDA moderna 6 - otimização de 64 KiB/razão (concluída em
  2026-12-21)**: split em 2 threads/bloco (8192 buckets por metade) para
  Snappy/LZF/LZFX >32 KiB, com metades concatenadas no host (Snappy com
  varint único); LZ4 64 KiB em 1 thread com 16384 buckets; LZF/LZFX hash3.
  Em 64 KiB: snappy 246-262 MiB/s (CPU 232-288), lzf 236-277 (CPU 171-199),
  lzfx 252-295 (CPU 174-207), lzvn 182-198 (CPU 86-111), lz4 184-188 (CPU
  186-235). Testes 32/64 KiB x 4 codecs x 4 filtros em `test_codecs_lz.py`
  (32 casos); 18 suítes verdes.

- **Onda CUDA moderna 7 - razão do encoder sequencial GPU (concluída em
  2026-12-21)**: atualização da tabela hash dentro dos matches (passo 4)
  em LZ4/Snappy/LZF/LZFX/LZVN, fim do limite de 258 bytes em LZ4 e LZVN e
  LZVN com 16384 buckets em 64 KiB (`k_encode_lzvn_chunks<SHIFT>`).
  Streams GPU vs CPU (~4 MiB, none/delta): lz4 -4,4%/-3,2% (32 KiB) e
  -4,1%/-2,0% (64 KiB); snappy -2,0%/-1,0% e 0,0%/+1,7%; lzf/lzfx
  -3,0%/-2,9% e -0,9%/-2,3%; lzvn +0,1%/+2,9% e +0,1%/+3,1%. Em 32 KiB
  GPU 1,2-3,2x à frente; em 64 KiB LZF/LZFX/LZVN ~1,5-2x à frente e
  LZ4/Snappy ~1,2-1,5x atrás do CPU. Filtros LZVN testados em 32 e 64 KiB
  em `test_codecs_modern.py`; 18 suítes verdes.

- **Onda CUDA moderna 8 - velocidade em 64 KiB (concluída em 2026-12-21)**:
  LZ4 64 KiB com split em 2 warps + tabela da 2ª metade pré-preenchida em
  paralelo (`atomicMax` em 4096 buckets) + merge no host; Snappy/LZF/LZFX
  com metades em warps distintos (threads 0 e 32). 64 KiB (CPU -> GPU,
  MiB/s, delta/BCJ/shuffle): lz4 270->277 / 225->295 / 229->247; snappy
  326->282 / 259->281 / 277->301; lzf 230->362 / 196->311 / 190->289;
  lzfx 212->313 / 202->290 / 198->291; lzvn 115->191 / 111->186 / 114->181.
  Streams 64 KiB (none/delta) vs CPU: lz4 -3,6%/-1,6%, snappy 0,0%/+1,7%,
  lzf/lzfx -0,9%/-2,3%, lzvn +0,1%/+3,1%. 19 casos de borda do LZ4 split em
  `test_codecs_lz.py`; 18 suítes verdes.

- **Onda CUDA moderna 9 - velocidade do LZVN 64 KiB (concluída em
  2026-12-21)**: LZVN 64 KiB com split em 2 warps (threads 0 e 32), tabelas
  de 4096 buckets por metade e tabela da 2ª metade pré-preenchida em
  paralelo (`atomicMax` em `uint32`) com as últimas posições da 1ª; host
  concatena stream de A sem EOS de 8 bytes + stream de B. Velocidade 64 KiB
  (CPU -> GPU, MiB/s, delta/BCJ/shuffle): lzvn 132->281 / 100->282 /
  112->255 (subiu de ~181-191; 2,1-2,8x o CPU). Tamanhos 64 KiB (none/delta)
  vs CPU: lzvn +0,6%/+3,7% (era +0,1%/+3,1% em thread única). 16 casos de
  borda (1..131073 B) e filtros em `test_codecs_modern.py`; 18 suítes
  verdes.

- **Onda CUDA moderna 10 - descompressão em lote (concluída em
  2026-12-21)**: tokenização no host em paralelo (até 8 threads) para grupos
  <=32 chunks, reutilizando `dev_parse_*` como `__host__ __device__` +
  upload assíncrono de tokens; índice de tokens por bucket de 64 B no
  `k_fill_lz_parents`; `k_jump_lz` salta raízes; reversão shuffle4 em lote
  num único launch; D2H direto por job em grupos pequenos. Benchmark
  intercalado old -> new (4 MiB, 5 codecs x 4 filtros): 32 KiB 429->462
  MiB/s (+8%), 64 KiB 392->412 (+5%), 1 MiB 256->411 (+61%). 18 suítes
  verdes.

- **Produto Python - codecs modernos/contêineres no CLI/daemon/GUI Tk
  (concluída em 2026-12-21)**: `codec`/`container` da CLI Python com
  `--device/--motor` (`auto`/`cpu`/`cuda`, `usar_cuda` no wrapper, resultado
  com `device`/`motor`); GUI Tk com operações Comprimir/Descomprimir (codec)
  payload/frame e Comprimir/Descomprimir (contêiner), seletor Formato
  contêiner/TAR (auto/tar/gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse/z/zpaq/
  lzh), checkbox Frame LZ4/Snappy, algoritmos do catálogo, propagação de
  formato/nível/limite/device para codec/container/tar/untar e sugestões de
  extensão/log. Testes novos em `test_produto.py`; 18 suítes verdes.

- **Desktop Tauri - codecs modernos, contêineres e TAR (concluída em
  2026-12-21)**: operações `codec_compress/decompress` (payload/frame),
  `container_compress/decompress` (`--formato`) e `tar`/`untar` no backend
  Rust (`jobs.rs`, com validações) e no frontend (modo de adição/agrupamento
  TAR, seletor Formato contêiner/TAR, checkbox Frame LZ4/Snappy, lista
  completa de algoritmos incluindo LZFX/LZRW/LZP/LZVN/Huffman, sugestão de
  extensão e detecção automática por extensão). `cargo test --release` 3 ok
  (inclui roundtrip real via CLI nativa), `node --check` ok.

Resultados medidos (4 MiB misto, CLI, mediana de 7, chunk 1 MiB, CPU) em
`docs/resultados.md`. Ondas 0–5 e Onda CUDA moderna 1 (LZVN) concluídas;
itens adiados (CAB/7z e kernels CUDA dos demais codecs modernos, sequenciais)
ficam para decisão futura.

## 1. Escopo

### 1.1 Dentro do escopo

1. **Algoritmos/formatos de stream** com licença permissiva, domínio público ou
   patentes expiradas: famílias LZ (LZ77/LZ78/LZSS/LZW/LZRW/LZP e derivados
   modernos), transformadas (BWT, MTF, delta, shuffle), codificadores de
   entropia (Huffman, aritmético/range, rANS/tANS/FSE), modelagem (PPM, context
   mixing) e filtros de pré-processamento (BCJ, delta, bit-pack, transpose).
2. **Codecs embutidos no `.gpurar`** como novos valores de `alg` (o header já
   usa 1 byte para o algoritmo da entrada e 1 byte por chunk, com `0` = stored),
   preservando alg1/alg2 como estão.
3. **Formatos abertos de stream/frame**: gzip/Deflate, bzip2, xz/LZMA,
   LZMA-alone, Zstandard, Brotli, LZ4 (block/frame/legacy), Snappy (raw/framing),
   LZF, LZFSE/LZVN, `.Z` (compress/LZW), `.lzh` (LHA), `.zpaq`, encapsulamentos
   `tar.<codec>`.
4. **Contêineres de interoperabilidade** apenas na Onda 4 e de forma segura:
   leitura de ZIP com métodos extras (bzip2/LZMA/Zstd), leitura de CAB/7z e
   detecção por magic; escrita de contêineres só onde houver ganho claro.

### 1.2 Fora do escopo

- **Formatos/algoritmos proprietários com patentes ou licenças ativas**:
  RAR/RAR5 (RARLAB; licença UnRAR restritiva), ACE, UHARC, UDA, Quantum, BOA,
  Deflate64 (PKWARE), LZS/Stac. Não entram nem como decoder por padrão.
- **Compressão com perda** (JPEG, MP3, H.264 etc.).
- **Compressão de GPU específica de hardware** (nvCOMP/Blackwell etc.): pode
  ser citada como referência de desempenho, não como dependência obrigatória.

### 1.3 Distinção importante

“Algoritmo livre” (ex.: LZO, cujo código de referência é GPL) não é o mesmo que
“implementação livre”. O plano separa **status do algoritmo/patente** do
**status da implementação de referência**; só entra no núcleo o que puder ser
implementado em clean-room ou vendorizado sob licença permissiva.

## 2. Critérios de aceitação

### 2.1 Legais e de licenciamento

- **Faixa A**: domínio público, patente expirada, ou licença permissiva
  (MIT/BSD/ISC/Apache-2.0) com ou sem patent grant explícito. Pode entrar no
  núcleo e nos instaladores.
- **Faixa B**: permissivo sem patent grant explícito, implementação de
  referência GPL, ou formato proprietário documentado cujas patentes estejam
  provavelmente expiradas. Só entra após decisão explícita; no máximo como
  módulo opcional/clean-room, nunca copiando código GPL para o núcleo.
- **Faixa C**: proprietário ativo ou licença incompatível. **Excluído.**
- `THIRD_PARTY_NOTICES.md` com nome, versão, licença, URL e arquivo de origem
  para cada biblioteca vendorizada; avisos preservados nos fontes.
- Para formatos padronizados, o teste de aceitação é **interoperabilidade**
  (nosso decoder lê arquivos do encoder de referência e vice-versa), não
  necessariamente bytes idênticos — exceto alg1/alg2 do `.gpurar`, que continuam
  byte-idênticos ao Python.

### 2.2 Técnicos (Definition of Done por codec)

- [ ] encoder/decoder CPU no núcleo nativo, com opções de nível/qualidade e
      limites de memória/saída;
- [ ] decoder valida tamanhos, janela/dicionário, stream truncado e entradas
      aleatórias sem crash; integra `native/fuzz_target.cpp` (ASan/libFuzzer);
- [ ] `--limite-mib` efetivo (teto de saída) e limites próprios do codec
      (ex.: janela máxima do Zstd/Brotli/LZMA, dicionário de PPMd);
- [ ] progresso (`--progresso`, callbacks) e cancelamento cooperativo por chunk;
- [ ] `workers>1` quando o codec for dividido em chunks independentes;
      resultado byte-idêntico ao serial;
- [ ] GPU opcional, byte-idêntica ao CPU, com fallback automático; sem GPU o
      codec continua funcional em CPU;
- [ ] CLI Rust, CLI Python, daemon e GUI Tauri expõem o codec (perfil/opção);
- [ ] testes em suíte dedicada + teste de referência cruzada; benchmarks em
      `docs/resultados.md` (mediana, GPU aquecida, tamanhos e comandos claros);
- [ ] `README.md`, `docs/evolucao.md`, `docs/resultados.md` e avisos de licença
      atualizados; wheel/pacotes/release continuam passando nos testes.

## 3. Matriz legal (snapshot 2026-12-20)

Legenda de esforço: **BAIXO** (centenas de linhas, dias), **MÉDIO** (milhares de
linhas, semanas), **ALTO** (formato complexo, várias semanas). GPU: potencial
do algoritmo, não promessa de ganho.

### 3.1 Faixa A — entra no plano

| Algoritmo/família | Origem / formato | Status legal/licença | Implementação | GPU | Esforço |
|---|---|---|---|---|---|
| LZ77, LZ78, LZSS | 1977–1982; base de Deflate/LZ4/etc. | Algoritmos acadêmicos; sem patente ativa conhecida | própria (já há primitivas LZ77) | alta | — |
| Deflate / gzip / ZIP | RFC 1951/1952; ZIP APPNOTE | Livre; já implementado no projeto | própria (já existe) | alta (já feito) | — |
| `.gpurar` alg1/alg2 | BWT+MTF+RLE+Huffman próprio | Formato do projeto (livre) | própria (já existe) | alta (já feito) | — |
| LZW / LZC | Welch 1984; `.Z`, GIF, TIFF | **Patente expirada**: Unisys US 4,558,302 expirou em 20/06/2003 (EUA) e em 2004 nos demais países; patente IBM relacionada também expirada | clean-room | baixa (dicionário serial) | BAIXO |
| LZRW1/2/3/5 | Ross Williams, 1991 | Código/descrição de domínio público; sem patente conhecida | clean-room | média | BAIXO |
| LZP | Bloom, 1990 | Sem patente ativa conhecida | clean-room | média | BAIXO |
| LZJB | OpenSolaris (ZFS) | Algoritmo simples livre; código de referência CDDL → clean-room | clean-room | média | BAIXO |
| RLE, delta, zigzag, shuffle, bit-pack | clássicos | Livres | própria (já há primitivas) | alta | BAIXO |
| Huffman | 1952 | Livre | própria (já existe) | alta | — |
| BWT / MTF / block sorting | Burrows–Wheeler 1994; base do bzip2 | Patentes históricas de block-sorting expiradas (meados de 2010); MTF livre | própria (já existe) | alta | — |
| Codificação aritmética / range coding | anos 1970–80 (Q-coder, range coder) | Patentes históricas expiradas no início dos anos 2000; range coder clássico livre | clean-room | baixa (serial) | MÉDIO |
| ANS / rANS / tANS / FSE | Jarek Duda, 2009; FSE de Yann Collet | ANS publicado em domínio público pelo autor; tentativas de patente por terceiros rejeitadas (EPO 2018); FSE sob BSD-3 (zstd); ryg_rans sob licença permissiva | rANS já existe (`rans_native.cu`); FSE/tANS a fazer | média–alta em lote | MÉDIO |
| LZ4 (+HC, frame, legacy) | Yann Collet | BSD-2-Clause (biblioteca); sem patente conhecida | própria ou vendorizar módulo | alta | MÉDIO |
| Snappy (+framing) | Google | BSD-3-Clause; sem patente conhecida | própria ou vendorizar | alta | MÉDIO |
| LZF | Marc Lehmann (liblzf) | Licença BSD-style; livre | clean-room | alta | BAIXO |
| FastLZ | Ariya Hidayat | MIT; livre | clean-room | alta | BAIXO |
| LZAV | Artem Avaneev | MIT; anunciado como patent-free | clean-room | alta | BAIXO |
| LZFX | Andrew Collette | Licença permissiva BSD (confirmar texto antes de vendorizar) | clean-room | média | BAIXO |
| Lizard (LZ5) | inikep/Lizard | BSD-2-Clause; livre | clean-room | alta | MÉDIO |
| Density | Centaurean | BSD-3-Clause; livre | clean-room/vendorizar | média | MÉDIO |
| LZFSE / LZVN | Apple, 2016 | BSD-3-Clause; sem patente ativa conhecida | própria ou vendorizar | média (FSE + LZ) | MÉDIO |
| Zstandard (Zstd) | Facebook/Meta; RFC 8878 | BSD-3-Clause + arquivo `PATENTS` com concessão perpétua e gratuita de patentes desde a v1.0 (2016) | própria ou vendorizar (recomendado para compatibilidade) | média–alta (blocos + FSE/Huffman) | ALTO |
| Brotli | Google; RFC 7932 | MIT; sem patent grant explícito em arquivo separado | própria ou vendorizar | baixa (contexto estático; CPU primeiro) | ALTO |
| LZMA / LZMA2 | Igor Pavlov; `.xz`, `.lzma` | LZMA SDK em **domínio público** desde a v4.62 (2008); contêiner xz é livre (Tukaani) | própria (clean-room a partir da spec) ou vendorizar | baixa no range coder; paraleliza por blocos (LZMA2) | ALTO |
| bzip2 | Julian Seward; BWT+MTF+RLE+Huffman | Licença BSD-like; BWT com patentes expiradas; formato livre | própria reaproveitando BWT/MTF/RLE/Huffman já existentes | alta (BWT/MTF/Huffman já acelerados) | MÉDIO |
| PPMd var.H / var.I | Dmitry Shkarin; difundido pelo 7-Zip | **Domínio público** (Shkarin; código do 7-Zip em domínio público) | clean-room/vendorizar | baixa (serial, modelagem) | ALTO |
| ZPAQ / PAQ (context mixing) | Matt Mahoney | **Domínio público** | clean-room/vendorizar | nenhuma (serial, alta memória) | ALTO |
| LZHAM | Rich Geldreich | **Domínio público** (repositório atual; versões antigas MIT) | própria ou vendorizar | baixa (LZ + range) | ALTO |
| LZH/LHA (`-lh0`…`-lh7`) | Haruyasu Yoshizaki / LHA | Formato legado livre; implementações livres (ex.: Lhasa, permissiva); sem patente ativa conhecida | clean-room | baixa | MÉDIO |
| Filtros BCJ / delta / BCJ2 | xz/LZMA SDK | Domínio público / licença permissiva | própria | alta (banda de memória) | BAIXO |
| 7z (contêiner) | 7-Zip | Formato documentado; codecs usados são Faixa A (LZMA/LZMA2/BCJ/Delta) | leitura opcional via clean-room | — | MÉDIO |

### 3.2 Faixa B — decisão explícita antes de entrar

| Algoritmo/família | Situação | Recomendação |
|---|---|---|
| LZO | Algoritmo livre, mas a implementação de referência (liblzo2) é **GPL-2.0+** (com licença comercial separada); sem patente conhecida | Só clean-room em módulo separado; não copiar código GPL para o núcleo. Baixa prioridade |
| Brotli (patent grant) | MIT é permissiva, mas não há arquivo de patent grant explícito como no Zstd; histórico de uso comercial amplo | Tratar como Faixa A na prática, registrando a ausência de patent grant explícito no aviso legal |
| LZX / MSZIP / XPRESS / LZNT1 (MS-XCA, CAB, CHM, WIM) | Formatos **proprietários da Microsoft**, documentados publicamente (CAB SDK/MS-XCA); patentes dos anos 1990 provavelmente expiradas; implementações livres existentes são LGPL/GPL (libmspack, wimlib) | Apenas **decoder opcional** para interoperabilidade (CAB/WIM), em módulo separado, após revisão legal; nunca codec padrão de saída |
| LZX DELTA (MS-PATCH) | Extensão proprietária da Microsoft | Fora do escopo inicial; reavaliar junto com LZX |
| lzop / lzip (contêineres) | Formatos livres/públicos, mas ferramentas de referência GPL | Suportar os streams por dentro (LZO/LZMA) primeiro; contêiner só se houver demanda |
| Snappy/LZ4/XZ/Brotli/Zstd (atórios CLI) | Bibliotecas permissivas; binários CLI de referência podem ser GPL | Usar CLI só como **oráculo de teste** em CI; distribuir apenas as bibliotecas permissivas ou código próprio |

### 3.3 Faixa C — excluído

| Formato/algoritmo | Motivo |
|---|---|
| RAR / RAR5 | Proprietário RARLAB; licença UnRAR restringe engenharia reversa/criadores compatíveis |
| ACE, UHARC, UDA, Quantum, BOA | Formatos/algoritmos proprietários sem licença livre |
| Deflate64 (PKWARE) | Extensão proprietária do Deflate; sem especificação livre estável |
| LZS / Stac | Patentes/licenças históricas da Stac; implementações restritas |
| Qualquer codec com patente ativa identificada | Fora até a expiração ou licença compatível |

## 4. Arquitetura técnica proposta

### 4.1 Registro de codecs e IDs no `.gpurar`

O header v2 do `.gpurar` já tem `alg` (1 byte) e cada chunk tem `alg_chunk`
(1 byte), com `0` = bloco stored. Proposta:

- **Preservar** alg1/alg2, header, CRC32 e layout atuais; qualquer arquivo antigo
  continua lendo igual e arquivos novos com alg1/alg2 continuam byte-idênticos.
- **Tabela de IDs** (`gpurar_codec_id`), congelada na Onda 0:

| ID | Codec | ID | Codec |
|---:|---|---:|---|
| 0 | stored (reservado) | 16 | LZP |
| 1 | `.gpurar` alg1 (BWT) | 17 | Zstd |
| 2 | `.gpurar` alg2 (BWT+MTF) | 18 | Brotli |
| 3 | LZ4 (+HC) | 19 | LZMA |
| 4 | Snappy | 20 | LZMA2 |
| 5 | LZF | 21 | bzip2 |
| 6 | FastLZ | 22 | PPMd |
| 7 | LZAV | 23 | ZPAQ |
| 8 | LZJB | 24 | LZFSE |
| 9 | LZFX | 25 | LZVN |
| 10 | Lizard/LZ5 | 26 | LZHAM |
| 11 | LZO (clean-room) | 27 | Density |
| 12 | RLE | 28 | LZH/LHA |
| 13 | LZSS | 29 | Huffman/range estático |
| 14 | LZW | 30 | Deflate (RFC 1951) |
| 15 | LZRW | 31 | reservado |
| 32–47 | legado opcional (LZX, MSZIP, XPRESS, LZNT1, …) | 48–127 | experimentos |
| 128–255 | privado/experimental | | |

- O decoder novo deve **rejeitar com erro claro** (`algoritmo N nao suportado`)
  IDs desconhecidos; o decoder antigo já rejeita IDs ≠ 1/2, então não há risco
  de corrupção silenciosa.
- O campo `alg` do header passa a ser “codec padrão” e `alg_chunk` é sempre
  autoritativo no chunk (permite fallback stored por chunk e mistura de codecs).
- Para codecs com opções (nível, janela, dicionário), o payload do chunk começa
  por um **mini-header do codec** (versão + flags + parâmetros + tamanho
  descomprimido quando não redundante), seguido do stream/frame do codec. O
  tamanho original do chunk e o CRC32 continuam no header do chunk, então o
  decoder valida o CRC depois de descomprimir.
- Codecs de stream padronizados (LZ4 block/frame, Snappy raw, Zstd frame,
  Brotli, LZMA2, bzip2, LZFSE, LZVN, etc.) guardam **um frame/bloco por chunk**
  (chunks independentes), o que permite `workers>1` e paralelismo GPU sem
  depender de estado entre chunks. Codecs sequenciais (LZW, LZMA, PPMd, ZPAQ,
  range) também são segmentados por chunk (sugestão 1–4 MiB) para limitar
  latência e memória; dicionário entre chunks fica como opção futura.

### 4.2 API e módulos

- Novo header C `native/gpurar_codec_api.h` com ABI estável:
  `gpurar_codec_listar`, `gpurar_codec_info(nome|id)`,
  `gpurar_codec_comprimir`, `gpurar_codec_descomprimir`,
  `gpurar_codec_limite_saida`; todas com `void* user` + callback de progresso e
  código de erro textual, no mesmo estilo de `gpurar_core`.
- **Núcleo leve**: `gpurar_core.dll` continua com alg1/alg2 + Deflate/ZIP +
  codecs pequenos (RLE, LZSS, LZW, LZRW, LZP, filtros). 
- **Módulo de codecs**: `gpurar_codecs.dll` (ou plugins
  `native/codecs/gpurar_<codec>.dll`) carregado sob demanda para codecs médios/
  pesados (LZ4/Snappy/LZF/LZAV/Lizard, Zstd/Brotli/LZMA/bzip2/PPMd/ZPAQ/
  LZFSE/LZHAM, legado). Mantém o startup e o tamanho do binário base; o wheel/
  release passa a empacotar o módulo (ou um subconjunto por edição).
- Header público Rust/CLI via `libloading` (já usado para `gpurar_core`/
  `gpurar_cuda`), com fallback se o módulo não existir: `gpurar codecs` lista
  só o que está disponível.
- **Estratégia de implementação** (decisão aberta): híbrido recomendado —
  implementar em casa os codecs simples/fast-LZ e aqueles em que a GPU agrega
  (LZ4/Snappy/LZF/LZAV, FSE/rANS, BWT/bzip2, filtros), e **vendorizar** sob
  licença permissiva as referências dos codecs complexos de alto razão
  (Zstd, Brotli, LZMA, LZFSE/LZHAM, PPMd/ZPAQ) em `native/third_party/` ou no
  módulo `gpurar_codecs`, usando-os também como oráculo de testes. Clean-room
  total é possível, mas multiplica prazo e risco de incompatibilidade.

### 4.3 CLI, Python e GUI

- `gpurar-native codecs` (lista nome, ID, direção, licença, CPU/GPU, nível
  disponível).
- `gpurar-native compress/decompress` ganha `--algoritmo <nome|id>` (default
  continua alg2) e `--nivel`; `--motor auto|cpu|cuda` e `--workers`,
  `--progresso`, `--limite-mib` valem para todos.
- Novo subcomando genérico `gpurar-native codec` (compressão/descompressão de
  stream puro ou frame) e `--formato auto` para detectar extensão/magic
  (gzip, bz2, xz, lzma, zst, br, lz4, snappy, lzf, lzfse, Z, lzh, zpaq).
- `deflate/inflate/zip/unzip` continuam como atalhos; ZIP pode ganhar
  leitura/escrita de métodos bzip2 (12), LZMA (14) e Zstd (93) numa onda
  posterior, se houver demanda.
- CLI Python, daemon JSON-RPC e GUI Tauri expõem o mesmo catálogo (seletor de
  perfil/algoritmo) e passam a reportar `codec` e `nivel` no histórico.
- `.gpurar` antigo segue com default alg2; perfis “rápido” (LZ4), “equilibrado”
  (Zstd), “máximo” (LZMA2/PPMd) são adicionados na Onda 5.

### 4.4 Política de GPU por família

| Família | GPU | Estratégia |
|---|---|---|
| LZ rápido (LZ4, Snappy, LZF, FastLZ, LZAV, LZJB, Lizard, LZO) | **alta** | matching por hash em blocos/chunks, compressão e descompressão em lote; decodificação com prefix-sum de saídas; reutilizar a arquitetura do LZ77 CUDA atual |
| Entropia ANS/FSE/Huffman/rANS | **média–alta** | rANS intercalado já existe; tANS/FSE e Huffman em lote por bloco; stream único sequencial fica em CPU |
| BWT (bzip2) | **alta** | reaproveitar BWT prefix-doubling (CUB radix sort), MTF em blocos, RLE e Huffman do alg1/alg2; blocos bzip2 de 900 KiB |
| LZMA/LZMA2, Brotli, Zstd alto nível | baixa–média | range coder/contexto é sequencial; paralelizar por chunks/blocos e, opcionalmente, match finding; CPU é o caminho principal |
| LZW, LZH, PPMd, ZPAQ/CM | nenhuma | algoritmos sequenciais/dependentes de modelo; CPU-only, paralelismo apenas entre chunks (`workers`) |
| Filtros (BCJ, delta, shuffle, bit-pack, zigzag) | **alta** | banda de memória; GPU muito vantajosa em blobs grandes |

Regra: **CPU primeiro, GPU opcional**. Nenhuma onda é considerada bloqueada por
falta de kernel CUDA; quando houver GPU, a saída precisa ser byte-idêntica à do
CPU e testada em `tests/test_cuda_*.py` (pulando sem DLL/GPU).

### 4.5 Segurança e hardening

- Todo decoder novo entra em `native/fuzz_target.cpp` (dispatch por ID/linha de
  entrada) e no job `asan`/libFuzzer do `.github/workflows/fuzz.yml`.
- `tests/test_fuzz_nativo.py` ganha casos por codec: truncado, bit flips,
  comprimento mentido, cabeçalho com janela absurda, bombas de expansão
  declaradas/subdeclaradas, dicionário grande demais.
- Limites: saída total (`--limite-mib`), tamanho máximo de chunk, janela máxima
  por codec (Zstd/Brotli/LZMA/LZX), memória de dicionário/modelo (PPMd/ZPAQ) e
  tempo/iterações de parsing (ex.: profundidade de árvore Huffman).
- Nada de `dlopen` de caminho arbitrário: plugins só de diretório do pacote,
  com allowlist de nomes.

## 5. Ondas de implementação

Estimativas de ordem de grandeza para **um desenvolvedor**; ondas podem ser
paralelizadas entre codecs independentes. Cada onda termina com suíte verde,
benchmarks em `docs/resultados.md` e commit próprio.

| Onda | Foco | Codecs/entregas | GPU | Esforço estimado |
|---|---|---|---|---:|
| **0 — Fundação (concluída)** | registro, contrato e oráculos | `gpurar_codec_api.h`, tabela de IDs, `gpurar codecs`, mini-header de payload, harness de referência (zlib/bz2/lzma; oráculos externos opcionais), `THIRD_PARTY_NOTICES.md`, RLE, LZSS, LZRW, LZP, LZW/LZC, Huffman estático, Deflate raw, filtros delta/BCJ/shuffle (range/aritmético e módulo `gpurar_codecs` ficam nas Ondas 2–3) | filtros em GPU (opcional; adiado) | 1–2 semanas (feito) |
| **1 - LZ rápidos (concluída em CPU/frames + GPU em lote funcional)** | throughput e compatibilidade de frame | LZ4 block/frame + HC (legacy fora), Snappy raw/framing, LZF, FastLZ 1/2, LZAV (vendorizado), LZJB, LZFX (alias LZF), Lizard 10..19 (codewords LZ4); LZO/Faixa B fora; Lizard 20..49 e Density ficam para a Onda 2 | GPU em lote implementada para LZ4/Snappy/LZF/LZFX (funcional; mais lenta que CPU; auto=CPU, --motor cuda força) | 2-4 semanas (feito) |
| **2 — Modernos + entropia (concluída)** | FSE/tANS, frames e razão média | Zstd 1.5.7 vendorizado (frame RFC 8878, níveis 1..19/0=3), LZFSE/LZVN vendorizados (EOS validado), Density 0.14.2 vendorizado (Chameleon/Cheetah/Lion, 0=Cheetah; verificação de roundtrip + fallback), LZHAM 1.0.1 (domínio público, níveis 1..5/0=3, dicionário 1 MiB, build ANSI single-thread) e Lizard 2.2.0 níveis 20..49 (LIZv1/Huffman vendorizados; 10..19 próprios) | CPU-only nesta rodada (FSE/Zstd/LZFSE em GPU adiados) | 4-8 semanas (feito) |
| **3 - Alto razão (concluída)** | formatos de referência e modelagem | Brotli 1.1.0 (RFC 7932, níveis 1..11/0=6), LZMA SDK 24.09 em LZMA-alone (1..9/0=6), LZMA2 + container `.xz` próprio (1..9/0=6; CRC64/CRC32/SHA256 na leitura, multi-bloco e filtros Delta/BCJ x86 internos no decoder), bzip2 1.0.8 (1..9/0=9), PPMd var.I/Ppmd8 (1..5/0=3; header interno de 3 B) e libzpaq 7.15/ZPAQ nível 2 (1..5/0=3; interpretador NOJIT; blocos concatenados, rejeita lixo/bytes extras); todos vendorizados em `native/third_party/` (domínio público/MIT/BSD/Unlicense) | CPU-only nesta rodada | 6-12 semanas (feito) |
| **4 - Legado e contêineres (concluída em 2026-12-21, escopo Faixa A)** | interoperabilidade histórica | lhasa 0.4.0 (ISC) + codec 28 LZH/LHA (decoder -lh0..-lh7/lhx/lk7/lz4/lz5/lzs/pm0..pm2; encoder próprio LH5/LH0); `.Z`/LZW próprio; contêineres standalone próprios/APIs C para gzip, bzip2, xz, LZMA, Zstd, Brotli, LZ4 frame, LZFSE, .Z, ZPAQ e LZH (detecção por magic/`--formato auto`); CLI `container`/`tar`/`untar` (ustar + codecs, extração segura); leitura ZIP métodos 12/14/93 em Python e Rust | CPU-only (sem kernels novos) | 4-8 semanas (feito; CAB/7z opcionais fora desta rodada) |
| **5 - Produto e hardening (concluída em 2026-12-21)** | exposição e garantia de qualidade | `gpurar/codecs.py` (catálogo/chamadas nativas, perfis rapido/equilibrado/maximo); CLI Python/Python GUI/daemon e GUI Tauri com seletor de codec/perfil/nível/filtro, progresso/cancelamento nativo e limites; CLI Rust `--perfil`; benchmark comparativo com referências Python; wheel/sdist/release local validados; 17 suítes + fuzz/ASan | CPU-only nos codecs novos (cancelamento nativo via flag C) | 3-5 semanas (feito) |

### 5.1 Marcos de decisão (gates)

- **Gate 0**: alg1/alg2 byte-idênticos e arquivos antigos lidos por todos os
  testes; `gpurar codecs` lista o catálogo; harness de referência funcionando.
- **Gate 1**: pelo menos LZ4, Snappy e LZF interoperáveis com decoders de
  referência (ida e volta) e GPU opcional validada em pelo menos um deles.
- **Gate 2**: Zstd e LZFSE/LZVN interoperáveis com referências; FSE/tANS com
  testes de entropia/roundtrip; LZHAM opcional.
- **Gate 3**: LZMA2/xz, bzip2 e Brotli interoperáveis; PPMd/ZPAQ apenas
  roundtrip + fuzz (não há padrão externo obrigatório no escopo).
- **Gate 4**: cada formato de contêiner tem teste de magic, extração segura e
  limites; leitura de formatos legados não amplia superfície sem fuzz/ASan.
- **Gate 5**: release local com todos os artefatos, checksums, instaladores e
  suítes verdes (Python + Rust + fuzz).

Ordem de prioridade dentro de cada onda: codecs com maior ganho de razão ou
velocidade e maior demanda de interoperabilidade primeiro (LZ4/Snappy/Zstd/
LZMA2/bzip2/Brotli), legado e modelagem por último.

## 6. Riscos e mitigação

| Risco | Impacto | Mitigação |
|---|---|---|
| Escopo enorme (“todos os algoritmos”) atrasar entregas | alto | ondas independentes com gates; cada codec é entregue completo (CPU+testes+docs) antes do próximo; GPU não bloqueia |
| Status de patente mudar ou estar errado | alto | matriz com data/fonte; Faixa B só com decisão explícita; revisão jurídica antes de release comercial; excluir o que houver dúvida |
| Copiar código GPL por engano | alto | nenhuma lib GPL vendorizada; apenas clean-room ou licença permissiva; checagem de licença no CI (SPDX/revisão de `LICENSE`) |
| Incompatibilidade com formatos padrão | alto | oráculo de referência no harness (decodificar nossos bytes e codificar com referência para nós decodificarmos); testes de corpus fixos |
| Bomba de descompressão/memória (janela/dicionário) | alto | limites por codec + `--limite-mib`; fuzz/ASan; validação de tamanho antes de alocar |
| Tamanho do wheel/binário e startup | médio | módulo `gpurar_codecs` sob demanda/plugins; medir DLL e startup por onda; manter núcleo leve |
| Regressão em alg1/alg2/Deflate/ZIP | alto | testes de bytes congelados; alg1/alg2 intocados; suítes atuais como gate obrigatório |
| Kernel CUDA incorreto/instável | médio | CPU é referência; GPU só com saída byte-idêntica; fallback automático; testes CUDA pulam sem DLL/GPU |
| Manutenção de libs vendorizadas (CVEs) | médio | pin de versão + `THIRD_PARTY_NOTICES.md`; rodar fuzz/ASan; atualizar apenas com suíte completa |

## 7. Decisões tomadas e próximas

Decisões de **2026-12-20/21**: Onda 0 concluída primeiro; estratégia **híbrida** (próprio nos codecs simples/GPU + referência permissiva vendorizada nos complexos - usada em `lzav.h` MIT na Onda 1, Zstd/LZFSE/LZVN/Density/Lizard/LZHAM na Onda 2 e Brotli/LZMA SDK/bzip2/libzpaq na Onda 3); escopo **somente Faixa A** por enquanto (LZO clean-room e decoders LZX/MS-XCA ficam fora; contêineres legados só serão reavaliados na Onda 4). **Onda 1** concluída em CPU/frames em 2026-12-21 (GPU em lote de LZ4/Snappy/LZF/LZFX funcional, ainda mais lenta que o CPU; `--motor cuda` força e `auto` mantém CPU). **Onda 2** concluída em 2026-12-21 para **Zstd (17), LZFSE (24), LZVN (25), Density (27), LZHAM (26) e Lizard (10, níveis 20..49)**. **Onda 3** concluída em 2026-12-21 para **Brotli (18), LZMA (19), LZMA2/xz (20), bzip2 (21), PPMd (22) e ZPAQ (23)** (vendorizados em `native/third_party/`, CPU-only, testes/formato/CLI/fuzz/ASan ok). **Onda 4** concluída em 2026-12-21 para **LZH/LHA (28, lhasa ISC + encoder LH5/LH0 próprio), `.Z`, gzip, contêineres standalone (gzip/bzip2/xz/lzma/zstd/brotli/lz4/lzfse/.Z/zpaq/lzh), CLI container/tar/untar e leitura ZIP bzip2/LZMA/Zstd**; CAB/7z ficaram fora (LZX/MS-XCA Faixa B; 7z opcional adiado). Próxima decisão: **Onda 5** (produto/hardening) ou revisar/encerrar.

**Onda 5** concluída em 2026-12-21 para produto/hardening: wrapper Python
`gpurar/codecs.py`, comandos Python `codecs`/`codec`/`container`, perfis
`rapido`/`equilibrado`/`maximo` em CLI Rust/Python/daemon/GUI, cancelamento
cooperativo nativo, limites/progresso em ZIP/inflate, packaging wheel/sdist e
release local regenerada. Itens adiados: CAB/7z (LZX/MS-XCA Faixa B; 7z
avaliação futura) e kernels CUDA para codecs modernos.

**Backlog de hardening** concluído em 2026-12-21 (escolhido após a Onda 5):
paridade Python de `tar`/`untar` ustar (`gpurar/tarmod.py`, CLI/daemon/GUI),
sementes/mutações dos 11 contêineres no fuzz/ASan (`fuzz_target.cpp`) e nova
suíte `tests/test_hardening.py` (18ª). Itens ainda adiados: kernels CUDA para
codecs modernos, assinatura Authenticode/instaladores NSIS/MSI/Inno e
CAB/7z (Faixa B).

**Onda CUDA moderna 1 (LZVN 25 em lote)** concluída em 2026-12-21: GPU em
lote no `.gpurar` com decodificação paralela byte-idêntica (pointer jumping
4x, buffers persistentes) e compressão própria válida (kernel hash
sequencial por chunk para <=64 KiB e matcher LZ77+CUB para >64 KiB), `gpu=1`
no ID 25, CLI Rust/Python e testes CUDA/benchmark. Compressão GPU supera o
CPU em 32 KiB/64 KiB/1 MiB; descompressão GPU fica ~10-20% atrás do CPU;
stream ~5-9% maior em chunks pequenos. Escolha guiada por viabilidade: LZVN
é LZ simples e paralelizável; Zstd/Brotli/LZMA/LZHAM/PPMd/ZPAQ/Density têm
estágios sequenciais dominantes (FSE/range/modelo) e permanecem CPU-only,
sem promessa de aceleração GPU.

**Onda CUDA moderna 2 (filtros e CRC em GPU)** concluída em 2026-12-21:
filtros delta/shuffle4/BCJ x86 e CRC32/CRC64 em kernels CUDA com hooks nos
codecs modernos (filtros >=256 KiB) e em xz/LZMA2/CRC32 de chunks `.gpurar`.
CRC32/CRC64 têm ganho de 4,5-8,6x/5,3x; delta/BCJ leve ganho e shuffle mais
lento em buffer host por causa de H2D/D2H (ficam atrás de opt-in CUDA);
SHA-256 permanece CPU por ser sequencial.

**Onda CUDA moderna 3 (fusão de filtros/CRC no lote LZ)** concluída em
2026-12-21: filtros aplicados/revertidos no dispositivo dentro do lote LZ
(LZVN <=64 KiB na compressão; LZ4/Snappy/LZF/LZFX/LZVN na descompressão,
com delta/BCJ em lote e shuffle por job) e CRC32 de todos os chunks em um
kernel com descritores. 32 KiB GPU passou a ~324 MiB/s compressão e
461-502 MiB/s descompressão sem filtro (CPU 112/305); com filtros,
280-372 comp e 332-460 decomp.

**Onda CUDA moderna 4 (filtro fundido na compressão de todos os codecs LZ)**
concluída em 2026-12-21: LZ4/Snappy/LZF/LZFX e LZVN >64 KiB passam a filtrar
por chunk no dispositivo (`filtro_aplicar_chunks_dev`) e casar direto do
buffer de dispositivo (`gpurar_lz77_greedy_dev`), com uma única cópia D2H
dos bytes filtrados para montar o stream no host; LZVN <=64 KiB continua
sem cópia intermediária. Validação nova em `test_codecs_lz.py` (12 casos).
Em 32 KiB os quatro codecs LZ rápidos seguem limitados pelo matcher
LZ77+CUB (GPU ~5-8x mais lenta; auto mantém CPU), enquanto LZVN <=64 KiB
fica 3-4x mais rápido que o CPU.

**Onda CUDA moderna 5 (matcher/encoder sequencial em GPU para LZ4/Snappy/
LZF/LZFX <=64 KiB)** concluída em 2026-12-21: `k_encode_lz_chunks<ALG>`
substitui o CUB por encoder sequencial por chunk no dispositivo (hash 8192
buckets em shared, hash4, matches >=4, emissores LZ4/Snappy/LZF completos).
Em 32 KiB a compressão GPU supera o CPU nos quatro codecs (lz4 326-350,
snappy 305-331, lzf 351-390, lzfx 304-391 MiB/s); em 64 KiB LZF/LZFX e LZVN
seguem mais rápidos e LZ4/Snappy ficam atrás; >64 KiB seguem no CUB. Streams
~3-10% maiores.

**Onda CUDA moderna 6 (otimização de 64 KiB/razão)** concluída em
2026-12-21: split em 2 threads/bloco para Snappy/LZF/LZFX >32 KiB
(metades concatenadas no host, Snappy com varint único), LZ4 64 KiB com
16384 buckets em 1 thread e LZF/LZFX hash3. Em 64 KiB Snappy ficou em
246-262 MiB/s (CPU 232-288), LZF 236-277 (CPU 171-199), LZFX 252-295 (CPU
174-207), LZVN 182-198 (CPU 86-111) e LZ4 184-188 (CPU 186-235); em 32 KiB
a GPU segue 1,1-3,8x à frente. Testes de 32/64 KiB x 4 codecs x 4 filtros
(32 casos) em `test_codecs_lz.py`.

**Onda CUDA moderna 7 (razão do encoder GPU)** concluída em 2026-12-21:
atualização de hash dentro dos matches (passo 4), remoção do limite de 258
bytes em LZ4/LZVN e LZVN com 16384 buckets em 64 KiB. Streams GPU x CPU
(~4 MiB, none/delta): lz4 -4,4%/-3,2% (32 KiB) e -4,1%/-2,0% (64 KiB);
snappy -2,0%/-1,0% e 0,0%/+1,7%; lzf/lzfx -3,0%/-2,9% e -0,9%/-2,3%;
lzvn +0,1%/+2,9% e +0,1%/+3,1%. Em 32 KiB GPU 1,2-3,2x à frente; em
64 KiB LZF/LZFX/LZVN ~1,5-2x à frente e LZ4/Snappy ~1,2-1,5x atrás do
CPU.

**Onda CUDA moderna 8 (velocidade em 64 KiB)** concluída em 2026-12-21:
LZ4 64 KiB com split em 2 warps, tabela da 2ª metade pré-preenchida em
paralelo (4096 buckets, `atomicMax`) e merge no host; Snappy/LZF/LZFX com
metades em warps distintos. 64 KiB (CPU -> GPU, MiB/s, delta/BCJ/shuffle):
lz4 270->277 / 225->295 / 229->247; snappy 326->282 / 259->281 / 277->301;
lzf 230->362 / 196->311 / 190->289; lzfx 212->313 / 202->290 / 198->291;
lzvn 115->191 / 111->186 / 114->181. Streams 64 KiB (none/delta) vs CPU:
lz4 -3,6%/-1,6%, snappy 0,0%/+1,7%, lzf/lzfx -0,9%/-2,3%, lzvn +0,1%/+3,1%.

**Onda CUDA moderna 9 (velocidade do LZVN 64 KiB)** concluída em 2026-12-21:
LZVN 64 KiB com split em 2 warps, tabela da 2ª metade pré-preenchida em
paralelo e concatenação A sem EOS + B no host. Velocidade 64 KiB (CPU -> GPU,
MiB/s, delta/BCJ/shuffle): lzvn 132->281 / 100->282 / 112->255 (subiu de
~181-191; 2,1-2,8x o CPU); tamanhos 64 KiB (none/delta) vs CPU: +0,6%/+3,7%.

**Onda CUDA moderna 10 (descompressão em lote)** concluída em 2026-12-21:
tokenização CPU em paralelo para <=32 chunks + índice de tokens por bucket
de 64 B no fill + salto de raízes no pointer jumping + shuffle4 em lote num
único launch + D2H direto em grupos pequenos. Old -> new (4 MiB, 5 codecs x
4 filtros): 32 KiB 429->462 MiB/s (+8%), 64 KiB 392->412 (+5%), 1 MiB
256->411 (+61%; lz4 shuffle 263->423, snappy shuffle 237->444, lzf shuffle
191->409, lzvn none 257->411).

**Produto Python (codecs modernos/contêineres no CLI/daemon/GUI Tk)**
concluído em 2026-12-21: `codec`/`container` da CLI Python com
`--device/--motor`; GUI Tk com operações de codec (payload/frame) e contêiner
standalone, seletor de formato contêiner/TAR, checkbox de frame, lista de
algoritmos do catálogo, propagação de parâmetros para tar/untar e log
detalhado.

**Desktop Tauri (codecs modernos/contêineres/TAR)** concluído em 2026-12-21:
operações de codec (payload/frame), contêiner standalone e tar/untar no
backend Rust e na GUI, seletor de formato, checkbox de frame, catálogo
completo de algoritmos e detecção automática por extensão. `cargo test
--release` 3 ok e release regenerada.

**Assinatura Authenticode e instaladores Windows** concluídos em 2026-12-21:
release completa regenerada com Tauri NSIS (`gpu-rar_0.2.0_x64-setup.exe`,
2,57 MB), Tauri MSI/WiX (`gpu-rar_0.2.0_x64_en-US.msi`, 4,27 MB) e Inno Setup
7.1.1 (`gpurar-desktop-setup-0.2.0.exe`, 4,38 MB), além de wheel/ZIPs/
CHANGELOG/SHA256SUMS. Pipeline Authenticode validado com
`tools/testar_assinatura.ps1` em cópias de NSIS, MSI, Inno e
`gpurar-desktop.exe` (certificado self-signed temporário, signtool SHA256 +
timestamp, verificação por `Get-AuthenticodeSignature` e remoção do
certificado). A release local sai sem assinatura por não haver certificado de
CA no ambiente; definir `WINDOWS_CERT_PFX_BASE64`/`WINDOWS_CERT_PASSWORD` e
rodar `tools/gerar_release.ps1` assina os `.exe`/`.msi`. **CAB (MS-CAB) leitura NONE/MSZIP** concluída em 2026-12-21 (Faixa B parcial):
comando `uncab` (Python + Rust CLI/desktop) extrai `tcompTYPE_NONE` e
`tcompTYPE_MSZIP` (CK + Deflate raw por bloco CFDATA), rejeita Quantum/LZX e
multi-volume, valida offsets/nomes/limite; `tests/test_cab.py` cobre roundtrip,
reserve, erros e CLIs. 7z fase 1/2 entregue (2026-12-22): leitor/extrator via
LZMA SDK 24.09 (domínio público) com `native/un7z.c`, wrapper Python, CLI/ops
`un7z`, GUI/desktop e teste; codecs suportados Copy/LZMA/LZMA2/BCJ/Delta/PPMd7;
criptografado/codec não suportado rejeitado. Próximo passo possível: ampliar 7z
(mais coders/BCJ2/solid/cripto, se decidido) ou revisar a entrega.

## 8. Fontes consultadas (snapshot 2026-12-20)

- Unisys/LZW: patente US 4,558,302 expirada em 20/06/2003; homólogas
  expiradas em 2004 (Wikipedia “Lempel–Ziv–Welch”; Library of Congress
  “LZW Compression Encoding”).
- Zstandard: `LICENSE` BSD-3 e `PATENTS` com concessão perpétua/royalty-free
  (github.com/facebook/zstd); RFC 8878.
- Brotli: `LICENSE` MIT (github.com/google/brotli); RFC 7932.
- LZMA SDK: domínio público desde a v4.62 (2008), Igor Pavlov; especificação
  xz/LZMA (tukaani.org; 7-zip.org).
- PPMd: var.H/I de Dmitry Shkarin e código do 7-Zip em domínio público
  (notices do `pyppmd`/7-Zip).
- LZHAM: repositório `richgel999/lzham_codec` em domínio público (antes MIT).
- LZFSE/LZVN: `lzfse` (Apple), BSD-3-Clause.
- LZ4: `lz4/lz4` BSD-2-Clause; Snappy: BSD-3-Clause; LZF/liblzf: BSD-style.
- LZAV: licença MIT e declaração “patent free” do autor.
- ANS: Jarek Duda (publicação em domínio público, 2009); tentativas de patente
  de terceiros rejeitadas (EFF, 2018; cobertura da imprensa especializada).
- bzip2/BWT: licença BSD-like de Julian Seward; patentes históricas de
  block-sorting expiradas (meados dos anos 2010).
- Wikipedia “LZX”, “Cabinet (file format)”, “Lempel–Ziv–Welch” e “Lossless
  compression” para histórico e status dos formatos legados/proprietários.
