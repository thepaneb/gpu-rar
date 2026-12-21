# Avisos de terceiros

Este arquivo registra código e bibliotecas de terceiros eventualmente
distribuídos com o gpu-rar. Atualizado em **2026-12-21** (Fase 6, Ondas 2, 3, 4 e 5).

## Código de terceiros vendorizado

| Componente | Versão | Arquivo(s) no repositório | Licença | Origem |
|---|---|---|---|---|
| **LZAV** (`lzav.h`, header-only) | 7.2 (formato 4, mref=5) | `native/third_party/lzav.h` | MIT (texto preservado no topo do header) | https://github.com/avaneev/lzav |
| **Zstandard (Zstd)** | 1.5.7 | `native/third_party/zstd/zstd.c`, `zstd.h`, `zstd_errors.h`, `LICENSE`, `PATENTS` | BSD-3-Clause + concessão de patentes (`PATENTS`, texto preservado) | https://github.com/facebook/zstd |
| **LZFSE / LZVN** (Apple) | snapshot do branch `master` em 2026-12-21 | `native/third_party/lzfse/lzfse.h`, `lzfse_*.c/h`, `lzvn_*.c/h`, `LICENSE` | BSD-3-Clause (texto preservado em `LICENSE` e nos cabeçalhos) | https://github.com/lzfse/lzfse |
| **Density** (Centaurean) | 0.14.2 | `native/third_party/density/**` (fontes C de `algorithms/`, `buffers/`, `structure/`, `globals.*`, `density_api.h`, `LICENSE.md`) | BSD-3-Clause (texto preservado em `LICENSE.md` e nos cabeçalhos) | https://github.com/gpnuma/density |
| **Lizard** (LZ5) | 2.2.0 | `native/third_party/lizard/lizard_*.c/h`, `lizard_parser_*.h`, `entropy/*.c/h`, `LICENSE`, `README.md` | BSD-2-Clause (texto preservado em `LICENSE` e nos cabeçalhos) | https://github.com/inikep/lizard |
| **LZHAM** | 1.0.1 (`LZHAM_DLL_VERSION 0x1010`) | `native/third_party/lzham/include/lzham.h`, `lzhamcomp/**`, `lzhamdecomp/**`, `lzhamlib/lzham_lib.cpp`, `LICENSE` | Domínio público (`LICENSE`, texto preservado) | https://github.com/richgel999/lzham_codec |
| **Brotli** | 1.1.0 | `native/third_party/brotli/include/brotli/*.h`, `common/`, `dec/`, `enc/`, `LICENSE` | MIT (texto preservado em `LICENSE` e nos cabeçalhos) | https://github.com/google/brotli |
| **LZMA SDK / 7-Zip C** | 24.09 | `native/third_party/lzma/*.h` e fontes C selecionados (`LzmaEnc.c`, `LzmaDec.c`, `Lzma2Enc.c`, `Lzma2Dec.c`, `LzFind*.c`, `Ppmd8*.c`, `7zCrc*.c`, `XzCrc64*.c`, `Sha256*.c`, `Bra.c`, `Bra86.c`, `Delta.c`, `CpuArch.c`) | Domínio público (cabeçalhos de Igor Pavlov/Shkarin; ver cada arquivo) | https://github.com/ip7z/7zip |
| **bzip2** | 1.0.8 | `native/third_party/bzip2/blocksort.c`, `bz_huffman.c` (renomeado de `huffman.c`), `crctable.c`, `randtable.c`, `compress.c`, `decompress.c`, `bzlib.c`, headers, `LICENSE` | BSD-like bzip2 (texto preservado em `LICENSE`) | https://github.com/libarchive/bzip2 |
| **libzpaq / ZPAQ** | 7.15 (`libzpaq.h` 7.12) | `native/third_party/zpaq/libzpaq.cpp`, `libzpaq.h`, `COPYING` | Unlicense/domínio público; `divsufsort` embutido é MIT (ver `COPYING` e cabeçalho) | https://github.com/zpaq/zpaq |
| **lhasa** (liblhasa) | 0.4.0 (tag `v0.4.0`) | `native/third_party/lhasa/lib/**`, `COPYING` | ISC (texto preservado em `COPYING`) | https://github.com/fragglet/lhasa |

Detalhes de integração:

- **LZAV**: Copyright (c) 2023-2026 Aleksey Vaneev. O texto completo da licença
  MIT está preservado no cabeçalho de `native/third_party/lzav.h`; o header é
  incluído por `native/gpurar_core.cpp` (e, portanto, também por
  `native/gpurar_cuda.cu`) para oferecer o codec LZAV (ID 7) em
  `native/gpurar_codecs_impl.h` / `native/gpurar_codecs_lz_impl.h`.
- **Zstandard 1.5.7**: Copyright (c) Meta Platforms, Inc. and affiliates.
  `zstd.c` é o arquivo único (amalgamado) gerado a partir do upstream v1.5.7,
  com o include de `zstd.h` ajustado para o caminho local (`../zstd.h` →
  `zstd.h`); `LICENSE` (BSD-3-Clause) e `PATENTS` (concessão perpétua e
  gratuita de patentes desde a v1.0) estão preservados em
  `native/third_party/zstd/`. É incluído por `native/gpurar_core.cpp` para
  oferecer o codec Zstd (ID 17, níveis 1..19, frames RFC 8878) e serve como
  oráculo nos testes.
- **LZFSE / LZVN**: Copyright (c) 2015-2016 Apple Inc. Fontes C vendorizados
  sem alterações (exceto a remoção de `lzfse_main.c`, a CLI de exemplo, que
  não é distribuída); `LICENSE` (BSD-3-Clause) preservado. O único arquivo
  próprio é `native/third_party/lzfse/gpurar_lzvn_decode.c`, um wrapper fino
  sobre `lzvn_decode_base.c` que expõe `lzvn_decode_buffer` (a referência não
  fornece essa função) e valida EOS/consumo completo do stream. Oferecem os
  codecs LZFSE (ID 24) e LZVN (ID 25).
- **Density 0.14.2**: Copyright (c) 2013-2015 Guillaume Voirin (Centaurean).
  Fontes C de compressão/descompressão (Chameleon, Cheetah, Lion), buffers e
  cabeçalho vendorizados sem alterações; `LICENSE.md` (BSD-3-Clause)
  preservado. Em `native/gpurar_codecs_modern_impl.h`, o wrapper próprio
  valida o cabeçalho antes de chamar o vendor (a versão 0.14.2 faz
  `free(context)` com contexto nulo em certos headers inválidos), reserva
  margem extra de saída (o caminho lento do decoder não limita escritas de
  4 bytes; achado e coberto com ASan) e verifica o roundtrip na compressão,
  com fallback Lion→Cheetah→Chameleon (o Lion do vendor 0.14.2 não
  reconstruía o próprio stream em certos blocos grandes/mistos). O cabeçalho
  do corpo registra o algoritmo efetivo; o mini-header mantém o nível
  solicitado. Oferece o codec Density (ID 27, níveis 1=Chameleon,
  2=Cheetah, 3=Lion; 0=Cheetah).
- **Lizard 2.2.0**: Copyright (C) 2011-2016 Yann Collet e 2016-2017 Przemyslaw
  Skibinski. Fontes `lib/` vendorizados sem alterações (exceto a remoção de
  `lizard_frame*`, `xxhash/` e CLI/exemplos, não usados); `LICENSE`
  (BSD-2-Clause) preservado. O C vendorizado é compilado como C; em
  `entropy/huf.h` os símbolos HUF são renomeados para `NGEH_*`, evitando
  conflito com o Zstd. Os níveis 10..19 continuam na implementação própria
  em `native/gpurar_codecs_lz_impl.h` (codewords LZ4); os níveis 20..49
  (LIZv1 20..29 e LIZv1+Huffman 30..49) usam `Lizard_compress` e
  `Lizard_decompress_safe` vendorizados (ID 10).
- **LZHAM 1.0.1**: Copyright (c) 2009-2012 Richard Geldreich, Jr.; declaração
  de domínio público preservada em `LICENSE` e em `include/lzham.h`.
  Vendorizado o núcleo `lzhamcomp`/`lzhamdecomp`/`lzhamlib` (sem exemplos,
  CLI ou projeto DLL Windows), compilado com `LZHAM_ANSI_CPLUSPLUS=1`
  (caminho ANSI portável, sem threads internos; os chunks são paralelizados
  no core/CLI). Dois ajustes mínimos de portabilidade estão documentados no
  próprio fonte: remoção de um `#warning` em `lzham_core.h` (MSVC
  `/std:c++17` trata `#warning` como erro C1188) e `_msize` em
  `lzham_mem.cpp` no MSVC (já declarado em `<malloc.h>`). O wrapper em
  `native/gpurar_codecs_modern_impl.h` expõe o ID 26: níveis 1..5 =
  FASTEST..UBER (0=3), dicionário fixo 2^20 (1 MiB), `table_update_rate=0`
  (default), stream raw sem header zlib; o decoder usa
  `LZHAM_DECOMP_FLAG_OUTPUT_UNBUFFERED|COMPUTE_ADLER32` e valida bytes
  consumidos e adler32 (rejeita truncamentos e bytes extras).

- **Brotli 1.1.0**: Copyright (c) 2009, 2010, 2013-2016 by the Brotli Authors;
  `LICENSE` (MIT) preservado. Vendorizados `c/include/brotli/*.h`, `c/common`,
  `c/dec` e `c/enc` (fontes C) sem alterações; compilados como C. O wrapper
  em `native/gpurar_codecs_alto_impl.h` usa `BrotliEncoderCompress` e o
  decoder em streaming (`BrotliDecoderDecompressStream`) para rejeitar
  streams truncados ou com bytes extras. Oferece o codec Brotli (ID 18,
  níveis 1..11, 0=6, janela RFC 7932 lgwin=22, modo genérico).
- **LZMA SDK / 7-Zip 24.09**: arquivos C de Igor Pavlov (baseados em PPMd
  var.I de Dmitry Shkarin e range coder de Dmitry Subbotin), em domínio
  público conforme os cabeçalhos de cada fonte; vendorizados sem alterações
  funcionais (compilados com `Z7_ST`, modo single-thread determinístico, e
  sem os arquivos de threading/container 7z). Usados: LZMA-alone
  (`LzmaEncode`/`LzmaDecode`, header padrão de 13 bytes), LZMA2
  (`Lzma2Enc`/`Lzma2Decode`) e PPMd var.I (`Ppmd8`, ordem/memória no header
  interno de 3 bytes). O container `.xz` (header/bloco/index/footer, CRC64 na
  codificação e verificação None/CRC32/CRC64/SHA256 na decodificação, 1 bloco
  LZMA2 por chunk) e os wrappers são implementação própria em
  `native/gpurar_codecs_alto_impl.h`; CRC32/CRC64/SHA256 usam funções do
  mesmo SDK vendorizado (`7zCrc.c`, `XzCrc64.c`, `Sha256.c`). Oferece os
  codecs LZMA (ID 19), LZMA2/xz (ID 20) e PPMd (ID 22). O decoder xz
  aceita cadeias de ate 4 filtros: Delta (ID 3) e BCJ x86 (ID 4, com start
  offset opcional de 4 B) antes do LZMA2, aplicando os filtros inversos em
  ordem reversa (`Bra.c`/`Bra86.c`/`Delta.c` do SDK); filtros internos nao
  suportados sao rejeitados com erro claro. O encoder xz emite sempre um
  bloco LZMA2 puro com CRC64.
- **bzip2 1.0.8**: Copyright (C) 1996-2019 Julian R Seward; `LICENSE`
  (BSD-like) preservado. Vendorizados `blocksort.c`, `bz_huffman.c`
  (renomeado de `huffman.c` apenas para evitar colisão de nome de `.obj` com
  `brotli/dec/huffman.c` no build em lote; conteúdo inalterado),
  `crctable.c`, `randtable.c`, `compress.c`, `decompress.c`, `bzlib.c`,
  headers, sem alterações funcionais. Compressão via
  `BZ2_bzBuffToBuffCompress`; decodificação via API streaming
  `BZ2_bzDecompress*` com validação de `BZ_STREAM_END`, `avail_in==0` e
  sentinela de 1 byte (rejeita truncamentos e bytes extras). Oferece o codec
  bzip2 (ID 21, níveis 1..9, 0=9).
- **libzpaq / ZPAQ 7.15**: `libzpaq.cpp`/`libzpaq.h` de Matt Mahoney, em
  Unlicense/domínio público (com `divsufsort` MIT embutido, ver `COPYING`);
  vendorizados sem alterações, compilados com `NOJIT` (interpretador ZPAQL
  portável, sem memória executável) e `advapi32.lib` no Windows. A função
  `libzpaq::error` (que o próprio header documenta ser fornecida pelo
  aplicativo) é definida em `native/gpurar_core.cpp` para lançar
  `std::runtime_error` em vez de encerrar o processo. O wrapper usa `Reader`
  próprio e valida a assinatura de 13 bytes de cada bloco no início e entre
  blocos (posição lógica = bytes lidos menos o buffer interno do decoder),
  rejeitando lixo antes/depois e aceitando blocos ZPAQ válidos concatenados
  (inclusive com corpo total > 64 KiB). Oferece o codec ZPAQ (ID 23, níveis
  1..5, 0=3, bloco ZPAQ nível 2, `compressBlock`/`Decompresser`).

- **lhasa 0.4.0**: Copyright (c) 2011, 2012 Simon Howard; `COPYING` (ISC)
  preservado. Vendorizados sem alterações os fontes C de `lib/` (parsers de
  cabeçalho LHA level 0..3, leitor básico, decoders `-lh0-..-lh7-`, `-lhx-`,
  `-lk7-`, `-lz4-`, `-lz5-`, `-lzs-`, `-pm0-..-pm2-`, CRC16 e
  `lha_arch_unix.c`/`lha_arch_win32.c`), compilados como C. Usado pelo codec
  LZH/LHA (ID 28) e pelo contêiner standalone `lzh` em
  `native/gpurar_codecs_onda4_impl.h`; o wrapper pré-valida o cabeçalho (sem
  SFX/lixo inicial), exige um único arquivo regular, valida tamanho e CRC16 do
  decoder e rejeita múltiplos arquivos/bytes extras não-padding (aceita o
  terminador NUL padrão do LHA e padding 0x1A de arquivos PMarc). O
  codificador LH5/LH0 é implementação própria (sem código do lhasa).

## Implementações próprias (sem código de terceiros copiado)

- Onda 0: RLE PackBits, LZSS, LZW, LZRW1-like, LZP, Huffman canônico estático,
  filtros delta/BCJ x86/shuffle4 e wrapper Deflate - `native/gpurar_codecs_impl.h`.
- Onda 1: LZ4 block/frame/HC, Snappy raw/framing, LZF (e alias LZFX), FastLZ
  níveis 1/2, LZJB e Lizard/LZ5 níveis 10-19 (codewords LZ4) -
  `native/gpurar_codecs_lz_impl.h`, escritos a partir dos formatos/especificações
  públicos e validados contra as implementações de referência em
  `tests/test_codecs_lz.py` e, localmente, contra liblzf, FastLZ e Lizard.
- Onda 2: `native/gpurar_codecs_modern_impl.h` (colas/validações dos codecs
  modernos, níveis, limites e wrapper LZHAM) e
  `native/third_party/lzfse/gpurar_lzvn_decode.c`; os níveis 10..19 do
  Lizard continuam próprios em `native/gpurar_codecs_lz_impl.h`. Os
  algoritmos de Zstd, LZFSE/LZVN, Density e os níveis 20..49 do Lizard e
  LZHAM são os fontes vendorizados acima.
- Onda 3: `native/gpurar_codecs_alto_impl.h` (wrappers/validações de
  Brotli, LZMA, LZMA2, bzip2, PPMd e ZPAQ), container `.xz` próprio
  (header/bloco/index/footer/checksums) e header interno do PPMd; os
  algoritmos são os fontes vendorizados acima.
- Onda 4: `native/gpurar_codecs_onda4_impl.h` e
  `native/gpurar_container_api.h` (encoder LZH/LHA `-lh5-` com
  fallback `-lh0-`, decoder `-lh5-` próprio de fixtures e
  contêineres standalone, encoder/decoder `.Z`/LZW compress, wrapper
  gzip RFC 1952 e API C de contêineres) e `native/cli_rust/src/main.rs`
  (comandos `container`, `tar`/`untar` ustar e leitura ZIP métodos
  12/14/93); `gpurar/zipmod.py` lê os mesmos métodos extras.
- Nenhum código GPL/AGPL/CDDL foi copiado para o núcleo ou para os binários.

## Ferramentas usadas apenas em testes/desenvolvimento (não distribuídas)

- zlib (módulo `zlib` do Python) - oráculo do Deflate.
- Referências Python próprias em `tests/test_codecs.py`,
  `tests/test_codecs_lz.py`, `tests/test_codecs_modern.py` e
  `tests/test_codecs_alto.py` (sem código de terceiros copiado, exceto
  pacotes opcionais usados apenas como oráculo quando instalados).
- Validação local opcional contra bibliotecas/oráculos externos (lz4,
  python-snappy, liblzf, FastLZ, Lizard compilados apenas em diretório
  temporário; pacote Python `zstandard` usado como oráculo opcional do Zstd;
  DLL de referência completa do Lizard 2.2.0 com `entropy/` usada para
  validar os níveis 10..49 nos dois sentidos; módulos `lzma` e `bz2` da
  stdlib Python e pacote `brotli` usados como oráculos nos dois sentidos
  para LZMA/LZMA2/xz/bzip2/Brotli) - não fazem parte do repositório nem
  dos artefatos distribuídos.
- Oráculos externos opcionais das próximas ondas (brotli, xz, bzip2, etc.)
  serão usados apenas como ferramentas de teste/CI; bibliotecas vendorizadas,
  quando houver, serão registradas aqui com versão, licença, URL e arquivo de
  origem.

## Licenças dos codecs e formatos (referência; ver `docs/codecs-livres.md`)

Para as próximas ondas, a estratégia híbrida aprovada é vendorizar apenas sob
licenças permissivas (MIT/BSD/ISC/Apache-2.0/domínio público) em módulo
separado, com avisos preservados; nenhum código GPL/AGPL entra no núcleo ou nos
binários. Ondas 2, 3 e 4 entregaram Zstd/LZFSE/LZVN/Density/LZHAM/Lizard
20..49, Brotli/LZMA/LZMA2/bzip2/PPMd/ZPAQ e lhasa (LZH/LHA, ISC), além dos
contêineres/legados próprios; as ondas seguintes (produto/hardening) seguem a
mesma estratégia.
