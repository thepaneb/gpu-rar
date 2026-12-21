# Avisos de terceiros

Este arquivo registra código e bibliotecas de terceiros eventualmente
distribuídos com o gpu-rar. Atualizado em **2026-12-21** (Fase 6, Onda 2).

## Código de terceiros vendorizado

| Componente | Versão | Arquivo(s) no repositório | Licença | Origem |
|---|---|---|---|---|
| **LZAV** (`lzav.h`, header-only) | 7.2 (formato 4, mref=5) | `native/third_party/lzav.h` | MIT (texto preservado no topo do header) | https://github.com/avaneev/lzav |
| **Zstandard (Zstd)** | 1.5.7 | `native/third_party/zstd/zstd.c`, `zstd.h`, `zstd_errors.h`, `LICENSE`, `PATENTS` | BSD-3-Clause + concessão de patentes (`PATENTS`, texto preservado) | https://github.com/facebook/zstd |
| **LZFSE / LZVN** (Apple) | snapshot do branch `master` em 2026-12-21 | `native/third_party/lzfse/lzfse.h`, `lzfse_*.c/h`, `lzvn_*.c/h`, `LICENSE` | BSD-3-Clause (texto preservado em `LICENSE` e nos cabeçalhos) | https://github.com/lzfse/lzfse |
| **Density** (Centaurean) | 0.14.2 | `native/third_party/density/**` (fontes C de `algorithms/`, `buffers/`, `structure/`, `globals.*`, `density_api.h`, `LICENSE.md`) | BSD-3-Clause (texto preservado em `LICENSE.md` e nos cabeçalhos) | https://github.com/gpnuma/density |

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

## Implementações próprias (sem código de terceiros copiado)

- Onda 0: RLE PackBits, LZSS, LZW, LZRW1-like, LZP, Huffman canônico estático,
  filtros delta/BCJ x86/shuffle4 e wrapper Deflate - `native/gpurar_codecs_impl.h`.
- Onda 1: LZ4 block/frame/HC, Snappy raw/framing, LZF (e alias LZFX), FastLZ
  níveis 1/2, LZJB e Lizard/LZ5 níveis 10-19 (codewords LZ4) -
  `native/gpurar_codecs_lz_impl.h`, escritos a partir dos formatos/especificações
  públicos e validados contra as implementações de referência em
  `tests/test_codecs_lz.py` e, localmente, contra liblzf, FastLZ e Lizard.
- Onda 2: `native/gpurar_codecs_modern_impl.h` (colas/validações dos codecs
  modernos, níveis e limites) e `native/third_party/lzfse/gpurar_lzvn_decode.c`.
  Os algoritmos de Zstd, LZFSE/LZVN e Density são os fontes vendorizados acima.
- Nenhum código GPL/AGPL/CDDL foi copiado para o núcleo ou para os binários.

## Ferramentas usadas apenas em testes/desenvolvimento (não distribuídas)

- zlib (módulo `zlib` do Python) - oráculo do Deflate.
- Referências Python próprias em `tests/test_codecs.py`,
  `tests/test_codecs_lz.py` e `tests/test_codecs_modern.py` (sem código de
  terceiros copiado, exceto pacotes opcionais usados apenas como oráculo
  quando instalados).
- Validação local opcional contra bibliotecas/oráculos externos (lz4,
  python-snappy, liblzf, FastLZ, Lizard compilados apenas em diretório
  temporário; pacote Python `zstandard` usado como oráculo opcional do Zstd) -
  não fazem parte do repositório nem dos artefatos distribuídos.
- Oráculos externos opcionais das próximas ondas (brotli, xz, bzip2, etc.)
  serão usados apenas como ferramentas de teste/CI; bibliotecas vendorizadas,
  quando houver, serão registradas aqui com versão, licença, URL e arquivo de
  origem.

## Licenças dos codecs planejados (referência; ver `docs/codecs-livres.md`)

Para as próximas ondas, a estratégia híbrida aprovada é vendorizar apenas sob
licenças permissivas (MIT/BSD/ISC/Apache-2.0/domínio público) em módulo
separado, com avisos preservados; nenhum código GPL/AGPL entra no núcleo ou nos
binários. LZHAM (domínio público) e Lizard níveis 20..49 (BSD-2-Clause) estão
previstos, mas ainda não foram vendorizados/integrados nesta build.
