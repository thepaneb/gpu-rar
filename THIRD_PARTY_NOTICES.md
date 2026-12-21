# Avisos de terceiros

Este arquivo registra código e bibliotecas de terceiros eventualmente
distribuídos com o gpu-rar. Atualizado em **2026-12-21** (Fase 6, Onda 1).

## Código de terceiros vendorizado

| Componente | Versão | Arquivo(s) no repositório | Licença | Origem |
|---|---|---|---|---|
| **LZAV** (`lzav.h`, header-only) | 7.2 (formato 4, mref=5) | `native/third_party/lzav.h` | MIT (texto preservado no topo do header) | https://github.com/avaneev/lzav |

Copyright (c) 2023-2026 Aleksey Vaneev. O texto completo da licença MIT está
preservado no cabeçalho de `native/third_party/lzav.h`; o header é incluído por
`native/gpurar_core.cpp` (e, portanto, também por `native/gpurar_cuda.cu`) para
oferecer o codec LZAV (ID 7) em `native/gpurar_codecs_impl.h`.

## Implementações próprias (sem código de terceiros copiado)

- Onda 0: RLE PackBits, LZSS, LZW, LZRW1-like, LZP, Huffman canônico estático,
  filtros delta/BCJ x86/shuffle4 e wrapper Deflate — `native/gpurar_codecs_impl.h`.
- Onda 1: LZ4 block/frame/HC, Snappy raw/framing, LZF (e alias LZFX), FastLZ
  níveis 1/2, LZJB e Lizard/LZ5 níveis 10–19 (codewords LZ4) —
  `native/gpurar_codecs_lz_impl.h`, escritos a partir dos formatos/especificações
  públicos e validados contra as implementações de referência em
  `tests/test_codecs_lz.py` e, localmente, contra liblzf, FastLZ e Lizard.
- Nenhum código GPL/AGPL/CDDL foi copiado para o núcleo ou para os binários.

## Ferramentas usadas apenas em testes/desenvolvimento (não distribuídas)

- zlib (módulo `zlib` do Python) — oráculo do Deflate.
- Referências Python próprias em `tests/test_codecs.py` e
  `tests/test_codecs_lz.py` (sem código de terceiros copiado).
- Validação local opcional contra bibliotecas/oráculos externos (lz4, python-snappy,
  liblzf, FastLZ, Lizard compilados apenas em diretório temporário); não fazem
  parte do repositório nem dos artefatos distribuídos.
- Oráculos externos opcionais das próximas ondas (zstd, brotli, xz, bzip2,
  etc.) serão usados apenas como ferramentas de teste/CI; bibliotecas
  vendorizadas, quando houver, serão registradas aqui com versão, licença, URL
  e arquivo de origem.

## Licenças dos codecs planejados (referência; ver `docs/codecs-livres.md`)

Para as próximas ondas, a estratégia híbrida aprovada é vendorizar apenas sob
licenças permissivas (MIT/BSD/ISC/Apache-2.0/domínio público) em módulo
separado, com avisos preservados; nenhum código GPL/AGPL entra no núcleo ou nos
binários.
