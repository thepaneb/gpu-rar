# Avisos de terceiros

Este arquivo registra código e bibliotecas de terceiros eventualmente
distribuídos com o gpu-rar. Atualizado em **2026-12-20** (Fase 6, Onda 0).

## Código de terceiros vendorizado

**Nenhum** até a Fase 6/Onda 0. Os codecs entregues na Onda 0 (RLE PackBits,
LZSS, LZW, LZRW1-like, LZP, Huffman canônico estático e o wrapper Deflate
sobre o core já existente) e os filtros (delta, BCJ x86, shuffle4) são
implementações próprias em `native/gpurar_codecs_impl.h`/`native/gpurar_core.cpp`,
a partir de especificações e algoritmos livres ou de patentes expiradas.

## Ferramentas usadas apenas em testes/desenvolvimento (não distribuídas)

- zlib (via módulo `zlib` do Python) — oráculo do Deflate.
- Referências Python próprias em `tests/test_codecs.py` (sem código de
  terceiros copiado).
- Oráculos externos opcionais das próximas ondas (zstd, lz4, brotli, xz,
  bzip2, etc.) serão usados apenas como ferramentas de teste/CI; bibliotecas
  vendorizadas, quando houver, serão registradas aqui com versão, licença, URL
  e arquivo de origem.

## Licenças dos codecs planejados (referência; ver `docs/codecs-livres.md`)

Nenhuma biblioteca de terceiros é linkada nos binários nesta onda. Para as
próximas ondas, a estratégia híbrida aprovada é vendorizar apenas sob licenças
permissivas (MIT/BSD/ISC/Apache-2.0/domínio público) em módulo separado, com
avisos preservados; nenhum código GPL/AGPL entra no núcleo ou nos binários.
