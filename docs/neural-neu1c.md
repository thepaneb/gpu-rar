# NEUR1 / NEU1C (experimento neural sem perda)

Status: **experimento de pesquisa** (2026-12-21). Não é codec do `.gpurar` e não tem estabilidade garantida entre versões experimentais.

## Objetivo

Validar compressão **sem perda** com preditor neural adaptativo + codificação entrópica:

1. O modelo estima `P(byte | contexto)` para cada posição.
2. Um codificador aritmético/range coder codifica o byte real usando essas probabilidades.
3. A descompressão executa o mesmo modelo, na mesma ordem, com o mesmo estado inicial, e recupera os bytes exatos.

## Formatos

### NEUR1 (Python/torch, `gpurar/neural.py`, VER4)

Formato:

```text
magic(5) = "NEUR1"
ver(u8)  = 4
mode(u8) = 0 static | 1 adaptive
flags(u8)= bit0 mix (ordem-0/1/2) ligado
ctx(u8)
hidden(u8)
seed(u32le)
nbytes(u64le)
payload = range-coded bitstream (MSB-first, padded)
```

Modelo (VER5 atual):
- MLP 2 camadas com residual + LayerNorm, embeddings 24, hidden padrão 64, contexto padrão 16.
- Treino online por byte no modo `adaptive` (Adam manual, lr=0.01 com schedule linear 1.0->0.7).
- `mix` (padrão): mistura adaptativa por log-loss entre neural + ordem-0/1/2/3 + match (ordem-3), com gating por confiança do neural, máscara de match quando não há hit e calibração final SSE/APM em 2 estágios (média móvel da acurácia do símbolo mais provável; contexto match-hit x bucket de confiança e depois hash de ordem-2 x bucket).
- Flags: bit 0 = mix.

Observação: mudanças no treino/mixer alteram o bitstream adaptativo (experimental; sem garantia de compatibilidade entre revisões experimentais além da versão/magic).

### NEU1C (C, `native/neural1.c`, VER1)

Formato:

```text
magic(6) = "NEU1C\0"
ver(u8)  = 1
mode(u8) = 0 static | 1 adaptive
ctx(u8)
hidden(u8)
seed(u32le)
nbytes(u64le)
payload = range-coded bitstream (MSB-first, padded)
```

Modelo (VER1):
- MLP 2 camadas em ponto fixo Q15/int16 (emb 16, hidden padrão 64, ctx padrão 16).
- Treino online Adagrad em ponto fixo no modo `adaptive`.
- Mistura ordem-0 simples nas frequências.
- Range coder inteiro 32-bit.

## Determinismo

- O bitstream é determinístico para a **mesma implementação, mesmos parâmetros e mesmos bytes**.
- NEUR1 depende do ambiente Python/torch para numerics do treino; não é garantia cross-platform.
- NEU1C (ponto fixo/integer) tem golden vector fixo em `tests/test_neural.py` e `tests/test_codecs.py` (decode também via codec 31 do core). O exe `neural1c` recompilado do fonte atual produz bitstream idêntico ao core para os mesmos parâmetros.

## Interop atual

- Python consegue chamar o binário C: `compress_neural_c` / `decompress_neural_c` / `is_neural_c_blob`.
- Não há paridade de bitstream entre NEUR1 e NEU1C (formatos/modelos diferentes).

## Benchmark rápido (2 KB, CPU)

| caso | Python NEUR1 | C NEU1C | zlib -9 |
|---|---:|---:|---:|
| texto repetitivo | 132 B (15,00x) 1,59s/1,57s | 967 B (2,05x) 0,40s/0,36s | 60 B (33,00x) |
| log repetitivo | 231 B (8,87x) | 1675 B (1,22x) | 78 B (26,26x) |
| código repetitivo | 360 B (3,90x) | 1130 B (1,24x) | 112 B (12,54x) |
| JSON repetitivo | 132 B (12,95x) | 982 B (1,74x) | 61 B (28,03x) |
| aleatório 256 B | 304 B (0,84x) | 346 B (0,74x) | 267 B (0,96x) |

Leitura: NEUR1 demonstra potencial de ratio em dados previsíveis; C é muito mais rápido, mas o modelo fixo ainda precisa de qualidade/paridade. zlib segue muito superior no custo total.

### Variantes de modelo (`--variante`)

Presets de `ctx`/`hidden` por necessidade, medidos em 2 KB / 1 KB com `mix=True`
(`--ctx/--hidden` explícitos sobrepõem):

| variante | ctx/hidden | melhor para | ratio medido |
|---|---|---|---|
| `equilibrado` (default) | 16/64 | geral | texto 17,68x, log 12,19x, código 5,26x, JSON 15,41x, binário 3,16x |
| `texto` | 64/128 | texto longo | texto 18,33x |
| `log` | 32/64 | logs | log 13,30x, JSON 15,55x |
| `rapido` | 8/32 | velocidade/binário | binário 3,35x, log 13,30x |

Nenhuma variante domina todas as categorias: `texto` é a melhor em texto, mas cai em log
(9,57x); `rapido` é a mais leve e boa em binário.

## Status (2026-12-23)

- NEU1C integrado como codec experimental id 31 (`neural1c`) no core/wrapper.
- Golden vector NEU1C + paridade exe/core validados.
- NEUR1: mixer confidence-gated + LR schedule (1.0->0.7) deu ganho vs baseline anterior; lr=0.02/0.005, 2 passos/byte e betas 0.999 pioraram no benchmark pequeno.

## Próximos passos (roadmap)

1. Núcleo C/Rust com matemática de ponto fixo totalmente especificada e testes de paridade (ampliar vetores).
2. Mixer aprendido (estilo context mixing) + especialistas ordem-n/hash/match/repeat.
3. Quantização controlada e execução rápida (C/Rust; GPU só quando justificar).
4. Integração opcional como codec experimental no `.gpurar` (sem afetar codecs padrão).
5. Pré-treino pequeno + adaptação online (deltas compactos).

## Plano VER6 (concluído em 2026-12-23)

- [x] **Formato**: VER6 no encoder; decoder aceita VER5/VER6 (gate de versão).
- [x] **Match model com confiança por run** (mixer v2): o especialista de match agora
  guarda `(predição, acertos consecutivos)` e sobe a confiança com o run
  (`min(0.95, 0.62 + 0.08*run)`), atualizado igual no encoder e decoder.
- [x] **Especialista de run** no mixer (mascarado quando não há repetição real).
- [x] **`--steps N`** (1..4, EXPERIMENTAL): passos de treino por byte, gravados nos
  bits 4-5 do campo `flags` (default 1; 2+ não ganhou no benchmark).
- [x] **Golden vectors**: NEUR1 VER6 em `tests/test_neural.py`; NEU1C em
  `tests/test_neural.py` e `tests/test_codecs.py` (decode via codec 31).
- [x] **Política de compat**: NEUR1 é experimental; o gate aceita VER5/VER6, mas
  blobs antigos não são garantidos quando modelo/mixer mudam (o golden vector pina
  o comportamento atual). NEU1C VER1 é estável via golden/core.
- [x] **Variantes de modelo por necessidade**: `--variante equilibrado|texto|log|rapido`
  (presets de ctx/hidden); o default segue `equilibrado` (16/64) porque nenhuma
  variante domina todas as categorias.
- [x] **SSE/APM em 2 estágios**: calibração da probabilidade final pela acurácia do
  símbolo mais provável (match-hit x bucket de confiança; depois hash de ordem-2 x
  bucket), atualizada igual no encoder e decoder.
- [x] **Validação final**: `test_neural`, `test_codecs`, `test_7z`, `test_cab` e
  `test_produto` verdes; benchmark fixo sem regressão >2%.

Resultado do VER6 no benchmark (2 KB / 1 KB, default): texto 17,68x, log 12,19x,
código 5,26x, JSON 15,41x, binário 3,16x (antes do VER6: 16,92/11,07/4,82/14,87/1,84).

Benchmark fixo usado como critério (>2% de regressão): texto, log, código, JSON,
binário e aleatório (2 KB / 1 KB).
