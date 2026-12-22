/*
 * NEUR1C - experimento de compressao sem perda com preditor neural + range coder.
 * Nucleo C deterministico (ponto fixo Q15), sem dependencias.
 *
 * Formato (VER=1):
 *   magic(6)="NEU1C\\0" ver(u8)=1 mode(u8) ctx(u8) hidden(u8) seed(u32le) nbytes(u64le) payload
 *
 * Modos:
 *   0 = static   (pesos fixos pela seed)
 *   1 = adaptive (SGD online por byte, deterministico)
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC "NEU1C\0"
#define MAGIC_LEN 6
#define VER 1
#define VOCAB 256
#define EMB_DIM 16
#define SCALE_FREQ 4096

typedef struct {
    uint32_t low;
    uint32_t high;
    uint32_t pending_bits;
    uint8_t *out;
    size_t out_len;
    size_t out_cap;
} RangeEnc;

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
    uint32_t low;
    uint32_t high;
    uint32_t code;
    uint8_t bitbuf;
    int bitcount;
} RangeDec;

typedef struct {
    int ctx;
    int hidden;
    int mode;
    uint32_t seed;
    /* parametros */
    int16_t *emb;   /* VOCAB * EMB_DIM */
    int16_t *w1;    /* hidden * (ctx*EMB_DIM) */
    int16_t *b1;    /* hidden */
    int16_t *w2;    /* hidden * hidden */
    int16_t *b2;    /* hidden */
    int16_t *w3;    /* VOCAB * hidden */
    int16_t *b3;    /* VOCAB */
    /* acumuladores Adagrad (uint32) */
    uint32_t *a_emb; uint32_t *a_w1; uint32_t *a_b1; uint32_t *a_w2; uint32_t *a_b2; uint32_t *a_w3; uint32_t *a_b3;
} Model;

static void die(const char *msg) {
    fprintf(stderr, "erro: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) die("memoria insuficiente");
    return p;
}

static uint32_t rng_next(uint32_t *s) {
    /* xorshift32 deterministico */
    uint32_t x = *s;
    if (x == 0) x = 0x6d2b79f5u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static int16_t rand_q15(uint32_t *s, int scale) {
    /* valor pequeno em Q15 */
    int32_t v = (int32_t)(rng_next(s) & 0xFFFF) - 32768;
    v = (v * scale) / 32768;
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    return (int16_t)v;
}

static int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* tanh aproximado em Q15. entrada e saida em Q15. */
static int16_t tanh_q15(int32_t x) {
    /* clamp para evitar overflow */
    if (x > 2 * 32768) return 32767;
    if (x < -2 * 32768) return -32767;
    /* aproximação racional: tanh(x) ~= x*(27+x^2)/(27+9*x^2), x em [-3,3] */
    int64_t x2 = ((int64_t)x * x) >> 15; /* Q15 */
    int64_t num = ((int64_t)x * (27 * 32768 + x2)) >> 15;
    int64_t den = 27 * 32768 + 9 * x2;
    int32_t y = (int32_t)((num * 32768) / den);
    return (int16_t)clamp_i32(y, -32767, 32767);
}

/* exp aproximado para diferença de logits (Q15). Entrada <= 0 recomendada.
 * Retorna peso em Q16 (>=1). */
static uint32_t exp_q15_approx(int32_t x_q15) {
    /* clamp: diferenças muito negativas viram peso mínimo */
    if (x_q15 <= -10 * 32768) return 1;
    if (x_q15 > 0) x_q15 = 0;
    /* aproxima exp(x) por taylor limitado em ponto fixo Q15 */
    /* x_q15 é Q15 (1.0 = 32768) */
    int32_t x = x_q15;
    /* q = 32768 + x + x^2/2 + x^3/6 + x^4/24 em Q15 */
    int64_t x2 = ((int64_t)x * x) >> 15;
    int64_t x3 = (x2 * x) >> 15;
    int64_t x4 = (x2 * x2) >> 15;
    int64_t q = 32768 + x + (x2 / 2) + (x3 / 6) + (x4 / 24);
    if (q < 1) q = 1;
    return (uint32_t)q; /* Q15 */
}

static void enc_put_bit(RangeEnc *e, int bit) {
    if (e->out_len >= e->out_cap) {
        size_t nc = e->out_cap ? e->out_cap * 2 : 1024;
        uint8_t *n = (uint8_t *)realloc(e->out, nc);
        if (!n) die("memoria insuficiente");
        e->out = n;
        e->out_cap = nc;
    }
    e->out[e->out_len++] = (uint8_t)(bit & 1);
}

static void enc_output_bit(RangeEnc *e, int bit) {
    enc_put_bit(e, bit);
    int pb = 1 - bit;
    while (e->pending_bits > 0) {
        enc_put_bit(e, pb);
        e->pending_bits--;
    }
}

static void enc_symbol(RangeEnc *e, const uint32_t *freq, int sym) {
    uint32_t total = 0;
    uint32_t cum_lo = 0;
    for (int i = 0; i < VOCAB; i++) {
        if (i < sym) cum_lo += freq[i];
        total += freq[i];
    }
    uint32_t cum_hi = cum_lo + freq[sym];
    uint64_t rng = (uint64_t)e->high - (uint64_t)e->low + 1ull;
    e->high = e->low + (uint32_t)((rng * cum_hi) / total) - 1;
    e->low  = e->low + (uint32_t)((rng * cum_lo) / total);
    for (;;) {
        if (e->high < 0x80000000u) {
            enc_output_bit(e, 0);
        } else if (e->low >= 0x80000000u) {
            enc_output_bit(e, 1);
            e->low -= 0x80000000u;
            e->high -= 0x80000000u;
        } else if (e->low >= 0x40000000u && e->high < 0xC0000000u) {
            e->pending_bits++;
            e->low -= 0x40000000u;
            e->high -= 0x40000000u;
        } else {
            break;
        }
        e->low = (e->low << 1) & 0xFFFFFFFFu;
        e->high = ((e->high << 1) | 1u) & 0xFFFFFFFFu;
    }
}

static void enc_finish(RangeEnc *e, uint8_t **payload, size_t *payload_len) {
    e->pending_bits++;
    if (e->low < 0x40000000u) enc_output_bit(e, 0);
    else enc_output_bit(e, 1);
    size_t nbytes = (e->out_len + 7) / 8;
    uint8_t *out = (uint8_t *)xmalloc(nbytes ? nbytes : 1);
    memset(out, 0, nbytes);
    for (size_t i = 0; i < e->out_len; i++) {
        if (e->out[i]) out[i / 8] |= (uint8_t)(1u << (7 - (i % 8)));
    }
    *payload = out;
    *payload_len = nbytes;
}

static int dec_read_bit(RangeDec *d) {
    if (d->bitcount == 0) {
        d->bitbuf = (d->pos < d->len) ? d->data[d->pos++] : 0;
        d->bitcount = 8;
    }
    d->bitcount--;
    return (d->bitbuf >> d->bitcount) & 1;
}

static void dec_init(RangeDec *d, const uint8_t *data, size_t len) {
    d->data = data; d->len = len; d->pos = 0;
    d->low = 0; d->high = 0xFFFFFFFFu; d->code = 0;
    d->bitbuf = 0; d->bitcount = 0;
    for (int i = 0; i < 32; i++) d->code = ((d->code << 1) | (uint32_t)dec_read_bit(d)) & 0xFFFFFFFFu;
}

static int dec_symbol(RangeDec *d, const uint32_t *freq) {
    uint32_t total = 0;
    for (int i = 0; i < VOCAB; i++) total += freq[i];
    uint64_t rng = (uint64_t)d->high - (uint64_t)d->low + 1ull;
    uint32_t offset = (uint32_t)((((uint64_t)(d->code - d->low) + 1ull) * total - 1ull) / rng);
    uint32_t cum = 0;
    int sym = VOCAB - 1;
    for (int i = 0; i < VOCAB; i++) {
        if (cum + freq[i] > offset) { sym = i; break; }
        cum += freq[i];
    }
    uint32_t cum_lo = cum;
    uint32_t cum_hi = cum_lo + freq[sym];
    d->high = d->low + (uint32_t)((rng * cum_hi) / total) - 1;
    d->low  = d->low + (uint32_t)((rng * cum_lo) / total);
    for (;;) {
        if (d->high < 0x80000000u) {
            /* nada */
        } else if (d->low >= 0x80000000u) {
            d->low -= 0x80000000u; d->high -= 0x80000000u; d->code -= 0x80000000u;
        } else if (d->low >= 0x40000000u && d->high < 0xC0000000u) {
            d->low -= 0x40000000u; d->high -= 0x40000000u; d->code -= 0x40000000u;
        } else {
            break;
        }
        d->low = (d->low << 1) & 0xFFFFFFFFu;
        d->high = ((d->high << 1) | 1u) & 0xFFFFFFFFu;
        d->code = ((d->code << 1) | (uint32_t)dec_read_bit(d)) & 0xFFFFFFFFu;
    }
    return sym;
}

static void model_init(Model *m, int ctx, int hidden, uint32_t seed, int mode) {
    memset(m, 0, sizeof(*m));
    m->ctx = ctx; m->hidden = hidden; m->mode = mode; m->seed = seed;
    m->emb = (int16_t *)xmalloc(sizeof(int16_t) * VOCAB * EMB_DIM);
    m->w1  = (int16_t *)xmalloc(sizeof(int16_t) * hidden * ctx * EMB_DIM);
    m->b1  = (int16_t *)xmalloc(sizeof(int16_t) * hidden);
    m->w2  = (int16_t *)xmalloc(sizeof(int16_t) * hidden * hidden);
    m->b2  = (int16_t *)xmalloc(sizeof(int16_t) * hidden);
    m->w3  = (int16_t *)xmalloc(sizeof(int16_t) * VOCAB * hidden);
    m->b3  = (int16_t *)xmalloc(sizeof(int16_t) * VOCAB);
    m->a_emb = (uint32_t *)xmalloc(sizeof(uint32_t) * VOCAB * EMB_DIM);
    m->a_w1  = (uint32_t *)xmalloc(sizeof(uint32_t) * hidden * ctx * EMB_DIM);
    m->a_b1  = (uint32_t *)xmalloc(sizeof(uint32_t) * hidden);
    m->a_w2  = (uint32_t *)xmalloc(sizeof(uint32_t) * hidden * hidden);
    m->a_b2  = (uint32_t *)xmalloc(sizeof(uint32_t) * hidden);
    m->a_w3  = (uint32_t *)xmalloc(sizeof(uint32_t) * VOCAB * hidden);
    m->a_b3  = (uint32_t *)xmalloc(sizeof(uint32_t) * VOCAB);
    memset(m->a_emb,0,sizeof(uint32_t)*VOCAB*EMB_DIM);
    memset(m->a_w1,0,sizeof(uint32_t)*hidden*ctx*EMB_DIM);
    memset(m->a_b1,0,sizeof(uint32_t)*hidden);
    memset(m->a_w2,0,sizeof(uint32_t)*hidden*hidden);
    memset(m->a_b2,0,sizeof(uint32_t)*hidden);
    memset(m->a_w3,0,sizeof(uint32_t)*VOCAB*hidden);
    memset(m->a_b3,0,sizeof(uint32_t)*VOCAB);
    uint32_t s = seed;
    for (int i = 0; i < VOCAB * EMB_DIM; i++) m->emb[i] = rand_q15(&s, 2048);
    for (int i = 0; i < hidden * ctx * EMB_DIM; i++) m->w1[i] = rand_q15(&s, 1024);
    for (int i = 0; i < hidden; i++) m->b1[i] = 0;
    for (int i = 0; i < hidden * hidden; i++) m->w2[i] = rand_q15(&s, 1024);
    for (int i = 0; i < hidden; i++) m->b2[i] = 0;
    for (int i = 0; i < VOCAB * hidden; i++) m->w3[i] = 0; /* começa neutro */
    for (int i = 0; i < VOCAB; i++) m->b3[i] = 0;
}

static void model_free(Model *m) {
    free(m->emb); free(m->w1); free(m->b1); free(m->w2); free(m->b2); free(m->w3); free(m->b3);
    free(m->a_emb); free(m->a_w1); free(m->a_b1); free(m->a_w2); free(m->a_b2); free(m->a_w3); free(m->a_b3);
    memset(m, 0, sizeof(*m));
}

static void forward_logits(const Model *m, const uint8_t *ctx_buf, int32_t *logits, int16_t *x0, int16_t *h1, int16_t *h2) {
    int in_dim = m->ctx * EMB_DIM;
    for (int c = 0; c < m->ctx; c++) {
        const int16_t *e = m->emb + (int)ctx_buf[c] * EMB_DIM;
        memcpy(x0 + c * EMB_DIM, e, sizeof(int16_t) * EMB_DIM);
    }
    for (int j = 0; j < m->hidden; j++) {
        int32_t acc = (int32_t)m->b1[j] << 7; /* escala */
        const int16_t *row = m->w1 + j * in_dim;
        for (int i = 0; i < in_dim; i++) acc += (int32_t)row[i] * (int32_t)x0[i];
        /* acc é Q30; reduz para Q15 */
        h1[j] = tanh_q15((int32_t)(acc >> 15));
    }
    for (int j = 0; j < m->hidden; j++) {
        int32_t acc = (int32_t)m->b2[j] << 7;
        const int16_t *row = m->w2 + j * m->hidden;
        for (int i = 0; i < m->hidden; i++) acc += (int32_t)row[i] * (int32_t)h1[i];
        int16_t z2 = tanh_q15((int32_t)(acc >> 15));
        int32_t sum = (int32_t)h1[j] + (int32_t)z2;
        h2[j] = (int16_t)clamp_i32(sum, -32767, 32767);
    }
    for (int o = 0; o < VOCAB; o++) {
        int32_t acc = (int32_t)m->b3[o] << 7;
        const int16_t *row = m->w3 + o * m->hidden;
        for (int i = 0; i < m->hidden; i++) acc += (int32_t)row[i] * (int32_t)h2[i];
        logits[o] = acc >> 7; /* Q15-ish logits */
    }
}

static void logits_to_freq(const int32_t *logits, uint32_t *freq, const uint32_t *aux_counts) {
    int32_t maxl = logits[0];
    for (int i = 1; i < VOCAB; i++) if (logits[i] > maxl) maxl = logits[i];
    uint64_t sum = 0;
    uint32_t w[VOCAB];
    for (int i = 0; i < VOCAB; i++) {
        w[i] = exp_q15_approx(logits[i] - maxl);
        sum += w[i];
    }
    if (sum == 0) sum = 1;
    uint64_t aux_sum = 0;
    if (aux_counts) for (int i = 0; i < VOCAB; i++) aux_sum += aux_counts[i];
    if (aux_sum == 0) aux_sum = 1;
    uint32_t total = 0;
    for (int i = 0; i < VOCAB; i++) {
        /* mistura: 70% neural + 30% ordem-0 */
        uint64_t pn = ((uint64_t)w[i] * 1000) / sum;
        uint64_t pa = aux_counts ? (((uint64_t)aux_counts[i] * 1000) / aux_sum) : pn;
        uint64_t pm = (pn * 70 + pa * 30) / 100;
        uint32_t f = (uint32_t)((pm * (SCALE_FREQ - VOCAB)) / 1000) + 1;
        freq[i] = f;
        total += f;
    }
    int32_t diff = (int32_t)SCALE_FREQ - (int32_t)total;
    int best = 0;
    for (int i = 1; i < VOCAB; i++) if (freq[i] > freq[best]) best = i;
    int32_t nv = (int32_t)freq[best] + diff;
    if (nv < 1) nv = 1;
    freq[best] = (uint32_t)nv;
}

static uint32_t isqrt_u32(uint32_t x) {
    if (x == 0) return 0;
    uint32_t r = (uint32_t)sqrt((double)x);
    if ((uint64_t)r * r > x) r--;
    while ((uint64_t)(r + 1) * (r + 1) <= x) r++;
    return r;
}

static inline void adagrad_apply(int16_t *w, uint32_t *a, int32_t grad_q15) {
    if (grad_q15 == 0) return;
    int32_t g = grad_q15;
    if (g > 32767) g = 32767;
    if (g < -32767) g = -32767;
    uint32_t gg = (uint32_t)((int32_t)g * (int32_t)g); /* Q30-ish magnitude */
    uint64_t acc = (uint64_t)(*a) + gg;
    if (acc > 0xFFFFFFFFu) acc = 0xFFFFFFFFu;
    *a = (uint32_t)acc;
    uint32_t denom = isqrt_u32(*a) + 256; /* evita divisão por zero */
    /* lr base 1024 (~0.031 em Q15) / sqrt(acc) */
    int32_t delta = (g * 1024) / (int32_t)denom;
    int32_t nw = (int32_t)(*w) - delta;
    *w = (int16_t)clamp_i32(nw, -32767, 32767);
}

static void train_step(Model *m, const uint8_t *ctx_buf, int target, const int32_t *logits,
                       const int16_t *x0, const int16_t *h1, const int16_t *h2) {
    /* gradiente de cross-entropy no logits (softmax approx), em Q15 */
    uint32_t freq[VOCAB];
    logits_to_freq(logits, freq, NULL);
    int16_t g[VOCAB];
    for (int i = 0; i < VOCAB; i++) {
        int32_t p = (int32_t)(((uint64_t)freq[i] * 32768) / SCALE_FREQ);
        g[i] = (int16_t)(p - (i == target ? 32768 : 0));
    }
    int in_dim = m->ctx * EMB_DIM;
    /* grad w3/b3 e h2 */
    int32_t gh2[512];
    if (m->hidden > 512) die("hidden grande demais");
    for (int i = 0; i < m->hidden; i++) gh2[i] = 0;
    for (int o = 0; o < VOCAB; o++) {
        int16_t go = g[o];
        adagrad_apply(&m->b3[o], &m->a_b3[o], go);
        int16_t *row = m->w3 + o * m->hidden;
        uint32_t *arow = m->a_w3 + o * m->hidden;
        for (int i = 0; i < m->hidden; i++) {
            gh2[i] += ((int32_t)go * (int32_t)row[i]) >> 15;
            int32_t gradw = ((int32_t)go * (int32_t)h2[i]) >> 15;
            adagrad_apply(&row[i], &arow[i], gradw);
        }
    }
    /* residual: gh1 = gh2 + grad through h1 path */
    int32_t gh1[512];
    for (int i = 0; i < m->hidden; i++) gh1[i] = gh2[i];
    for (int i = 0; i < m->hidden; i++) {
        int32_t t2 = (int32_t)h2[i] - (int32_t)h1[i];
        int32_t dt = 32768 - ((t2 * t2) >> 15);
        if (dt < 0) dt = 0;
        gh2[i] = (gh2[i] * dt) >> 15;
    }
    for (int j = 0; j < m->hidden; j++) {
        int16_t gj = (int16_t)clamp_i32(gh2[j], -32767, 32767);
        adagrad_apply(&m->b2[j], &m->a_b2[j], gj);
        int16_t *row = m->w2 + j * m->hidden;
        uint32_t *arow = m->a_w2 + j * m->hidden;
        for (int i = 0; i < m->hidden; i++) {
            gh1[i] += ((int32_t)gj * (int32_t)row[i]) >> 15;
            int32_t gradw = ((int32_t)gj * (int32_t)h1[i]) >> 15;
            adagrad_apply(&row[i], &arow[i], gradw);
        }
    }
    for (int i = 0; i < m->hidden; i++) {
        int32_t dt = 32768 - (((int32_t)h1[i] * (int32_t)h1[i]) >> 15);
        if (dt < 0) dt = 0;
        gh1[i] = (gh1[i] * dt) >> 15;
    }
    /* w1/b1 e emb */
    for (int j = 0; j < m->hidden; j++) {
        int16_t gj = (int16_t)clamp_i32(gh1[j], -32767, 32767);
        if (gj == 0) continue;
        adagrad_apply(&m->b1[j], &m->a_b1[j], gj);
        int16_t *row = m->w1 + j * in_dim;
        uint32_t *arow = m->a_w1 + j * in_dim;
        for (int i = 0; i < in_dim; i++) {
            int32_t gradw = ((int32_t)gj * (int32_t)x0[i]) >> 15;
            adagrad_apply(&row[i], &arow[i], gradw);
        }
    }
    /* emb update (por contexto) */
    for (int c = 0; c < m->ctx; c++) {
        int16_t *e = m->emb + (int)ctx_buf[c] * EMB_DIM;
        uint32_t *ae = m->a_emb + (int)ctx_buf[c] * EMB_DIM;
        for (int d = 0; d < EMB_DIM; d++) {
            int32_t ge = 0;
            int idx = c * EMB_DIM + d;
            for (int j = 0; j < m->hidden; j++) ge += gh1[j] * (int32_t)m->w1[j * in_dim + idx];
            ge >>= 15;
            ge = clamp_i32(ge, -32767, 32767);
            adagrad_apply(&e[d], &ae[d], ge);
        }
    }
}

static void write_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v>>8); p[2] = (uint8_t)(v>>16); p[3] = (uint8_t)(v>>24);
}
static void write_u64le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8*i));
}
static uint32_t read_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) | ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static uint64_t read_u64le(const uint8_t *p) {
    uint64_t v = 0; for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i] << (8*i)); return v;
}


static int compress_buf(const uint8_t *in, size_t n, int ctx, int hidden, uint32_t seed, int mode,
                        uint8_t **out, size_t *out_len) {
    Model m;
    model_init(&m, ctx, hidden, seed, mode);
    RangeEnc enc; memset(&enc, 0, sizeof(enc)); enc.low = 0; enc.high = 0xFFFFFFFFu;
    uint8_t *ctx_buf = (uint8_t *)xmalloc((size_t)ctx);
    memset(ctx_buf, 0, (size_t)ctx);
    uint32_t aux_counts[VOCAB];
    for (int i = 0; i < VOCAB; i++) aux_counts[i] = 1;
    int32_t logits[VOCAB];
    int16_t x0[64 * 16]; /* max ctx 64 */
    int16_t h1buf[512], h2buf[512];
    uint32_t freq[VOCAB];
    for (size_t i = 0; i < n; i++) {
        forward_logits(&m, ctx_buf, logits, x0, h1buf, h2buf);
        logits_to_freq(logits, freq, aux_counts);
        enc_symbol(&enc, freq, in[i]);
        if (mode == 1) train_step(&m, ctx_buf, in[i], logits, x0, h1buf, h2buf);
        aux_counts[in[i]]++;
        memmove(ctx_buf, ctx_buf + 1, (size_t)ctx - 1);
        ctx_buf[ctx - 1] = in[i];
    }
    uint8_t *payload = NULL; size_t payload_len = 0;
    enc_finish(&enc, &payload, &payload_len);
    size_t hdr = 6 + 1 + 1 + 1 + 1 + 4 + 8;
    *out_len = hdr + payload_len;
    *out = (uint8_t *)xmalloc(*out_len);
    uint8_t *o = *out;
    memcpy(o, MAGIC, 6); o += 6;
    *o++ = VER; *o++ = (uint8_t)mode; *o++ = (uint8_t)ctx; *o++ = (uint8_t)hidden;
    write_u32le(o, seed); o += 4;
    write_u64le(o, (uint64_t)n); o += 8;
    memcpy(o, payload, payload_len);
    free(payload); free(enc.out); free(ctx_buf); model_free(&m);
    return 0;
}

static int decompress_buf(const uint8_t *in, size_t in_len, uint8_t **out, size_t *out_len) {
    size_t hdr = 6 + 1 + 1 + 1 + 1 + 4 + 8;
    if (in_len < hdr) return -1;
    if (memcmp(in, MAGIC, 6) != 0) return -2;
    const uint8_t *p = in + 6;
    uint8_t ver = *p++; uint8_t mode = *p++; uint8_t ctx = *p++; uint8_t hidden = *p++;
    if (ver != VER) return -3;
    uint32_t seed = read_u32le(p); p += 4;
    uint64_t n = read_u64le(p); p += 8;
    Model m; model_init(&m, ctx, hidden, seed, mode);
    RangeDec dec; dec_init(&dec, p, in_len - (size_t)(p - in));
    *out = (uint8_t *)xmalloc((size_t)n ? (size_t)n : 1);
    *out_len = (size_t)n;
    uint8_t *ctx_buf = (uint8_t *)xmalloc((size_t)ctx);
    memset(ctx_buf, 0, (size_t)ctx);
    uint32_t aux_counts[VOCAB];
    for (int i = 0; i < VOCAB; i++) aux_counts[i] = 1;
    int32_t logits[VOCAB];
    int16_t x0[64 * 16];
    int16_t h1buf[512], h2buf[512];
    uint32_t freq[VOCAB];
    for (uint64_t i = 0; i < n; i++) {
        forward_logits(&m, ctx_buf, logits, x0, h1buf, h2buf);
        logits_to_freq(logits, freq, aux_counts);
        int sym = dec_symbol(&dec, freq);
        (*out)[i] = (uint8_t)sym;
        if (mode == 1) train_step(&m, ctx_buf, sym, logits, x0, h1buf, h2buf);
        aux_counts[sym]++;
        memmove(ctx_buf, ctx_buf + 1, (size_t)ctx - 1);
        ctx_buf[ctx - 1] = (uint8_t)sym;
    }
    free(ctx_buf); model_free(&m);
    return 0;
}

static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)xmalloc((size_t)sz ? (size_t)sz : 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *n = (size_t)sz;
    return buf;
}

static int write_file(const char *path, const uint8_t *buf, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (n > 0 && fwrite(buf, 1, n, f) != n) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "uso: neural1c compress|decompress <in> <out> [mode=adaptive] [ctx=16] [hidden=64] [seed=1337]\n");
        return 2;
    }
    const char *cmd = argv[1];
    const char *in_path = argv[2];
    const char *out_path = argv[3];
    int mode = 1; int ctx = 16; int hidden = 64; uint32_t seed = 1337;
    if (argc > 4) mode = (strcmp(argv[4], "static") == 0) ? 0 : 1;
    if (argc > 5) ctx = atoi(argv[5]);
    if (argc > 6) hidden = atoi(argv[6]);
    if (argc > 7) seed = (uint32_t)strtoul(argv[7], NULL, 10);
    if (ctx < 1 || ctx > 64 || hidden < 8 || hidden > 512) die("ctx/hidden fora do range");

    size_t n = 0;
    uint8_t *in = read_file(in_path, &n);
    if (!in) { fprintf(stderr, "erro: nao consegui ler %s\n", in_path); return 1; }
    uint8_t *out = NULL; size_t out_len = 0; int rc = 0;
    if (strcmp(cmd, "compress") == 0) {
        rc = compress_buf(in, n, ctx, hidden, seed, mode, &out, &out_len);
    } else if (strcmp(cmd, "decompress") == 0) {
        rc = decompress_buf(in, n, &out, &out_len);
    } else {
        die("comando deve ser compress ou decompress");
    }
    if (rc != 0) { fprintf(stderr, "erro: falha (%d)\n", rc); return 1; }
    if (write_file(out_path, out, out_len) != 0) { fprintf(stderr, "erro: nao consegui escrever %s\n", out_path); return 1; }
    printf("ok in=%zu out=%zu\n", n, out_len);
    free(in); free(out);
    return 0;
}
