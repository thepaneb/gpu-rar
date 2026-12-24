// Núcleo nativo (C++ puro, sem Python/torch) do formato .gpurar (alg 1 e 2).
//
// Implementa em CPU:
//   - compressão/descompressão .gpurar v2/v1: CRC32, BWT (prefix-doubling
//     circular com sentinela), MTF em blocos de 8192, RLE, Huffman canônico
//     (streams serializados iguais aos do gpurar/arquivo.py: words/gap/meta);
//   - API C estável para ser usada por CLI nativa (Rust) e daemon.
//
// API C:
//   int gpurar_core_gpurar_compress(const uint8_t* in, uint64_t n,
//        uint64_t chunk_size, int32_t algoritmo, uint8_t** out, uint64_t* out_len);
//   int gpurar_core_gpurar_decompress(const uint8_t* in, uint64_t n,
//        uint8_t** out, uint64_t* out_len);
//   void gpurar_core_free(void* p);
//   const char* gpurar_core_ultimo_erro();
//   const char* gpurar_core_versao();
//   Retorno: 0 ok; 1 erro (mensagem em gpurar_core_ultimo_erro()).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gpurar_codec_api.h"
#include "gpurar_container_api.h"
#include "third_party/lzav.h"
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "third_party/zstd/zstd.c"
#include "third_party/lzfse/lzfse.h"
#include "third_party/density/density_api.h"
#include "third_party/lzham/include/lzham.h"
#include "third_party/bzip2/bzlib.h"
#include "third_party/lzma/7zTypes.h"
#include "third_party/lzma/LzmaEnc.h"
#include "third_party/lzma/LzmaDec.h"
#include "third_party/lzma/Lzma2Enc.h"
#include "third_party/lzma/Lzma2Dec.h"
#include "third_party/lzma/Ppmd8.h"
#include "third_party/lzma/7zCrc.h"
#include "third_party/lzma/XzCrc64.h"
#include "third_party/lzma/Sha256.h"
#include "third_party/lzma/Delta.h"
#include "third_party/lzma/Bra.h"
#include "third_party/zpaq/libzpaq.h"
extern "C" {
#include "third_party/lhasa/lib/lha_basic_reader.h"
#include "third_party/lhasa/lib/crc16.h"
}

namespace libzpaq {
void error(const char* msg) {
    throw std::runtime_error(msg ? msg : "libzpaq error");
}
}

// Brotli (vendorizado em third_party/brotli; API C de encode.h/decode.h).
extern "C" int BrotliEncoderCompress(int quality, int lgwin, int mode,
                                     size_t input_size, const uint8_t* input_buffer,
                                     size_t* encoded_size, uint8_t* encoded_buffer);
extern "C" size_t BrotliEncoderMaxCompressedSize(size_t input_size);
extern "C" int BrotliDecoderDecompress(size_t encoded_size, const uint8_t* encoded_buffer,
                                       size_t* decoded_size, uint8_t* decoded_buffer);
extern "C" void* BrotliDecoderCreateInstance(void* (*alloc_func)(void*, size_t),
                                              void (*free_func)(void*, void*), void* opaque);
extern "C" void BrotliDecoderDestroyInstance(void* state);
extern "C" int BrotliDecoderDecompressStream(void* state, size_t* available_in,
                                             const uint8_t** next_in, size_t* available_out,
                                             uint8_t** next_out, size_t* total_out);

// bzip2: declaracoes C vem de third_party/bzip2/bzlib.h (incluido acima).

// Lizard (vendorizado em third_party/lizard; API C de lizard_compress.h/
// lizard_decompress.h, usado nos niveis 20..49 com LIZv1/Huffman).
extern "C" int Lizard_compress(const char* src, char* dst, int srcSize,
                               int maxDstSize, int compressionLevel);
extern "C" int Lizard_decompress_safe(const char* source, char* dest,
                                      int compressedSize, int maxDecompressedSize);
extern "C" int Lizard_compressBound(int inputSize);

// LZVN (vendorizado em third_party/lzfse; declaracoes C de lzfse_internal.h).
extern "C" size_t lzvn_encode_scratch_size(void);
extern "C" size_t lzvn_encode_buffer(void* dst, size_t dst_size, const void* src,
                                     size_t src_size, void* work);
extern "C" size_t lzvn_decode_buffer(void* dst, size_t dst_size, const void* src,
                                     size_t src_size);

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

// Prefixo dos simbolos exportados: o mesmo arquivo gera gpurar_core.dll
// (CPU puro) e, incluido por native/gpurar_cuda.cu com GPURAR_CUDA_BUILD,
// gpurar_cuda.dll (algoritmo 2 acelerado em CUDA, com fallback CPU).
#ifndef GPURAR_PREFIX
#define GPURAR_PREFIX gpurar_core_
#endif
#define GPURAR_CAT_(a, b) a##b
#define GPURAR_CAT(a, b) GPURAR_CAT_(a, b)
#define GPURAR_API(nome) GPURAR_CAT(GPURAR_PREFIX, nome)

#ifdef GPURAR_CUDA_BUILD
namespace gpurar_gpu {
bool encode_payload_gpu(const uint8_t* ch, size_t n, int alg, std::vector<uint8_t>& out);
bool decode_payload_gpu(const uint8_t* p, size_t len, int alg, std::vector<uint8_t>& out);
bool compress_batch_lz_gpu(int alg, const uint8_t* in, size_t n, size_t chunk_size, int nivel,
                           int filtro, std::vector<std::vector<uint8_t>>& bodies);
bool decompress_batch_lz_gpu(int alg, const std::vector<const uint8_t*>& bodies,
                             const std::vector<size_t>& lens,
                             const std::vector<uint64_t>& expected,
                             const std::vector<int>& filtros,
                             std::vector<std::vector<uint8_t>>& outs);
bool filtro_gpu_host(int filtro, bool reverter, const uint8_t* in, uint8_t* out, size_t n);
bool crc32_gpu_host(const uint8_t* in, size_t n, uint32_t& out);
bool crc64_gpu_host(const uint8_t* in, size_t n, uint64_t& out);
bool crc32_chunks_gpu_host(const uint8_t* in, size_t n,
                           const std::vector<uint64_t>& chunk_lens,
                           std::vector<uint32_t>& crcs);
}  // namespace gpurar_gpu
#endif

// Parsing ótimo de CPU (lz77_cpu.cpp, linkado junto no core e no CUDA DLL).
extern "C" int gpurar_lz77_opt_cpu(const uint8_t* in, uint32_t n, int32_t min_len,
                                    int32_t max_len, int32_t janela, int32_t cadeia,
                                    int32_t too_far, int32_t iteracoes, int32_t podar,
                                    int32_t* out_starts, int32_t* out_lens,
                                    int32_t* out_dists, int64_t* out_count,
                                    int64_t* out_bits);

// Callback de progresso comum as DLLs (feito/total em bytes; total=0 = desconhecido).
typedef void (*gpurar_cb_progresso)(uint64_t feito, uint64_t total, void* user);

namespace {

// ---------------------------------------------------------------------------
// Erros (thread_local) + utilidades de buffer
// ---------------------------------------------------------------------------
thread_local std::string g_erro;
// Pedido de cancelamento cooperativo (Onda 5): definido pela API C
// gpurar_core_cancelar e verificado entre chunks das operações nativas.
std::atomic<int> g_cancelar{0};
inline void gpurar_checar_cancelamento() {
    if (g_cancelar.load(std::memory_order_relaxed) != 0)
        throw std::runtime_error("cancelado");
}

struct Vec {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) {
        b.push_back((uint8_t)v);
        b.push_back((uint8_t)(v >> 8));
        b.push_back((uint8_t)(v >> 16));
        b.push_back((uint8_t)(v >> 24));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
    }
    void i64(int64_t v) { u64((uint64_t)v); }
    void raw(const uint8_t* p, size_t n) { b.insert(b.end(), p, p + n); }
};

struct Reader {
    const uint8_t* p;
    size_t len;
    size_t off = 0;
    size_t rest() const { return len - off; }
    void precisa(size_t n) const {
        if (n > rest()) throw std::runtime_error("payload truncado");
    }
    uint8_t u8() { precisa(1); return p[off++]; }
    uint32_t u32() {
        precisa(4);
        uint32_t v = (uint32_t)p[off] | ((uint32_t)p[off + 1] << 8) |
                     ((uint32_t)p[off + 2] << 16) | ((uint32_t)p[off + 3] << 24);
        off += 4;
        return v;
    }
    uint64_t u64() {
        precisa(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)p[off + i] << (8 * i);
        off += 8;
        return v;
    }
    int64_t i64() { return (int64_t)u64(); }
    const uint8_t* bytes(size_t n) {
        precisa(n);
        const uint8_t* q = p + off;
        off += n;
        return q;
    }
};

// ---------------------------------------------------------------------------
// CRC32 (zlib: polinomio 0xEDB88320)
// ---------------------------------------------------------------------------
struct CrcTab {
    uint32_t t[256];
    CrcTab() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};

uint32_t crc32_buf(const uint8_t* d, size_t n) {
#ifdef GPURAR_CUDA_BUILD
    if (n >= (256u << 10)) {
        uint32_t r = 0;
        if (gpurar_gpu::crc32_gpu_host(d, n, r)) return r;
    }
#endif
    static const CrcTab tab;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = tab.t[(c ^ d[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
// Huffman canonico (mesma politica de kernels._huffman_lengths: heap (freq,no),
// limite de comprimento com reescalonamento)
// ---------------------------------------------------------------------------
void huffman_lengths(const std::vector<uint64_t>& counts, int A, int l_max,
                     std::vector<int>& lens) {
    std::vector<uint64_t> freqs = counts;
    for (;;) {
        std::priority_queue<std::pair<uint64_t, int>, std::vector<std::pair<uint64_t, int>>,
                            std::greater<std::pair<uint64_t, int>>> pq;
        int nonz = 0, last = -1;
        for (int s = 0; s < A; ++s) if (freqs[s] > 0) { ++nonz; last = s; }
        lens.assign((size_t)A, 0);
        if (nonz == 0) return;
        if (nonz == 1) { lens[last] = 1; return; }
        for (int s = 0; s < A; ++s) if (freqs[s] > 0) pq.push({freqs[s], s});
        std::vector<int> parent((size_t)(2 * A + 2), -1);
        int node = A;
        while (pq.size() > 1) {
            auto a = pq.top(); pq.pop();
            auto b = pq.top(); pq.pop();
            parent[a.second] = node;
            parent[b.second] = node;
            pq.push({a.first + b.first, node});
            ++node;
        }
        int maxl = 0;
        for (int s = 0; s < A; ++s) {
            if (freqs[s] == 0) continue;
            int d = 0, cur = s;
            while (parent[cur] != -1) { cur = parent[cur]; ++d; }
            lens[s] = d;
            if (d > maxl) maxl = d;
        }
        if (maxl <= l_max) return;
        uint64_t maxf = 0;
        for (int s = 0; s < A; ++s) if (freqs[s] > maxf) maxf = freqs[s];
        if (maxf <= 1) {
            int k = 0, v = A - 1;
            while (v > 0) { ++k; v >>= 1; }
            for (int s = 0; s < A; ++s) lens[s] = freqs[s] > 0 ? k : 0;
            return;
        }
        for (int s = 0; s < A; ++s)
            if (freqs[s] > 0) freqs[s] = std::max<uint64_t>(1, freqs[s] >> 1);
    }
}

void canonical_codes(const std::vector<int>& lens, int A, std::vector<uint32_t>& codes) {
    codes.assign((size_t)A, 0);
    int maxl = 0;
    for (int s = 0; s < A; ++s) if (lens[s] > maxl) maxl = lens[s];
    uint64_t cur = 0;
    int prev = 0;
    for (int l = 1; l <= maxl; ++l) {
        for (int s = 0; s < A; ++s) {
            if (lens[s] != l) continue;
            cur <<= (l - prev);
            codes[s] = (uint32_t)cur;
            cur += 1;
            prev = l;
        }
    }
}

inline uint32_t rev_bits(uint32_t c, int l) {
    uint32_t r = 0;
    for (int i = 0; i < l; ++i) {
        r = (r << 1) | (c & 1u);
        c >>= 1;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Stream Huffman serializado (words/gap/meta syms+lens)
// ---------------------------------------------------------------------------
struct HuffStream {
    uint64_t n_bits = 0;
    uint8_t L = 0;
    std::vector<int64_t> syms;
    std::vector<uint8_t> slens;
    std::vector<uint32_t> words;
    std::vector<uint8_t> gap;
};

HuffStream encode_huff(const std::vector<int64_t>& x) {
    HuffStream hs;
    size_t n = x.size();
    if (n == 0) {
        hs.n_bits = 0;
        hs.L = 0;
        hs.syms = {0};
        hs.slens = {1};
        return hs;
    }
    int A = 0;
    for (int64_t v : x) {
        if (v < 0 || v > (1 << 24)) throw std::runtime_error("simbolo Huffman invalido");
        if ((int)v + 1 > A) A = (int)v + 1;
    }
    std::vector<uint64_t> counts((size_t)A, 0);
    for (int64_t v : x) counts[(size_t)v]++;
    std::vector<int> lens;
    huffman_lengths(counts, A, 16, lens);
    int maxl = 0;
    for (int s = 0; s < A; ++s) if (lens[s] > maxl) maxl = lens[s];
    hs.L = (uint8_t)std::max(1, maxl);
    for (int s = 0; s < A; ++s) {
        if (lens[s] > 0) {
            hs.syms.push_back(s);
            hs.slens.push_back((uint8_t)lens[s]);
        }
    }
    std::vector<uint32_t> codes;
    canonical_codes(lens, A, codes);
    uint64_t total = 0;
    for (int64_t v : x) total += (uint64_t)lens[(int)v];
    hs.n_bits = total;
    size_t nw = (size_t)((total + 31) / 32) + 2;
    hs.words.assign(nw, 0);
    std::vector<uint64_t> raw(nw, total + 64);
    uint64_t off = 0;
    for (size_t i = 0; i < n; ++i) {
        int s = (int)x[i];
        int l = lens[s];
        uint64_t cr = rev_bits(codes[s], l);
        size_t w = (size_t)(off >> 5);
        unsigned sh = (unsigned)(off & 31);
        uint64_t val = cr << sh;
        hs.words[w] |= (uint32_t)val;
        hs.words[w + 1] |= (uint32_t)(val >> 32);
        if (sh < raw[w]) raw[w] = sh;
        off += (uint64_t)l;
    }
    hs.gap.assign(nw, 32);
    uint64_t cur = ~0ull;
    for (size_t ii = nw; ii-- > 0;) {
        uint64_t abspos = (uint64_t)ii * 32 + raw[ii];
        if (abspos < cur) cur = abspos;
        uint64_t base = (uint64_t)ii * 32;
        uint64_t g = cur > base ? cur - base : 0;
        if (g > 32) g = 32;
        hs.gap[ii] = (uint8_t)g;
    }
    return hs;
}

void put_stream(Vec& out, const HuffStream& h) {
    out.u64(h.n_bits);
    out.u8(h.L);
    out.u64(h.words.size());
    out.u64(h.syms.size());
    for (int64_t s : h.syms) out.i64(s);
    for (uint8_t l : h.slens) out.u8(l);
    for (uint32_t w : h.words) out.u32(w);
    for (uint8_t g : h.gap) out.u8(g);
}

std::vector<int64_t> decode_huff(Reader& r) {
    uint64_t n_bits = r.u64();
    uint8_t Lh = r.u8();
    (void)Lh;
    uint64_t n_words = r.u64();
    uint64_t n_syms = r.u64();
    if (n_syms > (1ull << 24) || n_words > (1ull << 31)) throw std::runtime_error("stream grande demais");
    // valida o tamanho declarado contra os bytes restantes antes de alocar
    uint64_t minimo = n_syms * 9 + n_words * 5;
    if (minimo > r.rest()) throw std::runtime_error("stream Huffman truncado");
    std::vector<int64_t> syms((size_t)n_syms);
    std::vector<uint8_t> slens((size_t)n_syms);
    for (uint64_t i = 0; i < n_syms; ++i) syms[(size_t)i] = r.i64();
    for (uint64_t i = 0; i < n_syms; ++i) slens[(size_t)i] = r.u8();
    std::vector<uint32_t> words((size_t)n_words);
    for (uint64_t i = 0; i < n_words; ++i) words[(size_t)i] = r.u32();
    for (uint64_t i = 0; i < n_words; ++i) (void)r.u8();  // gap (nao usado aqui)
    if (n_bits == 0) return {};
    if (n_syms == 0) throw std::runtime_error("stream Huffman vazio");
    // n_bits coerente com o numero de palavras (encoder: ceil(n_bits/32)+2)
    if (n_bits > n_words * 32) throw std::runtime_error("bitstream Huffman inconsistente");
    int maxs = 0;
    for (int64_t s : syms) {
        if (s < 0 || s > (1 << 20)) throw std::runtime_error("simbolo Huffman invalido");
        if ((int)s > maxs) maxs = (int)s;
    }
    std::vector<int> lens((size_t)maxs + 1, 0);
    for (uint64_t i = 0; i < n_syms; ++i) lens[(size_t)syms[(size_t)i]] = slens[(size_t)i];
    int maxl = 0;
    for (int l : lens) if (l > maxl) maxl = l;
    int L = std::max(1, maxl);
    if (L > 20) throw std::runtime_error("comprimento de codigo Huffman invalido");
    std::vector<uint32_t> codes;
    canonical_codes(lens, maxs + 1, codes);
    size_t tsize = (size_t)1 << L;
    std::vector<int32_t> tsym(tsize, 0);
    std::vector<uint8_t> tlen(tsize, 0);
    for (int s = 0; s <= maxs; ++s) {
        int l = lens[(size_t)s];
        if (l <= 0) continue;
        uint32_t c = rev_bits(codes[(size_t)s], l);
        size_t step = (size_t)1 << l;
        for (size_t idx = c; idx < tsize; idx += step) {
            tlen[idx] = (uint8_t)l;
            tsym[idx] = s;
        }
    }
    std::vector<int64_t> out;
    uint64_t bit = 0;
    uint32_t mask = (uint32_t)(tsize - 1);
    while (bit < n_bits) {
        uint64_t w = bit >> 5;
        unsigned sh = (unsigned)(bit & 31);
        if (w >= words.size()) throw std::runtime_error("bitstream Huffman truncado");
        uint32_t v;
        if (sh == 0) {
            v = words[(size_t)w];
        } else {
            uint32_t w1 = (w + 1 < words.size()) ? words[(size_t)(w + 1)] : 0;
            v = (words[(size_t)w] >> sh) | (w1 << (32 - sh));
        }
        v &= mask;
        uint8_t l = tlen[v];
        if (l == 0) throw std::runtime_error("codigo Huffman invalido");
        out.push_back(tsym[v]);
        bit += l;
        if (out.size() > (1ull << 25)) throw std::runtime_error("saida Huffman grande demais");
    }
    if (bit != n_bits) throw std::runtime_error("bitstream Huffman inconsistente");
    return out;
}

// ---------------------------------------------------------------------------
// BWT (ordem ciclica das rotacoes com sentinela unico 0 no fim)
// ---------------------------------------------------------------------------
void bwt_encode_cpp(const uint8_t* data, size_t n, std::vector<int64_t>& bwt,
                    uint64_t& primary, int64_t& offset) {
    if (n == 0) {
        bwt.clear();
        primary = 0;
        offset = 0;
        return;
    }
    if (n > 0x3FFFFFFFull) throw std::runtime_error("chunk grande demais para BWT");
    int minv = 255;
    for (size_t i = 0; i < n; ++i) if ((int)data[i] < minv) minv = (int)data[i];
    offset = (int64_t)minv - 1;
    int m = (int)n + 1;
    std::vector<int> t((size_t)m);
    int maxv = 0;
    for (size_t i = 0; i < n; ++i) {
        t[i] = (int)data[i] - (int)offset;
        if (t[i] > maxv) maxv = t[i];
    }
    t[n] = 0;

    std::vector<int> sa((size_t)m), rank((size_t)m), sa_new((size_t)m), rank_new((size_t)m);
    std::vector<int> cnt((size_t)std::max(maxv + 1, 2), 0);
    for (int i = 0; i < m; ++i) cnt[(size_t)t[(size_t)i]]++;
    int acc = 0;
    for (int v = 0; v <= maxv; ++v) { int c = cnt[(size_t)v]; cnt[(size_t)v] = acc; acc += c; }
    for (int i = 0; i < m; ++i) sa[(size_t)cnt[(size_t)t[(size_t)i]]++] = i;
    int classes = 1;
    rank[(size_t)sa[0]] = 0;
    for (int i = 1; i < m; ++i) {
        if (t[(size_t)sa[(size_t)i]] != t[(size_t)sa[(size_t)(i - 1)]]) classes++;
        rank[(size_t)sa[(size_t)i]] = classes - 1;
    }
    std::vector<int> cntc((size_t)m), posc((size_t)m);
    for (size_t len = 1; len < (size_t)m && classes < m; len <<= 1) {
        int l = (int)len;
        for (int i = 0; i < m; ++i) {
            int p = sa[(size_t)i] - l;
            if (p < 0) p += m;
            sa_new[(size_t)i] = p;
        }
        std::fill(cntc.begin(), cntc.begin() + classes, 0);
        for (int i = 0; i < m; ++i) cntc[(size_t)rank[(size_t)sa_new[(size_t)i]]]++;
        int soma = 0;
        for (int c = 0; c < classes; ++c) { posc[(size_t)c] = soma; soma += cntc[(size_t)c]; }
        for (int i = 0; i < m; ++i) {
            int p = sa_new[(size_t)i];
            int c = rank[(size_t)p];
            sa[(size_t)posc[(size_t)c]++] = p;
        }
        int new_classes = 1;
        rank_new[(size_t)sa[0]] = 0;
        for (int i = 1; i < m; ++i) {
            int cur = sa[(size_t)i], prev = sa[(size_t)(i - 1)];
            int cur2 = cur + l; if (cur2 >= m) cur2 -= m;
            int prev2 = prev + l; if (prev2 >= m) prev2 -= m;
            if (rank[(size_t)cur] != rank[(size_t)prev] ||
                rank[(size_t)cur2] != rank[(size_t)prev2]) {
                ++new_classes;
            }
            rank_new[(size_t)cur] = new_classes - 1;
        }
        rank.swap(rank_new);
        classes = new_classes;
    }
    bwt.resize((size_t)m);
    primary = 0;
    for (int i = 0; i < m; ++i) {
        int p = sa[(size_t)i];
        if (p == 0) primary = (uint64_t)i;
        int ant = p - 1;
        if (ant < 0) ant += m;
        bwt[(size_t)i] = (int64_t)t[(size_t)ant];
    }
}

void bwt_decode_cpp(const std::vector<int64_t>& bwt, uint64_t primary, int64_t offset,
                    std::vector<uint8_t>& out) {
    size_t m = bwt.size();
    if (m == 0) { out.clear(); return; }
    if (primary >= m) throw std::runtime_error("BWT primary invalido");
    int maxsym = 0;
    for (int64_t v : bwt) {
        if (v < 0 || v > 256) throw std::runtime_error("simbolo BWT invalido");
        if ((int)v > maxsym) maxsym = (int)v;
    }
    std::vector<uint64_t> counts((size_t)maxsym + 1, 0);
    for (int64_t v : bwt) counts[(size_t)v]++;
    std::vector<uint64_t> starts((size_t)maxsym + 1, 0), occ((size_t)maxsym + 1, 0);
    uint64_t acc = 0;
    for (int s = 0; s <= maxsym; ++s) {
        starts[(size_t)s] = acc;
        acc += counts[(size_t)s];
    }
    if (acc != m) throw std::runtime_error("BWT inconsistente");
    std::vector<uint32_t> nxt((size_t)m + 1), dist((size_t)m + 1), nxt2((size_t)m + 1), dist2((size_t)m + 1);
    for (size_t i = 0; i < m; ++i) {
        int v = (int)bwt[i];
        uint64_t pos = starts[(size_t)v] + occ[(size_t)v];
        occ[(size_t)v]++;
        if (pos >= m) throw std::runtime_error("BWT inconsistente");
        nxt[i] = (uint32_t)pos;
        dist[i] = 1;
    }
    nxt[primary] = (uint32_t)m;
    dist[primary] = 0;
    nxt[m] = (uint32_t)m;
    dist[m] = 0;
    int rounds = 0;
    for (size_t t = m; t > 0; t >>= 1) ++rounds;
    for (int r = 0; r < rounds; ++r) {
        for (size_t i = 0; i <= m; ++i) {
            uint32_t j = nxt[i];
            if (j > m) throw std::runtime_error("BWT inconsistente");
            nxt2[i] = nxt[j];
            dist2[i] = dist[i] + dist[j];
        }
        nxt.swap(nxt2);
        dist.swap(dist2);
    }
    std::vector<int64_t> tmp(m, 0);
    for (size_t i = 0; i < m; ++i) {
        size_t pos = ((size_t)dist[i] + m - 1) % m;
        tmp[pos] = bwt[i];
    }
    out.resize(m - 1);
    for (size_t j = 0; j + 1 < m; ++j) {
        out[j] = (uint8_t)((tmp[j] + offset) & 0xFF);
    }
}

// ---------------------------------------------------------------------------
// MTF por blocos independentes (block = 8192)
// ---------------------------------------------------------------------------
void mtf_encode_cpp(const std::vector<int64_t>& x, int block, std::vector<int64_t>& out) {
    size_t n = x.size();
    out.resize(n);
    if (n == 0) return;
    int A = 0;
    for (int64_t v : x) {
        if (v < 0 || v > (1 << 20)) throw std::runtime_error("simbolo MTF invalido");
        if ((int)v + 1 > A) A = (int)v + 1;
    }
    std::vector<int> lista((size_t)A);
    for (size_t b0 = 0; b0 < n; b0 += (size_t)block) {
        size_t B = std::min<size_t>((size_t)block, n - b0);
        for (int i = 0; i < A; ++i) lista[(size_t)i] = i;
        for (size_t j = 0; j < B; ++j) {
            int s = (int)x[b0 + j];
            int r = 0;
            while (r < A && lista[(size_t)r] != s) ++r;
            if (r == A) throw std::runtime_error("simbolo MTF fora do alfabeto");
            out[b0 + j] = r;
            if (r > 0) {
                std::memmove(&lista[1], &lista[0], (size_t)r * sizeof(int));
                lista[0] = s;
            }
        }
    }
}

void mtf_decode_cpp(const std::vector<int64_t>& mtf, int block, std::vector<int64_t>& out) {
    size_t n = mtf.size();
    out.resize(n);
    if (n == 0) return;
    int maxr = 0;
    for (int64_t v : mtf) {
        if (v < 0 || v > (1 << 20)) throw std::runtime_error("rank MTF invalido");
        if ((int)v > maxr) maxr = (int)v;
    }
    int A = maxr + 1;
    std::vector<int> lista((size_t)A);
    for (size_t b0 = 0; b0 < n; b0 += (size_t)block) {
        size_t B = std::min<size_t>((size_t)block, n - b0);
        for (int i = 0; i < A; ++i) lista[(size_t)i] = i;
        for (size_t j = 0; j < B; ++j) {
            int r = (int)mtf[b0 + j];
            if (r >= A) throw std::runtime_error("rank MTF invalido");
            int s = lista[(size_t)r];
            out[b0 + j] = s;
            if (r > 0) {
                std::memmove(&lista[1], &lista[0], (size_t)r * sizeof(int));
                lista[0] = s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RLE
// ---------------------------------------------------------------------------
void rle_encode_cpp(const std::vector<int64_t>& x, std::vector<int64_t>& vals,
                    std::vector<int64_t>& lens) {
    vals.clear();
    lens.clear();
    size_t n = x.size();
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && x[j] == x[i]) ++j;
        vals.push_back(x[i]);
        lens.push_back((int64_t)(j - i));
        i = j;
    }
}

void rle_decode_cpp(const std::vector<int64_t>& vals, const std::vector<int64_t>& lens,
                    std::vector<int64_t>& out) {
    if (vals.size() != lens.size()) throw std::runtime_error("RLE inconsistente");
    uint64_t total = 0;
    for (int64_t l : lens) {
        if (l <= 0) throw std::runtime_error("comprimento RLE invalido");
        total += (uint64_t)l;
        if (total > (1ull << 31)) throw std::runtime_error("saida RLE grande demais");
    }
    out.clear();
    out.reserve((size_t)total);
    for (size_t i = 0; i < vals.size(); ++i) {
        out.insert(out.end(), (size_t)lens[i], vals[i]);
    }
}

// ---------------------------------------------------------------------------
// Payload de chunk e container .gpurar
// ---------------------------------------------------------------------------
const uint8_t MAGIC[6] = {'G', 'P', 'U', 'R', 'A', 'R'};
const int MTF_BLOCK = 8192;
// Limites de seguranca do nucleo nativo (anti zip bomb/expansao absurda):
// 16 MiB por chunk (o encoder Python default usa 1 MiB; CUDA ate 8 MiB) e
// 1 GiB de saida total nas APIs sem limite explicito. As APIs *_limit
// permitem escolher um limite menor (CLI) ate o teto absoluto de 4 GiB.
const uint64_t GPURAR_MAX_CHUNK = 16ull << 20;
const uint64_t GPURAR_MAX_SAIDA_PADRAO = 1ull << 30;
const uint64_t GPURAR_MAX_SAIDA_ABS = 1ull << 32;

// Codecs livres da Fase 6 (Onda 0) + registro/capacidades.
#include "gpurar_codecs_impl.h"

std::vector<uint8_t> encode_payload(const uint8_t* ch, size_t n, int alg, int nivel = 0,
                                    int filtro = 0) {
    if (alg != 1 && alg != 2) return codec_encode_payload(alg, ch, n, nivel, filtro);
    if (nivel != 0 || filtro != GPURAR_FILTRO_NENHUM)
        throw std::runtime_error("alg1/alg2 nao aceitam --nivel/--filtro (use um codec novo)");
#ifdef GPURAR_CUDA_BUILD
    {
        std::vector<uint8_t> saida;
        if (gpurar_gpu::encode_payload_gpu(ch, n, alg, saida)) return saida;
    }
#endif
    std::vector<int64_t> bwt;
    uint64_t primary = 0;
    int64_t offset = 0;
    bwt_encode_cpp(ch, n, bwt, primary, offset);
    std::vector<int64_t> seq;
    if (alg == 2) mtf_encode_cpp(bwt, MTF_BLOCK, seq);
    else seq.swap(bwt);
    std::vector<int64_t> vals, lens;
    rle_encode_cpp(seq, vals, lens);
    std::vector<int64_t> uniq = lens;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<int64_t> inv(lens.size());
    for (size_t i = 0; i < lens.size(); ++i) {
        inv[i] = (int64_t)(std::lower_bound(uniq.begin(), uniq.end(), lens[i]) - uniq.begin());
    }
    HuffStream hv = encode_huff(vals);
    HuffStream hl = encode_huff(inv);
    Vec out;
    out.u64(primary);
    out.i64(offset);
    put_stream(out, hv);
    put_stream(out, hl);
    out.u64((uint64_t)uniq.size());
    for (int64_t u : uniq) out.i64(u);
    return out.b;
}

std::vector<uint8_t> decode_payload(const uint8_t* p, size_t len, int alg, uint64_t expected_len) {
    if (expected_len > GPURAR_MAX_CHUNK)
        throw std::runtime_error("chunk grande demais (limite 16 MiB)");
    if (alg != 1 && alg != 2)
        return codec_decode_payload(alg, p, len, expected_len, expected_len);
#ifdef GPURAR_CUDA_BUILD
    {
        std::vector<uint8_t> saida;
        if (gpurar_gpu::decode_payload_gpu(p, len, alg, saida) && saida.size() == expected_len)
            return saida;
    }
#endif
    Reader r{p, len, 0};
    uint64_t primary = r.u64();
    int64_t offset = r.i64();
    std::vector<int64_t> vals = decode_huff(r);
    std::vector<int64_t> inv = decode_huff(r);
    uint64_t k = r.u64();
    if (k > (1ull << 20)) throw std::runtime_error("tabela de comprimentos grande demais");
    if (k * 8 > r.rest()) throw std::runtime_error("tabela de comprimentos truncada");
    std::vector<int64_t> uniq((size_t)k);
    for (uint64_t i = 0; i < k; ++i) uniq[(size_t)i] = r.i64();
    if (r.off != r.len) throw std::runtime_error("payload inconsistente");
    if (vals.size() != inv.size()) throw std::runtime_error("chunk corrompido (streams inconsistentes)");
    // valida comprimentos e o total ANTES de alocar as estruturas do chunk:
    // a sequencia RLE expande para m = n + 1 (inclui o sentinela da BWT)
    uint64_t alvo = expected_len + 1;
    std::vector<int64_t> lens(vals.size());
    uint64_t total = 0;
    for (size_t i = 0; i < inv.size(); ++i) {
        int64_t idx = inv[i];
        if (idx < 0 || (uint64_t)idx >= k) throw std::runtime_error("indice de comprimento invalido");
        int64_t u = uniq[(size_t)idx];
        if (u <= 0) throw std::runtime_error("comprimento de run invalido");
        if ((uint64_t)u > alvo - total) throw std::runtime_error("chunk corrompido (tamanho)");
        total += (uint64_t)u;
        lens[i] = u;
    }
    if (total != alvo) throw std::runtime_error("chunk corrompido (tamanho)");
    std::vector<int64_t> bwt;
    rle_decode_cpp(vals, lens, bwt);
    std::vector<int64_t> seq;
    if (alg == 2) mtf_decode_cpp(bwt, MTF_BLOCK, seq);
    else seq.swap(bwt);
    std::vector<uint8_t> out;
    bwt_decode_cpp(seq, primary, offset, out);
    if (out.size() != expected_len) throw std::runtime_error("chunk corrompido (tamanho)");
    return out;
}

std::vector<uint8_t> gpurar_compress_cpp(const uint8_t* in, size_t n, size_t chunk_size, int alg,
                                         gpurar_cb_progresso cb = nullptr, void* user = nullptr,
                                         int nivel = 0, int filtro = 0) {
    if (alg == 1 || alg == 2) {
        if (nivel != 0 || filtro != 0)
            throw std::runtime_error("alg1/alg2 nao aceitam --nivel/--filtro (use um codec novo)");
    } else {
        const CodecDef* def = codec_por_id(alg);
        if (!def) throw std::runtime_error("algoritmo invalido (use 1, 2 ou um codec de 'gpurar-native codecs')");
        if (!def->implementado)
            throw std::runtime_error(std::string("codec ") + def->nome +
                                     " ainda nao implementado nesta build");
        codec_validar_opcoes(*def, nivel, filtro);
    }
    if (chunk_size == 0) chunk_size = 1 << 20;
    if ((uint64_t)chunk_size > GPURAR_MAX_CHUNK)
        throw std::runtime_error("chunk_size invalido (maximo 16 MiB no nucleo nativo)");
#ifdef GPURAR_CUDA_BUILD
    // Onda 1/6 GPU em lote: LZ4 (3), Snappy (4), LZF (5), LZFX (9) e LZVN (25).
    // O matching roda no pipeline LZ77 CUDA e a montagem do stream e linear no
    // host; em qualquer falha/ausencia de device cai no loop CPU abaixo.
    if (n > 0 && (alg == 3 || alg == 4 || alg == 5 || alg == 9 || alg == 25)) {
        uint64_t nch = (uint64_t)((n + chunk_size - 1) / chunk_size);
        // Todos os caminhos LZ em lote fundem o filtro no dispositivo
        // (aplicado por chunk na GPU; entrada original segue para o CRC).
        (void)0;
        std::vector<uint64_t> clens((size_t)nch);
        for (uint64_t ci = 0; ci < nch; ++ci) {
            size_t off = (size_t)(ci * chunk_size);
            clens[(size_t)ci] = std::min(chunk_size, n - off);
        }
        std::vector<uint32_t> crcs_gpu;
        bool crc_gpu_ok = false;
        try {
            crc_gpu_ok = gpurar_gpu::crc32_chunks_gpu_host(in, n, clens, crcs_gpu);
        } catch (...) {
            crc_gpu_ok = false;
        }
        std::vector<std::vector<uint8_t>> bodies;
        bool ok = false;
        try {
            ok = gpurar_gpu::compress_batch_lz_gpu(alg, in, n, chunk_size, nivel,
                                                   filtro, bodies);
        } catch (...) {
            ok = false;
        }
        if (ok && bodies.size() == (size_t)nch) {
            Vec out;
            out.raw(MAGIC, 6);
            out.u8(2);
            out.u8((uint8_t)alg);
            out.u64((uint64_t)n);
            out.u64(nch);
            for (uint64_t ci = 0; ci < nch; ++ci) {
                size_t off = (size_t)(ci * chunk_size);
                size_t clen = std::min(chunk_size, n - off);
                Vec payload;
                codec_escrever_mini(payload, alg, nivel, filtro, (uint64_t)clen);
                payload.b.insert(payload.b.end(), bodies[(size_t)ci].begin(),
                                 bodies[(size_t)ci].end());
                const uint8_t* pdata = payload.b.data();
                size_t plen = payload.b.size();
                uint8_t alg_chunk = (uint8_t)alg;
                if (plen >= clen) {
                    pdata = in + off;
                    plen = clen;
                    alg_chunk = 0;
                }
                out.u64((uint64_t)clen);
                uint32_t crc = (crc_gpu_ok && crcs_gpu.size() == (size_t)nch)
                                   ? crcs_gpu[(size_t)ci]
                                   : crc32_buf(in + off, clen);
                out.u32(crc);
                out.u64((uint64_t)plen);
                out.u8(alg_chunk);
                out.raw(pdata, plen);
                if (cb) cb((uint64_t)(off + clen), (uint64_t)n, user);
                gpurar_checar_cancelamento();
            }
            return out.b;
        }
    }
#endif
    Vec out;
    out.raw(MAGIC, 6);
    out.u8(2);  // VERSAO
    out.u8((uint8_t)alg);
    out.u64((uint64_t)n);
    uint64_t nchunks = n == 0 ? 0 : (uint64_t)((n + chunk_size - 1) / chunk_size);
    out.u64(nchunks);
    for (uint64_t ci = 0; ci < nchunks; ++ci) {
        size_t off = (size_t)(ci * chunk_size);
        size_t clen = std::min(chunk_size, n - off);
        std::vector<uint8_t> payload = encode_payload(in + off, clen, alg, nivel, filtro);
        const uint8_t* pdata = payload.data();
        size_t plen = payload.size();
        uint8_t alg_chunk = (uint8_t)alg;
        if (plen >= clen) {
            pdata = in + off;
            plen = clen;
            alg_chunk = 0;
        }
        out.u64((uint64_t)clen);
        out.u32(crc32_buf(in + off, clen));
        out.u64((uint64_t)plen);
        out.u8(alg_chunk);
        out.raw(pdata, plen);
        if (cb) cb((uint64_t)(off + clen), (uint64_t)n, user);
        gpurar_checar_cancelamento();
    }
    if (n == 0 && cb) cb(0, 0, user);
    return out.b;
}

std::vector<uint8_t> gpurar_decompress_cpp(const uint8_t* in, size_t n, uint64_t max_out,
                                           gpurar_cb_progresso cb = nullptr, void* user = nullptr) {
    Reader r{in, n, 0};
    const uint8_t* magia = r.bytes(6);
    if (std::memcmp(magia, MAGIC, 6) != 0) throw std::runtime_error("nao e um arquivo .gpurar (magic invalido)");
    uint8_t versao = r.u8();
    uint8_t alg_hdr = r.u8();
    uint64_t total = r.u64();
    uint64_t nchunks = r.u64();
    if (versao != 1 && versao != 2) throw std::runtime_error("versao .gpurar nao suportada");
    if (nchunks > (1ull << 24)) throw std::runtime_error("numero de chunks invalido");
    (void)total;
    Vec out;
    if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
#ifdef GPURAR_CUDA_BUILD
    // Onda 1/6 GPU em lote na descompressao: LZ4/Snappy/LZF/LZFX/LZVN.
    if (nchunks > 0 &&
        (alg_hdr == 3 || alg_hdr == 4 || alg_hdr == 5 || alg_hdr == 9 || alg_hdr == 25)) {
        struct MetaLzGpu {
            uint64_t clen;
            uint32_t crc;
            uint64_t comp;
            uint8_t alg_chunk;
            const uint8_t* payload;
        };
        std::vector<MetaLzGpu> metas;
        bool prep_ok = true;
        uint64_t soma_out = 0;
        try {
            Reader r2{in, n, r.off};
            metas.reserve((size_t)nchunks);
            for (uint64_t ci = 0; ci < nchunks; ++ci) {
                MetaLzGpu m;
                m.clen = r2.u64();
                m.crc = r2.u32();
                m.comp = r2.u64();
                m.alg_chunk = alg_hdr;
                if (versao == 2) m.alg_chunk = r2.u8();
                if (m.clen > GPURAR_MAX_CHUNK)
                    throw std::runtime_error("chunk grande demais (limite 16 MiB)");
                if (m.comp > (1ull << 31))
                    throw std::runtime_error("tamanho de chunk invalido");
                if (m.clen > max_out - soma_out)
                    throw std::runtime_error("saida .gpurar excede o limite (zip bomb?)");
                m.payload = r2.bytes((size_t)m.comp);
                soma_out += m.clen;
                metas.push_back(m);
            }
            if (r2.off != r2.len) throw std::runtime_error("dados extras no final do arquivo .gpurar");
        } catch (...) {
            prep_ok = false;
        }
        if (prep_ok) {
            bool suportado = true;
            int alg_job = -1;
            std::vector<const uint8_t*> bodies;
            std::vector<size_t> blens;
            std::vector<uint64_t> exps;
            std::vector<int> filtros_jobs;
            for (size_t i = 0; i < metas.size(); ++i) {
                const MetaLzGpu& m = metas[i];
                if (m.alg_chunk == 0) {
                    if (m.comp != m.clen) suportado = false;
                    continue;
                }
                if (!(m.alg_chunk == 3 || m.alg_chunk == 4 || m.alg_chunk == 5 ||
                      m.alg_chunk == 9 || m.alg_chunk == 25)) {
                    suportado = false;
                    break;
                }
                try {
                    CodecMini mini = codec_ler_mini(m.payload, (size_t)m.comp, m.alg_chunk,
                                                    m.clen, m.clen);
                    bodies.push_back(m.payload + GPURAR_CODEC_MINI_BYTES);
                    blens.push_back((size_t)m.comp - GPURAR_CODEC_MINI_BYTES);
                    exps.push_back(m.clen);
                    filtros_jobs.push_back(mini.filtro);
                    if (alg_job < 0) alg_job = (int)m.alg_chunk;
                    else if (alg_job != (int)m.alg_chunk) suportado = false;
                } catch (...) {
                    suportado = false;
                    break;
                }
            }
            if (suportado && !bodies.empty()) {
                std::vector<std::vector<uint8_t>> outs;
                bool gpu_ok = false;
                try {
                    gpu_ok = gpurar_gpu::decompress_batch_lz_gpu(alg_job, bodies, blens, exps,
                                                                 filtros_jobs, outs);
                } catch (...) {
                    gpu_ok = false;
                }
                if (gpu_ok && outs.size() == bodies.size()) {
                    std::vector<uint8_t> dec_all;
                    dec_all.reserve((size_t)std::min<uint64_t>(soma_out, 0xFFFFFFFFull));
                    std::vector<uint64_t> clens;
                    clens.reserve(metas.size());
                    size_t job = 0;
                    for (size_t i = 0; i < metas.size(); ++i) {
                        const MetaLzGpu& m = metas[i];
                        std::vector<uint8_t> dec;
                        if (m.alg_chunk == 0) {
                            dec.assign(m.payload, m.payload + (size_t)m.clen);
                        } else {
                            // filtro ja foi revertido no dispositivo pelo lote CUDA
                            dec.swap(outs[job++]);
                        }
                        if (dec.size() != (size_t)m.clen)
                            throw std::runtime_error("chunk corrompido (tamanho)");
                        dec_all.insert(dec_all.end(), dec.begin(), dec.end());
                        clens.push_back(m.clen);
                    }
                    std::vector<uint32_t> crcs;
                    bool crc_gpu_ok = false;
                    try {
                        crc_gpu_ok = gpurar_gpu::crc32_chunks_gpu_host(
                            dec_all.data(), dec_all.size(), clens, crcs);
                    } catch (...) {
                        crc_gpu_ok = false;
                    }
                    if (!crc_gpu_ok || crcs.size() != metas.size()) {
                        crcs.resize(metas.size());
                        size_t off = 0;
                        for (size_t i = 0; i < metas.size(); ++i) {
                            crcs[i] = crc32_buf(dec_all.data() + off, (size_t)clens[i]);
                            off += (size_t)clens[i];
                        }
                    }
                    for (size_t i = 0; i < metas.size(); ++i)
                        if (crcs[i] != metas[i].crc)
                            throw std::runtime_error("chunk corrompido (CRC32 nao confere)");
                    uint64_t acum = 0;
                    for (size_t i = 0; i < metas.size(); ++i) {
                        acum += metas[i].clen;
                        if (cb) cb(acum, total, user);
                        gpurar_checar_cancelamento();
                    }
                    out.b.swap(dec_all);
                    return out.b;
                }
            }
        }
    }
#endif
    for (uint64_t ci = 0; ci < nchunks; ++ci) {
        gpurar_checar_cancelamento();
        uint64_t clen = r.u64();
        uint32_t crc = r.u32();
        uint64_t comp = r.u64();
        uint8_t alg_chunk = alg_hdr;
        if (versao == 2) alg_chunk = r.u8();
        if (clen > GPURAR_MAX_CHUNK) throw std::runtime_error("chunk grande demais (limite 16 MiB)");
        if (comp > (1ull << 31)) throw std::runtime_error("tamanho de chunk invalido");
        if ((uint64_t)clen > max_out - (uint64_t)out.b.size())
            throw std::runtime_error("saida .gpurar excede o limite (zip bomb?)");
        const uint8_t* payload = r.bytes((size_t)comp);
        std::vector<uint8_t> dec;
        if (alg_chunk == 0) {
            if (comp != clen) throw std::runtime_error("chunk corrompido (tamanho)");
            dec.assign(payload, payload + (size_t)comp);
        } else if (alg_chunk == 1 || alg_chunk == 2 || codec_existe_implementado(alg_chunk)) {
            dec = decode_payload(payload, (size_t)comp, (int)alg_chunk, clen);
        } else {
            throw std::runtime_error("algoritmo de chunk nao suportado");
        }
        if (dec.size() != (size_t)clen) throw std::runtime_error("chunk corrompido (tamanho)");
        if (crc32_buf(dec.data(), dec.size()) != crc) throw std::runtime_error("chunk corrompido (CRC32 nao confere)");
        out.b.insert(out.b.end(), dec.begin(), dec.end());
        if (cb) cb((uint64_t)out.b.size(), total, user);
        gpurar_checar_cancelamento();
    }
    if (nchunks == 0 && cb) cb(0, total, user);
    if (r.off != r.len) throw std::runtime_error("dados extras no final do arquivo .gpurar");
    return out.b;
}

// ---------------------------------------------------------------------------
// Deflate (RFC 1951): encoder dinâmico/fixo/stored + inflate, em CPU nativo
// ---------------------------------------------------------------------------
const int DL_LEN_BASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                             35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const int DL_LEN_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                              3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const int DL_DIST_BASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                              257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                              8193, 12289, 16385, 24577};
const int DL_DIST_EXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                               7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
const int DL_CL_ORDER[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

inline int def_len_sym(int L, int& eb, int& base) {
    for (int i = 0; i < 29; ++i) {
        int hi = (i == 28) ? 259 : DL_LEN_BASE[i + 1];
        if (L >= DL_LEN_BASE[i] && L < hi) {
            eb = DL_LEN_EXTRA[i];
            base = DL_LEN_BASE[i];
            return 257 + i;
        }
    }
    throw std::runtime_error("comprimento Deflate invalido");
}

inline int def_dist_sym(int D, int& eb, int& base) {
    for (int i = 0; i < 30; ++i) {
        int hi = (i == 29) ? 32769 : DL_DIST_BASE[i + 1];
        if (D >= DL_DIST_BASE[i] && D < hi) {
            eb = DL_DIST_EXTRA[i];
            base = DL_DIST_BASE[i];
            return i;
        }
    }
    throw std::runtime_error("distancia Deflate invalida");
}

struct BitWriter {
    std::vector<uint8_t> out;
    uint64_t nbits = 0;
    void put(uint32_t v, int n) {
        for (int k = 0; k < n; ++k) {
            if ((nbits & 7) == 0) out.push_back(0);
            if ((v >> k) & 1u) out.back() |= (uint8_t)(1u << (nbits & 7));
            ++nbits;
        }
    }
    void align() {
        while (nbits & 7) put(0, 1);
    }
    void bytes(const uint8_t* p, size_t n) {
        out.insert(out.end(), p, p + n);
        nbits += (uint64_t)n * 8;
    }
};

struct DTok {
    uint16_t len;   // 0 = literal
    uint16_t dist;
    uint8_t lit;
};

std::vector<DTok> lz77_tokens_greedy(const uint8_t* data, size_t n, int max_chain = 128) {
    std::vector<DTok> toks;
    if (n == 0) return toks;
    toks.reserve(n / 2 + 16);
    const uint32_t HBITS = 20;
    const uint32_t HSIZE = 1u << HBITS;
    std::vector<int32_t> head(HSIZE, -1);
    std::vector<int32_t> prev(n, -1);
    auto hash3 = [&](size_t pos) -> uint32_t {
        uint32_t h = (uint32_t)data[pos];
        h = h * 257u + data[pos + 1];
        h = h * 257u + data[pos + 2];
        h *= 2654435761u;
        return (h >> (32 - HBITS)) & (HSIZE - 1);
    };
    size_t i = 0;
    while (i < n) {
        int best_len = 0, best_dist = 0;
        if (i + 2 < n) {
            uint32_t h = hash3(i);
            int32_t cand = head[h];
            prev[i] = cand;
            head[h] = (int32_t)i;
            int limit = (int)std::min<size_t>(258, n - i);
            int min_cand = (int)(i > 32768 ? i - 32768 : 0);
            int chain = 0;
            while (cand >= 0 && chain < max_chain) {
                if (cand < min_cand) break;
                int d = (int)i - cand;
                if (d <= 0) break;
                if (best_len < limit &&
                    data[(size_t)cand + (size_t)best_len] == data[i + (size_t)best_len]) {
                    int l = 0;
                    while (l < limit &&
                           data[(size_t)cand + (size_t)l] == data[i + (size_t)l]) {
                        ++l;
                    }
                    if (l > best_len) {
                        best_len = l;
                        best_dist = d;
                        if (best_len >= limit) break;
                    }
                }
                cand = prev[(size_t)cand];
                ++chain;
            }
        }
        if (best_len >= 3) {
            toks.push_back({(uint16_t)best_len, (uint16_t)best_dist, 0});
            for (size_t k = i + 1; k < i + (size_t)best_len && k + 2 < n; ++k) {
                uint32_t hk = hash3(k);
                prev[k] = head[hk];
                head[hk] = (int32_t)k;
            }
            i += (size_t)best_len;
        } else {
            toks.push_back({0, 0, data[i]});
            ++i;
        }
    }
    return toks;
}

void fixed_huffman_tables(std::vector<int>& ll_len, std::vector<uint32_t>& ll_code,
                          std::vector<int>& d_len, std::vector<uint32_t>& d_code) {
    ll_len.assign(288, 0);
    for (int i = 0; i <= 143; ++i) ll_len[(size_t)i] = 8;
    for (int i = 144; i <= 255; ++i) ll_len[(size_t)i] = 9;
    for (int i = 256; i <= 279; ++i) ll_len[(size_t)i] = 7;
    for (int i = 280; i <= 287; ++i) ll_len[(size_t)i] = 8;
    canonical_codes(ll_len, 288, ll_code);
    d_len.assign(32, 5);
    canonical_codes(d_len, 32, d_code);
}

uint64_t deflate_tokens_bits(const std::vector<DTok>& toks, const std::vector<int>& ll_len,
                             const std::vector<int>& d_len) {
    uint64_t bits = (uint64_t)ll_len[256];  // EOB
    for (const DTok& t : toks) {
        if (t.len == 0) {
            bits += (uint64_t)ll_len[t.lit];
        } else {
            int eb, b;
            int sym = def_len_sym((int)t.len, eb, b);
            bits += (uint64_t)(ll_len[(size_t)sym] + eb);
            int de, db;
            int ds = def_dist_sym((int)t.dist, de, db);
            bits += (uint64_t)(d_len[(size_t)ds] + de);
        }
    }
    return bits;
}

struct DynHeader {
    std::vector<int> len_ll, len_d, len_cl;
    std::vector<uint32_t> code_ll, code_d, code_cl;
    std::vector<std::pair<int, int>> rle;
    int hlit = 257, hdist = 1, hclen = 4;
    uint64_t bits = 0;
};

DynHeader build_dyn_header(const std::vector<DTok>& toks) {
    std::vector<uint64_t> cll(286, 0), cd(30, 0);
    for (const DTok& t : toks) {
        if (t.len == 0) {
            cll[t.lit]++;
        } else {
            int eb, b, de, db;
            cll[(size_t)def_len_sym((int)t.len, eb, b)]++;
            cd[(size_t)def_dist_sym((int)t.dist, de, db)]++;
        }
    }
    cll[256]++;
    bool tem_d = false;
    for (uint64_t c : cd) if (c > 0) { tem_d = true; break; }
    if (!tem_d) cd[0] = 1;
    DynHeader dh;
    huffman_lengths(cll, 286, 15, dh.len_ll);
    huffman_lengths(cd, 30, 15, dh.len_d);
    canonical_codes(dh.len_ll, 286, dh.code_ll);
    canonical_codes(dh.len_d, 30, dh.code_d);
    dh.hlit = 286;
    while (dh.hlit > 257 && dh.len_ll[(size_t)(dh.hlit - 1)] == 0) dh.hlit--;
    dh.hdist = 30;
    while (dh.hdist > 1 && dh.len_d[(size_t)(dh.hdist - 1)] == 0) dh.hdist--;
    std::vector<int> comb;
    comb.reserve((size_t)dh.hlit + (size_t)dh.hdist);
    for (int i = 0; i < dh.hlit; ++i) comb.push_back(dh.len_ll[(size_t)i]);
    for (int i = 0; i < dh.hdist; ++i) comb.push_back(dh.len_d[(size_t)i]);
    size_t i = 0;
    while (i < comb.size()) {
        int v = comb[i];
        size_t j = i;
        while (j < comb.size() && comb[j] == v) ++j;
        size_t run = j - i;
        if (v == 0) {
            while (run > 0) {
                if (run >= 11) {
                    size_t c = std::min<size_t>(run, 138);
                    dh.rle.push_back({18, (int)c});
                    run -= c;
                } else if (run >= 3) {
                    size_t c = std::min<size_t>(run, 10);
                    dh.rle.push_back({17, (int)c});
                    run -= c;
                } else {
                    dh.rle.push_back({0, 0});
                    run--;
                }
            }
        } else {
            dh.rle.push_back({v, 0});
            run--;
            while (run > 0) {
                if (run >= 4) {
                    size_t c = std::min<size_t>(run, 6);
                    dh.rle.push_back({16, (int)c});
                    run -= c;
                } else if (run == 3) {
                    dh.rle.push_back({16, 3});
                    run -= 3;
                } else {
                    dh.rle.push_back({v, 0});
                    run--;
                }
            }
        }
        i = j;
    }
    std::vector<uint64_t> ccl(19, 0);
    for (auto& rc : dh.rle) ccl[(size_t)rc.first]++;
    huffman_lengths(ccl, 19, 7, dh.len_cl);
    canonical_codes(dh.len_cl, 19, dh.code_cl);
    dh.hclen = 19;
    while (dh.hclen > 4 && dh.len_cl[(size_t)DL_CL_ORDER[dh.hclen - 1]] == 0) dh.hclen--;
    uint64_t bits = 5 + 5 + 4 + 3 * (uint64_t)dh.hclen;
    for (auto& rc : dh.rle) {
        int sym = rc.first;
        int l = dh.len_cl[(size_t)sym];
        if (l <= 0) throw std::runtime_error("arvore de comprimentos Deflate invalida");
        bits += (uint64_t)l;
        if (sym == 16) bits += 2;
        else if (sym == 17) bits += 3;
        else if (sym == 18) bits += 7;
    }
    dh.bits = bits;
    return dh;
}

void deflate_emit_tokens(BitWriter& w, const std::vector<DTok>& toks,
                         const std::vector<int>& ll_len, const std::vector<uint32_t>& ll_code,
                         const std::vector<int>& d_len, const std::vector<uint32_t>& d_code) {
    for (const DTok& t : toks) {
        if (t.len == 0) {
            int s = t.lit;
            int l = ll_len[(size_t)s];
            w.put(rev_bits(ll_code[(size_t)s], l), l);
        } else {
            int eb, b;
            int sym = def_len_sym((int)t.len, eb, b);
            int l = ll_len[(size_t)sym];
            w.put(rev_bits(ll_code[(size_t)sym], l), l);
            if (eb) w.put((uint32_t)((int)t.len - b), eb);
            int de, db;
            int ds = def_dist_sym((int)t.dist, de, db);
            int dl = d_len[(size_t)ds];
            w.put(rev_bits(d_code[(size_t)ds], dl), dl);
            if (de) w.put((uint32_t)((int)t.dist - db), de);
        }
    }
    int l = ll_len[256];
    w.put(rev_bits(ll_code[256], l), l);
}

void deflate_emit_fixed(BitWriter& w, const std::vector<DTok>& toks, bool final,
                        const std::vector<int>& ll_len, const std::vector<uint32_t>& ll_code,
                        const std::vector<int>& d_len, const std::vector<uint32_t>& d_code) {
    w.put(final ? 1u : 0u, 1);
    w.put(1u, 2);  // BTYPE=01
    deflate_emit_tokens(w, toks, ll_len, ll_code, d_len, d_code);
}

void deflate_emit_dynamic(BitWriter& w, const std::vector<DTok>& toks, const DynHeader& dh,
                          bool final) {
    w.put(final ? 1u : 0u, 1);
    w.put(2u, 2);  // BTYPE=10
    w.put((uint32_t)(dh.hlit - 257), 5);
    w.put((uint32_t)(dh.hdist - 1), 5);
    w.put((uint32_t)(dh.hclen - 4), 4);
    for (int i = 0; i < dh.hclen; ++i) {
        w.put((uint32_t)dh.len_cl[(size_t)DL_CL_ORDER[i]], 3);
    }
    for (auto& rc : dh.rle) {
        int sym = rc.first, cnt = rc.second;
        int l = dh.len_cl[(size_t)sym];
        w.put(rev_bits(dh.code_cl[(size_t)sym], l), l);
        if (sym == 16) w.put((uint32_t)(cnt - 3), 2);
        else if (sym == 17) w.put((uint32_t)(cnt - 3), 3);
        else if (sym == 18) w.put((uint32_t)(cnt - 11), 7);
    }
    deflate_emit_tokens(w, toks, dh.len_ll, dh.code_ll, dh.len_d, dh.code_d);
}

uint64_t stored_block_bits(const BitWriter& w, size_t n) {
    uint64_t bits = 0;
    size_t rem = n;
    uint64_t off = w.nbits & 7;
    while (rem > 0) {
        size_t sub = std::min<size_t>(rem, 65535);
        uint64_t pad = (8 - ((off + 3) % 8)) % 8;
        uint64_t b = 3 + pad + 32 + 8 * (uint64_t)sub;
        bits += b;
        off = (off + b) % 8;
        rem -= sub;
    }
    return bits;
}

void deflate_emit_stored(BitWriter& w, const uint8_t* data, size_t n, bool final) {
    size_t pos = 0;
    do {
        size_t sub = std::min<size_t>(n - pos, 65535);
        bool ultimo = (pos + sub >= n);
        w.put((final && ultimo) ? 1u : 0u, 1);
        w.put(0u, 2);
        w.align();
        uint16_t len = (uint16_t)sub;
        uint16_t nlen = (uint16_t)(~len);
        w.out.push_back((uint8_t)(len & 0xFF));
        w.out.push_back((uint8_t)(len >> 8));
        w.out.push_back((uint8_t)(nlen & 0xFF));
        w.out.push_back((uint8_t)(nlen >> 8));
        w.nbits += 32;
        w.bytes(data + pos, sub);
        pos += sub;
    } while (pos > 0 && pos < n);
}

struct HuffTable {
    int maxlen = 0;
    std::vector<int32_t> sym;
    std::vector<uint8_t> len;
};

HuffTable build_decode_table(const std::vector<int>& lens, int max_allowed) {
    int maxl = 0;
    for (int l : lens) if (l > maxl) maxl = l;
    HuffTable t;
    if (maxl == 0) return t;
    if (maxl > max_allowed) throw std::runtime_error("tabela Huffman Deflate invalida");
    t.maxlen = maxl;
    size_t sz = (size_t)1 << maxl;
    t.sym.assign(sz, -1);
    t.len.assign(sz, 0);
    std::vector<uint32_t> codes;
    canonical_codes(lens, (int)lens.size(), codes);
    for (size_t s = 0; s < lens.size(); ++s) {
        int l = lens[s];
        if (l <= 0) continue;
        if (l > 16) throw std::runtime_error("tabela Huffman Deflate invalida");
        uint32_t c = rev_bits(codes[s], l);
        size_t step = (size_t)1 << l;
        for (size_t idx = c; idx < sz; idx += step) {
            t.len[idx] = (uint8_t)l;
            t.sym[idx] = (int32_t)s;
        }
    }
    return t;
}

struct BitReader {
    const uint8_t* p;
    size_t len;
    size_t pos = 0;
    int bit = 0;
    uint64_t restantes() const {
        uint64_t usado = (uint64_t)pos * 8 + (uint64_t)bit;
        uint64_t total = (uint64_t)len * 8;
        return total > usado ? total - usado : 0;
    }
    uint32_t peek(int n) const {
        uint64_t v = 0;
        for (int i = 0; i < 4 && pos + (size_t)i < len; ++i) {
            v |= (uint64_t)p[pos + (size_t)i] << (8 * i);
        }
        v >>= bit;
        return (uint32_t)(v & ((n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u)));
    }
    void drop(int n) {
        bit += n;
        while (bit >= 8) {
            bit -= 8;
            pos++;
        }
    }
    uint32_t bits(int n) {
        if (n > 0 && (uint64_t)n > restantes()) throw std::runtime_error("stream Deflate truncado");
        uint32_t v = peek(n);
        drop(n);
        return v;
    }
    void align() {
        if (bit) {
            bit = 0;
            if (pos < len) pos++;
        }
    }
};

int deflate_decode_sym(BitReader& br, const HuffTable& t) {
    if (t.sym.empty()) throw std::runtime_error("tabela Huffman Deflate vazia");
    uint64_t disp = br.restantes();
    if (disp == 0) throw std::runtime_error("stream Deflate truncado");
    uint32_t v = br.peek(t.maxlen);
    uint8_t l = t.len[v];
    int32_t s = t.sym[v];
    if (l == 0 || s < 0) throw std::runtime_error("codigo Huffman invalido no Deflate");
    if ((uint64_t)l > disp) throw std::runtime_error("stream Deflate truncado");
    br.drop(l);
    return s;
}

std::vector<DTok> lz77_tokens_opt(const uint8_t* data, size_t n, int podar, int iteracoes) {
    // Parsing ótimo: Pareto em CPU + DP com custos de Huffman (lz77_cpu.cpp).
    static thread_local std::vector<int32_t> bs, bl, bd;
    if (bs.size() < n) {
        bs.resize(n);
        bl.resize(n);
        bd.resize(n);
    }
    int64_t cnt = 0, bits_est = 0;
    int rc = gpurar_lz77_opt_cpu(data, (uint32_t)n, 3, 258, 32768, 128, 0, iteracoes, podar,
                                 bs.data(), bl.data(), bd.data(), &cnt, &bits_est);
    if (rc != 0) throw std::runtime_error("parsing otimo de CPU falhou");
    if (cnt < 0 || (uint64_t)cnt > (uint64_t)n) throw std::runtime_error("parsing otimo invalido");
    std::vector<DTok> toks;
    toks.reserve(n / 2 + 16);
    size_t mi = 0, pos = 0;
    while (pos < n) {
        if (mi < (size_t)cnt && (size_t)bs[mi] == pos) {
            int L = bl[mi], D = bd[mi];
            if (L < 3 || L > 258 || D < 1 || D > 32768 || (size_t)mi >= (size_t)cnt)
                throw std::runtime_error("parsing otimo invalido (match)");
            toks.push_back({(uint16_t)L, (uint16_t)D, 0});
            pos += (size_t)L;
            ++mi;
        } else {
            if (mi < (size_t)cnt && (size_t)bs[mi] < pos)
                throw std::runtime_error("parsing otimo invalido (sobreposicao)");
            toks.push_back({0, 0, data[pos]});
            ++pos;
        }
    }
    if (mi != (size_t)cnt) throw std::runtime_error("parsing otimo invalido (sobras)");
    return toks;
}

std::vector<uint8_t> deflate_compress_cpp(const uint8_t* in, size_t n, size_t chunk_size,
                                          int parsing = 0, int podar = 3, int iteracoes = 3,
                                          int workers = 0,
                                          gpurar_cb_progresso cb = nullptr, void* user = nullptr) {
    if (parsing != 0 && parsing != 1) throw std::runtime_error("parsing invalido (0=guloso, 1=otimo)");
    if (podar < 0) throw std::runtime_error("podar invalido");
    if (iteracoes < 1) throw std::runtime_error("iteracoes invalido");
    if (workers < 0) throw std::runtime_error("workers invalido");
    if (chunk_size == 0) chunk_size = 1 << 20;
    if ((uint64_t)chunk_size > GPURAR_MAX_CHUNK)
        throw std::runtime_error("chunk_size invalido (maximo 16 MiB no nucleo nativo)");
    BitWriter w;
    std::vector<int> fll_l, fdl_l;
    std::vector<uint32_t> fll_c, fdl_c;
    fixed_huffman_tables(fll_l, fll_c, fdl_l, fdl_c);
    if (n == 0) {
        w.put(1u, 1);
        w.put(1u, 2);
        int l = fll_l[256];
        w.put(rev_bits(fll_c[256], l), l);
        w.align();
        if (cb) cb(0, 0, user);
        return w.out;
    }
    size_t nchunks = (n + chunk_size - 1) / chunk_size;
    auto calcular = [&](size_t ci) -> std::vector<DTok> {
        size_t off = ci * chunk_size;
        size_t clen = std::min(chunk_size, n - off);
        return (parsing == 1) ? lz77_tokens_opt(in + off, clen, podar, iteracoes)
                              : lz77_tokens_greedy(in + off, clen, 128);
    };
    auto emitir = [&](size_t ci, const std::vector<DTok>& toks) {
        size_t off = ci * chunk_size;
        size_t clen = std::min(chunk_size, n - off);
        bool final = ci + 1 == nchunks;
        DynHeader dh = build_dyn_header(toks);
        uint64_t dyn_cost = 3 + dh.bits + deflate_tokens_bits(toks, dh.len_ll, dh.len_d);
        uint64_t fix_cost = 3 + deflate_tokens_bits(toks, fll_l, fdl_l);
        uint64_t sto_cost = stored_block_bits(w, clen);
        if (sto_cost <= dyn_cost && sto_cost <= fix_cost) {
            deflate_emit_stored(w, in + off, clen, final);
        } else if (fix_cost <= dyn_cost) {
            deflate_emit_fixed(w, toks, final, fll_l, fll_c, fdl_l, fdl_c);
        } else {
            deflate_emit_dynamic(w, toks, dh, final);
        }
        if (cb) cb((uint64_t)(off + clen), (uint64_t)n, user);
    };
    int hw = (int)std::thread::hardware_concurrency();
    if (hw < 1) hw = 1;
    int nt = workers > 0 ? workers : std::min(hw, 8);
    if (nt < 1) nt = 1;
    if (nchunks <= 1 || nt <= 1) {
        for (size_t ci = 0; ci < nchunks; ++ci) emitir(ci, calcular(ci));
    } else {
        // workers>1 (ou workers=0 = automático até 8): gera tokens de lotes de
        // chunks em paralelo (thread_local nos buffers do LZ77/DP); a emissão
        // dos blocos e o callback de progresso ficam na thread principal.
        size_t B = (size_t)nt;
        std::vector<std::vector<DTok>> slots(B);
        std::vector<std::exception_ptr> erros(B);
        for (size_t base = 0; base < nchunks; base += B) {
            size_t q = std::min<size_t>(B, nchunks - base);
            std::vector<std::thread> ths;
            ths.reserve(q);
            for (size_t k = 0; k < q; ++k) {
                erros[k] = nullptr;
                ths.emplace_back([&, k, base]() {
                    try {
                        slots[k] = calcular(base + k);
                    } catch (...) {
                        erros[k] = std::current_exception();
                    }
                });
            }
            for (auto& t : ths) t.join();
            for (size_t k = 0; k < q; ++k)
                if (erros[k]) std::rethrow_exception(erros[k]);
            for (size_t k = 0; k < q; ++k) emitir(base + k, slots[k]);
        }
    }
    w.align();
    return w.out;
}

std::vector<uint8_t> deflate_decompress_cpp(const uint8_t* in, size_t n, uint64_t max_out,
                                            gpurar_cb_progresso cb = nullptr, void* user = nullptr,
                                            size_t* consumido = nullptr) {
    BitReader br{in, n, 0, 0};
    std::vector<uint8_t> out;
    if (consumido) *consumido = 0;
    if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
    bool final = false;
    while (!final) {
        final = br.bits(1) != 0;
        int btype = (int)br.bits(2);
        if (btype == 0) {
            br.align();
            if (br.pos + 4 > br.len) throw std::runtime_error("bloco stored truncado");
            uint16_t len = (uint16_t)(br.p[br.pos] | ((uint16_t)br.p[br.pos + 1] << 8));
            uint16_t nlen = (uint16_t)(br.p[br.pos + 2] | ((uint16_t)br.p[br.pos + 3] << 8));
            br.pos += 4;
            if ((uint16_t)(len ^ 0xFFFF) != nlen) throw std::runtime_error("LEN/NLEN invalido");
            if (br.pos + len > br.len) throw std::runtime_error("bloco stored truncado");
            if ((uint64_t)len > max_out - (uint64_t)out.size())
                throw std::runtime_error("saida Deflate excede o limite");
            out.insert(out.end(), br.p + br.pos, br.p + br.pos + len);
            br.pos += len;
            if (cb) cb((uint64_t)out.size(), 0, user);
            continue;
        }
        HuffTable llt, dt;
        if (btype == 1) {
            std::vector<int> ll_l, dl_l;
            std::vector<uint32_t> lc, dc;
            fixed_huffman_tables(ll_l, lc, dl_l, dc);
            llt = build_decode_table(ll_l, 9);
            dt = build_decode_table(dl_l, 5);
        } else if (btype == 2) {
            int hlit = (int)br.bits(5) + 257;
            int hdist = (int)br.bits(5) + 1;
            int hclen = (int)br.bits(4) + 4;
            if (hlit > 288 || hdist > 32) throw std::runtime_error("cabecalho dinamico invalido");
            std::vector<int> cl(19, 0);
            for (int i = 0; i < hclen; ++i) cl[(size_t)DL_CL_ORDER[i]] = (int)br.bits(3);
            HuffTable clt = build_decode_table(cl, 7);
            std::vector<int> all;
            all.reserve((size_t)(hlit + hdist));
            while ((int)all.size() < hlit + hdist) {
                int sym = deflate_decode_sym(br, clt);
                if (sym <= 15) {
                    all.push_back(sym);
                } else if (sym == 16) {
                    int rep = 3 + (int)br.bits(2);
                    if (all.empty() || (int)all.size() + rep > hlit + hdist)
                        throw std::runtime_error("RLE de comprimentos invalido");
                    int prev = all.back();
                    for (int k = 0; k < rep; ++k) all.push_back(prev);
                } else if (sym == 17) {
                    int rep = 3 + (int)br.bits(3);
                    if ((int)all.size() + rep > hlit + hdist)
                        throw std::runtime_error("RLE de comprimentos invalido");
                    for (int k = 0; k < rep; ++k) all.push_back(0);
                } else if (sym == 18) {
                    int rep = 11 + (int)br.bits(7);
                    if ((int)all.size() + rep > hlit + hdist)
                        throw std::runtime_error("RLE de comprimentos invalido");
                    for (int k = 0; k < rep; ++k) all.push_back(0);
                } else {
                    throw std::runtime_error("simbolo de comprimento invalido");
                }
            }
            std::vector<int> ll_l(all.begin(), all.begin() + hlit);
            ll_l.resize(288, 0);
            std::vector<int> dl_l(all.begin() + hlit, all.end());
            dl_l.resize(32, 0);
            llt = build_decode_table(ll_l, 15);
            dt = build_decode_table(dl_l, 15);
        } else {
            throw std::runtime_error("BTYPE Deflate invalido");
        }
        for (;;) {
            int sym = deflate_decode_sym(br, llt);
            if (sym < 256) {
                if ((uint64_t)out.size() >= max_out)
                    throw std::runtime_error("saida Deflate excede o limite");
                out.push_back((uint8_t)sym);
            } else if (sym == 256) {
                break;
            } else if (sym <= 285) {
                int idx = sym - 257;
                int len = DL_LEN_BASE[idx];
                if (DL_LEN_EXTRA[idx]) len += (int)br.bits(DL_LEN_EXTRA[idx]);
                if (len < 3 || len > 258) throw std::runtime_error("comprimento Deflate invalido");
                int ds = deflate_decode_sym(br, dt);
                if (ds < 0 || ds >= 30) throw std::runtime_error("codigo de distancia invalido");
                int dist = DL_DIST_BASE[ds];
                if (DL_DIST_EXTRA[ds]) dist += (int)br.bits(DL_DIST_EXTRA[ds]);
                if (dist <= 0 || dist > 32768 || (size_t)dist > out.size())
                    throw std::runtime_error("distancia Deflate invalida");
                if ((uint64_t)len > max_out - (uint64_t)out.size())
                    throw std::runtime_error("saida Deflate excede o limite");
                for (int k = 0; k < len; ++k) {
                    uint8_t b = out[out.size() - (size_t)dist];
                    out.push_back(b);
                }
            } else {
                throw std::runtime_error("simbolo litlen Deflate invalido");
            }
        }
        if (cb) cb((uint64_t)out.size(), 0, user);
    }
    if (consumido) *consumido = br.pos + (br.bit ? 1 : 0);
    return out;
}

bool copiar_saida(const std::vector<uint8_t>& v, uint8_t** out, uint64_t* out_len) {
    if (!out || !out_len) return false;
    size_t n = v.size();
    uint8_t* p = (uint8_t*)std::malloc(n ? n : 1);
    if (!p) return false;
    if (n) std::memcpy(p, v.data(), n);
    *out = p;
    *out_len = (uint64_t)n;
    return true;
}

void codec_preencher_info(const CodecDef& d, gpurar_codec_info* out) {
    std::memset(out, 0, sizeof(*out));
    out->id = d.id;
    std::snprintf(out->nome, sizeof(out->nome), "%s", d.nome);
    std::snprintf(out->descricao, sizeof(out->descricao), "%s", d.descricao);
    std::snprintf(out->licenca, sizeof(out->licenca), "%s", d.licenca);
    out->faixa = d.faixa;
    out->implementado = d.implementado;
    out->gpu = d.gpu;
    out->nivel_min = d.nivel_min;
    out->nivel_max = d.nivel_max;
    out->filtros = d.filtros;
}

}  // namespace

extern "C" {

GPURAR_EXPORT int GPURAR_API(gpurar_compress)(const uint8_t* in, uint64_t n,
                                              uint64_t chunk_size, int32_t algoritmo,
                                              uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_compress_cpp(in, (size_t)n, (size_t)chunk_size, (int)algoritmo);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(gpurar_decompress)(const uint8_t* in, uint64_t n,
                                                uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_decompress_cpp(in, (size_t)n, GPURAR_MAX_SAIDA_PADRAO);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// Como gpurar_decompress, mas recusa saidas acima de max_out bytes
// (max_out == 0 recusa qualquer saida nao vazia; teto absoluto 4 GiB).
GPURAR_EXPORT int GPURAR_API(gpurar_decompress_limit)(const uint8_t* in, uint64_t n,
                                                      uint64_t max_out, uint8_t** out,
                                                      uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_decompress_cpp(in, (size_t)n, max_out);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(deflate_compress)(const uint8_t* in, uint64_t n,
                                               uint64_t chunk_size, uint8_t** out,
                                               uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = deflate_compress_cpp(in, (size_t)n, (size_t)chunk_size);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(deflate_decompress)(const uint8_t* in, uint64_t n,
                                                 uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res =
            deflate_decompress_cpp(in, (size_t)n, GPURAR_MAX_SAIDA_PADRAO);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// Compressao Deflate com opcoes: parsing 0=guloso / 1=otimo (DP de CPU),
// podar>=0, iteracoes>=1; workers>0 = threads por chunk (0 = automatico ate 8).
GPURAR_EXPORT int GPURAR_API(deflate_compress_ex)(const uint8_t* in, uint64_t n,
                                                  uint64_t chunk_size, int32_t parsing,
                                                  int32_t podar, int32_t iteracoes,
                                                  int32_t workers, uint8_t** out,
                                                  uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (workers < 0) throw std::runtime_error("workers invalido");
        std::vector<uint8_t> res = deflate_compress_cpp(
            in, (size_t)n, (size_t)chunk_size, (int)parsing, (int)podar, (int)iteracoes,
            (int)workers);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// Inflate com limite de saida explicito em bytes
// (max_out == 0 recusa qualquer saida nao vazia; teto absoluto 4 GiB).
GPURAR_EXPORT int GPURAR_API(deflate_decompress_limit)(const uint8_t* in, uint64_t n,
                                                       uint64_t max_out, uint8_t** out,
                                                       uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = deflate_decompress_cpp(in, (size_t)n, max_out);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// Variantes com callback de progresso (chamado por chunk/bloco no host).
GPURAR_EXPORT int GPURAR_API(gpurar_compress_progresso)(const uint8_t* in, uint64_t n,
                                                        uint64_t chunk_size, int32_t algoritmo,
                                                        gpurar_cb_progresso cb, void* user,
                                                        uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_compress_cpp(
            in, (size_t)n, (size_t)chunk_size, (int)algoritmo, cb, user);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(gpurar_decompress_limit_progresso)(const uint8_t* in, uint64_t n,
                                                                uint64_t max_out,
                                                                gpurar_cb_progresso cb,
                                                                void* user, uint8_t** out,
                                                                uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_decompress_cpp(in, (size_t)n, max_out, cb, user);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(deflate_compress_ex_progresso)(
    const uint8_t* in, uint64_t n, uint64_t chunk_size, int32_t parsing, int32_t podar,
    int32_t iteracoes, int32_t workers, gpurar_cb_progresso cb, void* user, uint8_t** out,
    uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (workers < 0) throw std::runtime_error("workers invalido");
        std::vector<uint8_t> res = deflate_compress_cpp(
            in, (size_t)n, (size_t)chunk_size, (int)parsing, (int)podar, (int)iteracoes,
            (int)workers, cb, user);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(deflate_decompress_limit_progresso)(
    const uint8_t* in, uint64_t n, uint64_t max_out, gpurar_cb_progresso cb, void* user,
    uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = deflate_decompress_cpp(in, (size_t)n, max_out, cb, user);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// ---------------------------------------------------------------------------
// Registro/API dos codecs da Fase 6 (Onda 0). Header: gpurar_codec_api.h.
// ---------------------------------------------------------------------------
GPURAR_EXPORT int GPURAR_API(codec_total)() { return (int)kCodecsTotal; }

GPURAR_EXPORT int GPURAR_API(codec_info_por_indice)(int idx, gpurar_codec_info* out) {
    if (!out) {
        g_erro = "info nula";
        return 1;
    }
    if (idx < 0 || (size_t)idx >= kCodecsTotal) {
        g_erro = "indice de codec invalido";
        return 1;
    }
    codec_preencher_info(kCodecs[(size_t)idx], out);
    return 0;
}

GPURAR_EXPORT int GPURAR_API(codec_info_por_id)(int id, gpurar_codec_info* out) {
    if (!out) {
        g_erro = "info nula";
        return 1;
    }
    const CodecDef* d = codec_por_id(id);
    if (!d) {
        g_erro = "codec desconhecido";
        return 1;
    }
    codec_preencher_info(*d, out);
    return 0;
}

GPURAR_EXPORT int GPURAR_API(codec_id_por_nome)(const char* nome) {
    const CodecDef* d = codec_por_nome(nome);
    return d ? d->id : -1;
}

GPURAR_EXPORT int GPURAR_API(codec_comprimir)(int id, const uint8_t* in, uint64_t n,
                                              int32_t nivel, int32_t filtro,
                                              gpurar_cb_progresso cb, void* user,
                                              uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (id < 3) throw std::runtime_error("codec_comprimir generico cobre IDs >= 3; use gpurar_compress para alg1/alg2");
        static const uint8_t vazio = 0;
        const uint8_t* ptr = in ? in : &vazio;
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = codec_encode_payload(id, ptr, (size_t)n, (int)nivel, (int)filtro);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(codec_descomprimir)(int id, const uint8_t* in, uint64_t n,
                                                  uint64_t max_out, gpurar_cb_progresso cb,
                                                  void* user, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (id < 3) throw std::runtime_error("codec_descomprimir generico cobre IDs >= 3; use gpurar_decompress para alg1/alg2");
        if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = codec_decode_payload(id, in, (size_t)n, UINT64_MAX, max_out);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// Frames padrao de stream (Onda 1): LZ4 frame (id 3) e Snappy framing (id 4).
GPURAR_EXPORT int GPURAR_API(codec_frame_comprimir)(
    int id, const uint8_t* in, uint64_t n, int32_t nivel, gpurar_cb_progresso cb, void* user,
    uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        const CodecDef* d = codec_por_id(id);
        if (!d || (id != GPURAR_CODEC_LZ4 && id != GPURAR_CODEC_SNAPPY))
            throw std::runtime_error("frame de stream so suportado para lz4 (3) e snappy (4)");
        codec_validar_opcoes(*d, (int)nivel, 0);
        if (n > GPURAR_MAX_SAIDA_ABS) throw std::runtime_error("entrada grande demais para frame");
        static const uint8_t vazio = 0;
        const uint8_t* ptr = in ? in : &vazio;
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = (id == GPURAR_CODEC_LZ4)
                                        ? codec_lz4_frame_enc(ptr, (size_t)n, (int)nivel)
                                        : codec_snappy_frame_enc(ptr, (size_t)n, (int)nivel);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(codec_frame_descomprimir)(
    int id, const uint8_t* in, uint64_t n, uint64_t max_out, gpurar_cb_progresso cb,
    void* user, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (id != GPURAR_CODEC_LZ4 && id != GPURAR_CODEC_SNAPPY)
            throw std::runtime_error("frame de stream so suportado para lz4 (3) e snappy (4)");
        if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = (id == GPURAR_CODEC_LZ4)
                                        ? codec_lz4_frame_dec(in, (size_t)n, max_out)
                                        : codec_snappy_frame_dec(in, (size_t)n, max_out);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(gpurar_compress_ex_progresso)(
    const uint8_t* in, uint64_t n, uint64_t chunk_size, int32_t algoritmo, int32_t nivel,
    int32_t filtro, gpurar_cb_progresso cb, void* user, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_compress_cpp(
            in, (size_t)n, (size_t)chunk_size, (int)algoritmo, cb, user, (int)nivel, (int)filtro);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT uint32_t GPURAR_API(crc32)(const uint8_t* in, uint64_t n) {
    return crc32_buf(in, (size_t)n);
}

GPURAR_EXPORT int GPURAR_API(cancelar)(int32_t ativo) {
    g_cancelar.store(ativo ? 1 : 0, std::memory_order_relaxed);
    return 0;
}

// ---------------------------------------------------------------------------
// API C dos formatos/contêineres standalone (Onda 4) - gpurar_container_api.h
// ---------------------------------------------------------------------------
GPURAR_EXPORT int GPURAR_API(container_total)() { return (int)kContainersTotal; }

GPURAR_EXPORT const char* GPURAR_API(container_nome)(int id) {
    const GpurarContainerDef* d = container_por_id(id);
    return d ? d->nome : nullptr;
}

GPURAR_EXPORT int GPURAR_API(container_id_por_nome)(const char* nome) {
    const GpurarContainerDef* d = container_por_nome(nome);
    return d ? d->id : -1;
}

GPURAR_EXPORT int GPURAR_API(container_detectar)(const uint8_t* in, uint64_t n) {
    if (n > 0 && !in) return -1;
    return container_detectar_impl(in, (size_t)n);
}

GPURAR_EXPORT int GPURAR_API(container_comprimir)(
    int id, const uint8_t* in, uint64_t n, int32_t nivel, gpurar_cb_progresso cb,
    void* user, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = container_compress_interno(id, in, (size_t)n, (int)nivel);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(container_descomprimir)(
    int id, const uint8_t* in, uint64_t n, uint64_t max_out, gpurar_cb_progresso cb,
    void* user, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
        if (cb && n > 0) cb(0, n, user);
        std::vector<uint8_t> res = container_decompress_interno(
            id, in, (size_t)n, max_out, cb, user);
        if (!copiar_saida(res, out, out_len)) throw std::runtime_error("falha de memoria");
        if (cb) cb(n, n, user);
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

// --- 7z (LZMA SDK, fase 1) -----------------------------------------------
#include "third_party/lzma/7z.h"
#include "third_party/lzma/7zAlloc.h"
#include "third_party/lzma/7zFile.h"
#ifdef _WIN32
#include <direct.h>
#endif

static void *SzAlloc_Impl7z(ISzAllocPtr, size_t size) { return malloc(size); }
static void SzFree_Impl7z(ISzAllocPtr, void *address) { free(address); }
static const ISzAlloc g_Alloc7z = { SzAlloc_Impl7z, SzFree_Impl7z };

static bool _7z_is_sep(char c) { return c == '/' || c == '\\'; }
static bool _7z_unsafe(const char *p) {
    if (!p || !p[0]) return true;
    if (_7z_is_sep(p[0])) return true;
    if (p[0] && p[1] == ':') return true;
    for (size_t i = 0; p[i]; i++) { unsigned char c = (unsigned char)p[i]; if (c < 0x20 || c == ':') return true; }
    const char *s = p;
    while (*s) {
        const char *e = s; while (*e && !_7z_is_sep(*e)) e++;
        size_t n = (size_t)(e - s);
        if (n == 0) return true;
        if (n == 1 && s[0] == '.') return true;
        if (n == 2 && s[0] == '.' && s[1] == '.') return true;
        if (s[n-1] == ' ' || s[n-1] == '.') return true;
        if (!*e) break; s = e + 1; if (!*s) return true;
    }
    return false;
}
static void _7z_mkparents(const std::string &path) {
    for (size_t i = 0; i < path.size(); i++) {
        if (path[i] == '/') {
            std::string dir = path.substr(0, i);
            if (!dir.empty()) {
#ifdef _WIN32
                _mkdir(dir.c_str());
#else
                mkdir(dir.c_str(), 0755);
#endif
            }
        }
    }
}
static std::string _7z_name_utf8(const CSzArEx *db, UInt32 i) {
    size_t len = SzArEx_GetFileNameUtf16(db, i, NULL);
    if (len == 0) return std::string();
    std::vector<UInt16> tmp(len);
    SzArEx_GetFileNameUtf16(db, i, tmp.data());
    std::string out;
    for (size_t j = 0; j + 1 < len; j++) {
        unsigned int c = tmp[j];
        if (c >= 0xD800 && c <= 0xDBFF && j + 1 < len - 1) {
            unsigned int c2 = tmp[j + 1];
            if (c2 >= 0xDC00 && c2 <= 0xDFFF) { c = 0x10000 + (((c - 0xD800) << 10) | (c2 - 0xDC00)); j++; }
        }
        if (c < 0x80) out.push_back((char)c);
        else if (c < 0x800) { out.push_back((char)(0xC0 | (c >> 6))); out.push_back((char)(0x80 | (c & 0x3F))); }
        else if (c < 0x10000) { out.push_back((char)(0xE0 | (c >> 12))); out.push_back((char)(0x80 | ((c >> 6) & 0x3F))); out.push_back((char)(0x80 | (c & 0x3F))); }
        else { out.push_back((char)(0xF0 | (c >> 18))); out.push_back((char)(0x80 | ((c >> 12) & 0x3F))); out.push_back((char)(0x80 | ((c >> 6) & 0x3F))); out.push_back((char)(0x80 | (c & 0x3F))); }
    }
    return out;
}

extern "C" void SzSetPassword(const unsigned char *pass, size_t size);
static void _7z_set_password_utf8(const char* senha) {
    if (!senha || !*senha) { SzSetPassword(NULL, 0); return; }
    /* UTF-8 -> UTF-16LE */
    std::vector<Byte> out;
    const unsigned char* p = (const unsigned char*)senha;
    while (*p) {
        unsigned int cp = 0;
        if (*p < 0x80) { cp = *p++; }
        else if ((*p & 0xE0) == 0xC0) { cp = (*p & 0x1F) << 6; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else if ((*p & 0xF0) == 0xE0) { cp = (*p & 0x0F) << 12; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 6; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else if ((*p & 0xF8) == 0xF0) { cp = (*p & 0x07) << 18; p++; if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 12; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F) << 6; p++; } if ((*p & 0xC0) == 0x80) { cp |= (*p & 0x3F); p++; } }
        else { cp = 0xFFFD; p++; }
        if (cp <= 0xFFFF) { out.push_back((Byte)(cp & 0xFF)); out.push_back((Byte)((cp >> 8) & 0xFF)); }
        else { unsigned int v = cp - 0x10000; unsigned int hi = 0xD800 + ((v >> 10) & 0x3FF); unsigned int lo = 0xDC00 + (v & 0x3FF);
            out.push_back((Byte)(hi & 0xFF)); out.push_back((Byte)((hi >> 8) & 0xFF));
            out.push_back((Byte)(lo & 0xFF)); out.push_back((Byte)((lo >> 8) & 0xFF)); }
    }
    SzSetPassword(out.empty() ? NULL : &out[0], out.size());
}

GPURAR_EXPORT int GPURAR_API(7z_definir_senha)(const char* senha_utf8) {
    try { _7z_set_password_utf8(senha_utf8); return 0; }
    catch (const std::exception& e) { g_erro = e.what(); return 1; }
    catch (...) { g_erro = "erro desconhecido"; return 1; }
}

GPURAR_EXPORT int GPURAR_API(7z_extrair)(const char* arquivo, const char* saida_dir, uint64_t limite_mib) {
    try {
        if (!arquivo || !*arquivo) throw std::runtime_error("arquivo vazio");
        std::string outdir = (saida_dir && *saida_dir) ? saida_dir : ".";
        while (!outdir.empty() && (outdir.back() == '/' || outdir.back() == '\\')) outdir.pop_back();
        CFileInStream archiveStream;
        CLookToRead2 lookStream;
        CSzArEx db;
        ISzAllocPtr alloc = &g_Alloc7z;
        if (InFile_Open(&archiveStream.file, arquivo)) throw std::runtime_error("nao abriu arquivo 7z");
        FileInStream_CreateVTable(&archiveStream);
        LookToRead2_CreateVTable(&lookStream, False);
        lookStream.buf = (Byte *)ISzAlloc_Alloc(alloc, (1 << 18));
        if (!lookStream.buf) { File_Close(&archiveStream.file); throw std::runtime_error("OOM"); }
        lookStream.bufSize = (1 << 18);
        lookStream.realStream = &archiveStream.vt;
        LookToRead2_INIT(&lookStream);
        CrcGenerateTable();
        SzArEx_Init(&db);
        SRes res = SzArEx_Open(&db, &lookStream.vt, alloc, alloc);
        if (res != SZ_OK) {
            SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file);
            throw std::runtime_error("nao abriu 7z (invalido/criptografado/nao suportado)");
        }
        UInt32 blockIndex = 0xFFFFFFFF;
        Byte *outBuffer = NULL; size_t outBufferSize = 0; size_t offset = 0; size_t outSizeProcessed = 0;
        uint64_t total = 0; uint64_t limite = limite_mib * 1024ULL * 1024ULL;
        for (UInt32 i = 0; i < db.NumFiles; i++) {
            std::string name = _7z_name_utf8(&db, i);
            bool isDir = SzArEx_IsDir(&db, i) != 0;
            UInt64 fsize = SzArEx_GetFileSize(&db, i);
            if (name.empty()) { ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error("nome invalido no 7z"); }
            for (auto &c : name) if (c == '\\') c = '/';
            if (_7z_unsafe(name.c_str())) { ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error(std::string("caminho inseguro no 7z: ") + name); }
            if (limite > 0 && (total + fsize) > limite) { ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error("limite de extracao excedido"); }
            std::string full = outdir + "/" + name;
            if (isDir) { _7z_mkparents(full + "/");
#ifdef _WIN32
                _mkdir(full.c_str());
#else
                mkdir(full.c_str(), 0755);
#endif
                continue;
            }
            _7z_mkparents(full);
            res = SzArEx_Extract(&db, &lookStream.vt, i, &blockIndex, &outBuffer, &outBufferSize, &offset, &outSizeProcessed, alloc, alloc);
            if (res != SZ_OK) { ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error("falha ao extrair entrada do 7z (codec nao suportado/cripto?)"); }
            FILE *f = fopen(full.c_str(), "wb");
            if (!f) { ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error("nao criou arquivo de saida"); }
            if (outSizeProcessed > 0 && fwrite(outBuffer + offset, 1, outSizeProcessed, f) != outSizeProcessed) { fclose(f); ISzAlloc_Free(alloc, outBuffer); SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file); throw std::runtime_error("falha ao escrever arquivo"); }
            fclose(f);
            total += (uint64_t)outSizeProcessed;
        }
        ISzAlloc_Free(alloc, outBuffer);
        SzArEx_Free(&db, alloc);
        ISzAlloc_Free(alloc, lookStream.buf);
        File_Close(&archiveStream.file);
        SzSetPassword(NULL,0);
        return 0;
    } catch (const std::exception& e) {
        SzSetPassword(NULL,0);
        g_erro = e.what();
        return 1;
    } catch (...) {
        SzSetPassword(NULL,0);
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int GPURAR_API(7z_listar)(const char* arquivo, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (!arquivo || !*arquivo) throw std::runtime_error("arquivo vazio");
        CFileInStream archiveStream;
        CLookToRead2 lookStream;
        CSzArEx db;
        ISzAllocPtr alloc = &g_Alloc7z;
        if (InFile_Open(&archiveStream.file, arquivo)) throw std::runtime_error("nao abriu arquivo 7z");
        FileInStream_CreateVTable(&archiveStream);
        LookToRead2_CreateVTable(&lookStream, False);
        lookStream.buf = (Byte *)ISzAlloc_Alloc(alloc, (1 << 18));
        if (!lookStream.buf) { File_Close(&archiveStream.file); throw std::runtime_error("OOM"); }
        lookStream.bufSize = (1 << 18);
        lookStream.realStream = &archiveStream.vt;
        LookToRead2_INIT(&lookStream);
        CrcGenerateTable();
        SzArEx_Init(&db);
        SRes res = SzArEx_Open(&db, &lookStream.vt, alloc, alloc);
        if (res != SZ_OK) {
            SzArEx_Free(&db, alloc); ISzAlloc_Free(alloc, lookStream.buf); File_Close(&archiveStream.file);
            throw std::runtime_error("nao abriu 7z (invalido/criptografado/nao suportado)");
        }
        std::string txt;
        for (UInt32 i = 0; i < db.NumFiles; i++) {
            std::string name = _7z_name_utf8(&db, i);
            bool isDir = SzArEx_IsDir(&db, i) != 0;
            UInt64 fsize = SzArEx_GetFileSize(&db, i);
            txt += (isDir ? "D\t" : "F\t");
            txt += std::to_string((unsigned long long)fsize);
            txt += "\t";
            txt += name;
            txt += "\n";
        }
        SzArEx_Free(&db, alloc);
        ISzAlloc_Free(alloc, lookStream.buf);
        File_Close(&archiveStream.file);
        std::vector<uint8_t> buf(txt.begin(), txt.end());
        if (!copiar_saida(buf, out, out_len)) throw std::runtime_error("falha de memoria");
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT void GPURAR_API(free)(void* p) { std::free(p); }
GPURAR_EXPORT const char* GPURAR_API(ultimo_erro)() { return g_erro.c_str(); }
GPURAR_EXPORT const char* GPURAR_API(versao)() { return "0.2.0"; }

}  // extern "C"
