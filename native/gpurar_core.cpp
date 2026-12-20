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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

namespace {

// ---------------------------------------------------------------------------
// Erros (thread_local) + utilidades de buffer
// ---------------------------------------------------------------------------
thread_local std::string g_erro;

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
    std::vector<int64_t> syms((size_t)n_syms);
    std::vector<uint8_t> slens((size_t)n_syms);
    for (uint64_t i = 0; i < n_syms; ++i) syms[(size_t)i] = r.i64();
    for (uint64_t i = 0; i < n_syms; ++i) slens[(size_t)i] = r.u8();
    std::vector<uint32_t> words((size_t)n_words);
    for (uint64_t i = 0; i < n_words; ++i) words[(size_t)i] = r.u32();
    for (uint64_t i = 0; i < n_words; ++i) (void)r.u8();  // gap (nao usado aqui)
    if (n_bits == 0) return {};
    if (n_syms == 0) throw std::runtime_error("stream Huffman vazio");
    int maxs = 0;
    for (int64_t s : syms) {
        if (s < 0 || s > (1 << 24)) throw std::runtime_error("simbolo Huffman invalido");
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
        if (out.size() > (1ull << 32)) throw std::runtime_error("saida Huffman grande demais");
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
        if (v < 0 || v > (1 << 20)) throw std::runtime_error("simbolo BWT invalido");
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

std::vector<uint8_t> encode_payload(const uint8_t* ch, size_t n, int alg) {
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

std::vector<uint8_t> decode_payload(const uint8_t* p, size_t len, int alg) {
    Reader r{p, len, 0};
    uint64_t primary = r.u64();
    int64_t offset = r.i64();
    std::vector<int64_t> vals = decode_huff(r);
    std::vector<int64_t> inv = decode_huff(r);
    uint64_t k = r.u64();
    if (k > (1ull << 30)) throw std::runtime_error("tabela de comprimentos grande demais");
    std::vector<int64_t> uniq((size_t)k);
    for (uint64_t i = 0; i < k; ++i) uniq[(size_t)i] = r.i64();
    if (r.off != r.len) throw std::runtime_error("payload inconsistente");
    if (vals.size() != inv.size()) throw std::runtime_error("chunk corrompido (streams inconsistentes)");
    std::vector<int64_t> lens(vals.size());
    for (size_t i = 0; i < inv.size(); ++i) {
        int64_t idx = inv[i];
        if (idx < 0 || (uint64_t)idx >= k) throw std::runtime_error("indice de comprimento invalido");
        lens[i] = uniq[(size_t)idx];
    }
    std::vector<int64_t> bwt;
    rle_decode_cpp(vals, lens, bwt);
    std::vector<int64_t> seq;
    if (alg == 2) mtf_decode_cpp(bwt, MTF_BLOCK, seq);
    else seq.swap(bwt);
    std::vector<uint8_t> out;
    bwt_decode_cpp(seq, primary, offset, out);
    return out;
}

std::vector<uint8_t> gpurar_compress_cpp(const uint8_t* in, size_t n, size_t chunk_size, int alg) {
    if (alg != 1 && alg != 2) throw std::runtime_error("algoritmo invalido (use 1 ou 2)");
    if (chunk_size == 0) chunk_size = 1 << 20;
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
        std::vector<uint8_t> payload = encode_payload(in + off, clen, alg);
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
    }
    return out.b;
}

std::vector<uint8_t> gpurar_decompress_cpp(const uint8_t* in, size_t n) {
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
    for (uint64_t ci = 0; ci < nchunks; ++ci) {
        uint64_t clen = r.u64();
        uint32_t crc = r.u32();
        uint64_t comp = r.u64();
        uint8_t alg_chunk = alg_hdr;
        if (versao == 2) alg_chunk = r.u8();
        if (clen > (1ull << 31) || comp > (1ull << 31)) throw std::runtime_error("tamanho de chunk invalido");
        const uint8_t* payload = r.bytes((size_t)comp);
        std::vector<uint8_t> dec;
        if (alg_chunk == 0) {
            dec.assign(payload, payload + (size_t)comp);
        } else if (alg_chunk == 1 || alg_chunk == 2) {
            dec = decode_payload(payload, (size_t)comp, (int)alg_chunk);
        } else {
            throw std::runtime_error("algoritmo de chunk nao suportado");
        }
        if (dec.size() != (size_t)clen) throw std::runtime_error("chunk corrompido (tamanho)");
        if (crc32_buf(dec.data(), dec.size()) != crc) throw std::runtime_error("chunk corrompido (CRC32 nao confere)");
        out.b.insert(out.b.end(), dec.begin(), dec.end());
    }
    return out.b;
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

}  // namespace

extern "C" {

GPURAR_EXPORT int gpurar_core_gpurar_compress(const uint8_t* in, uint64_t n,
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

GPURAR_EXPORT int gpurar_core_gpurar_decompress(const uint8_t* in, uint64_t n,
                                                uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        std::vector<uint8_t> res = gpurar_decompress_cpp(in, (size_t)n);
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

GPURAR_EXPORT void gpurar_core_free(void* p) { std::free(p); }
GPURAR_EXPORT const char* gpurar_core_ultimo_erro() { return g_erro.c_str(); }
GPURAR_EXPORT const char* gpurar_core_versao() { return "0.2.0"; }

}  // extern "C"
