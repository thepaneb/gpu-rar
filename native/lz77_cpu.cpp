// LZ77 guloso e parsing otimo (DP) em CPU (C++).
//
// Guloso: mesmo algoritmo do kernel CUDA nativo (tabela hash aberta + cadeia
// prev[] + elegibilidade lazy/max_lazy + selecao gulosa linear).
//
// Otimo: matching gera por posicao a fronteira de Pareto (distancia crescente,
// comprimento estritamente crescente) em pares empacotados uint32
// (dist<<16 | len); em seguida um DP para frente com custos de bits de Huffman
// (literais e simbolos de comprimento/distancia + bits extras) escolhe o parse
// de menor custo; as arvores sao reconstruidas a partir do parse e o DP repete
// por `iteracoes` passes (estilo Zopfli). O matching pode vir da CPU
// (gpurar_lz77_opt_cpu) ou de arrays prontos, ex. do kernel CUDA
// (gpurar_dp_pareto_cpu).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

namespace {

inline uint32_t misturar(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct Buffers {
    std::vector<int32_t> tab_val;
    std::vector<uint32_t> tab_key;
    std::vector<int32_t> prev;
    std::vector<int32_t> blen;
    std::vector<int32_t> bcand;
    std::vector<uint8_t> ok;
};

thread_local Buffers g;

// Tabelas RFC 1951 de comprimento/distancia.
const int LEN_BASE[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                          35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const int LEN_EXTRA[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                           3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const int DIST_BASE[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                           257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                           8193, 12289, 16385, 24577};
const int DIST_EXTRA[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                            7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

struct Tabs {
    uint16_t len_sym[259];
    uint8_t len_ex[259];
    uint16_t len_bend[259];
    uint8_t dist_sym[32769];
    uint8_t dist_ex[32769];
    Tabs() {
        std::memset(len_sym, 0, sizeof(len_sym));
        std::memset(len_ex, 0, sizeof(len_ex));
        std::memset(len_bend, 0, sizeof(len_bend));
        std::memset(dist_sym, 0, sizeof(dist_sym));
        std::memset(dist_ex, 0, sizeof(dist_ex));
        for (int i = 0; i < 29; ++i) {
            int hi = (i == 28) ? 258 : LEN_BASE[i + 1] - 1;
            for (int L = LEN_BASE[i]; L <= hi; ++L) {
                len_sym[L] = (uint16_t)(257 + i);
                len_ex[L] = (uint8_t)LEN_EXTRA[i];
                len_bend[L] = (uint16_t)hi;
            }
        }
        for (int i = 0; i < 30; ++i) {
            int hi = (i == 29) ? 32768 : DIST_BASE[i + 1] - 1;
            for (int d = DIST_BASE[i]; d <= hi; ++d) {
                dist_sym[d] = (uint8_t)i;
                dist_ex[d] = (uint8_t)DIST_EXTRA[i];
            }
        }
    }
};
const Tabs TABS;

// Huffman com limite de comprimento (mesma politica do kernels._huffman_lengths).
void huffman_cpp(const int64_t* counts, int A, int l_max, int* lens) {
    std::vector<int64_t> freqs(counts, counts + A);
    std::vector<int> parents(2 * A + 2);
    std::vector<int> out((size_t)A);
    for (;;) {
        std::priority_queue<std::pair<int64_t, int>,
                            std::vector<std::pair<int64_t, int>>,
                            std::greater<std::pair<int64_t, int>>> pq;
        int nonz = 0, last = -1;
        for (int s = 0; s < A; ++s) {
            if (freqs[s] > 0) { ++nonz; last = s; }
        }
        if (nonz == 0) { std::fill(out.begin(), out.end(), 0); break; }
        if (nonz == 1) { std::fill(out.begin(), out.end(), 0); out[last] = 1; break; }
        std::fill(parents.begin(), parents.end(), -1);
        for (int s = 0; s < A; ++s) {
            if (freqs[s] > 0) pq.push({freqs[s], s});
        }
        int node = A;
        while (pq.size() > 1) {
            auto a = pq.top(); pq.pop();
            auto b = pq.top(); pq.pop();
            parents[a.second] = node;
            parents[b.second] = node;
            pq.push({a.first + b.first, node});
            ++node;
        }
        int maxl = 0;
        for (int s = 0; s < A; ++s) {
            if (freqs[s] == 0) { out[s] = 0; continue; }
            int d = 0, cur = s;
            while (parents[cur] != -1) { cur = parents[cur]; ++d; }
            out[s] = d;
            if (d > maxl) maxl = d;
        }
        if (maxl <= l_max) break;
        int64_t maxf = 0;
        for (int s = 0; s < A; ++s) if (freqs[s] > maxf) maxf = freqs[s];
        if (maxf <= 1) {
            int k = 0, v = A - 1;
            while (v > 0) { ++k; v >>= 1; }
            for (int s = 0; s < A; ++s) out[s] = freqs[s] > 0 ? k : 0;
            break;
        }
        for (int s = 0; s < A; ++s) {
            if (freqs[s] > 0) freqs[s] = std::max<int64_t>(1, freqs[s] >> 1);
        }
    }
    for (int s = 0; s < A; ++s) lens[s] = out[s];
}

int64_t bits_dos_tokens_cpp(const int64_t* cll, const int64_t* cd,
                            const int* ll, const int* dl) {
    int64_t bits = 0;
    for (int s = 0; s < 286; ++s) {
        if (!cll[s]) continue;
        int extra = (s >= 257 && s <= 285) ? LEN_EXTRA[s - 257] : 0;
        bits += cll[s] * (ll[s] + extra);
    }
    for (int s = 0; s < 30; ++s) {
        if (cd[s]) bits += cd[s] * (dl[s] + DIST_EXTRA[s]);
    }
    return bits;
}

// Matching na CPU: fronteira de Pareto por posicao (pares dist<<16 | len).
// Preenche off[0..n] (n+1 posicoes; vazio para posicoes >= m) e pares.
int build_pareto_cpu(const uint8_t* in, int n, int min_len, int maxl,
                     int jan, int C, int too_far,
                     std::vector<int32_t>& off, std::vector<uint32_t>& pares) {
    const int m = n - min_len + 1;
    off.resize((size_t)n + 1);
    pares.clear();
    if (m < 2) {
        std::fill(off.begin(), off.end(), 0);
        return std::max(0, m);
    }
    const int start = (min_len <= 3) ? min_len : 0;
    g.prev.resize((size_t)m);
    size_t tsize = 16;
    while (tsize < (size_t)m * 2) tsize <<= 1;
    if (g.tab_val.size() < tsize) {
        g.tab_val.resize(tsize);
        g.tab_key.resize(tsize);
    }
    const uint32_t mask = (uint32_t)(tsize - 1);
    std::fill(g.tab_val.begin(), g.tab_val.begin() + tsize, -1);
    int32_t* prev = g.prev.data();
    int32_t* tab_val = g.tab_val.data();
    uint32_t* tab_key = g.tab_key.data();
    pares.reserve((size_t)m * 2);

    for (int i = 0; i < m; ++i) {
        off[i] = (int32_t)pares.size();
        uint32_t h = 0;
        for (int j = 0; j < min_len; ++j) h = h * 257u + (uint32_t)in[i + j];
        uint32_t idx = misturar(h) & mask;
        int32_t p = -1;
        while (true) {
            int32_t v = tab_val[idx];
            if (v == -1) { tab_val[idx] = i; tab_key[idx] = h; break; }
            if (tab_key[idx] == h) { p = v; tab_val[idx] = i; break; }
            idx = (idx + 1) & mask;
        }
        prev[i] = p;
        int lim = maxl;
        if (i + lim > n) lim = n - i;
        int best_len = 0;
        int cand = p;
        for (int c = 1; c <= C && cand >= 0; ++c) {
            int dist = i - cand;
            if (dist > jan) break;
            if (best_len >= lim) break;
            if (best_len > 0 && in[cand + best_len] != in[i + best_len]) {
                cand = prev[cand];
                continue;
            }
            int l = start;
            while (l < lim && in[cand + l] == in[i + l]) ++l;
            if (l >= min_len && l > best_len) {
                if (!(too_far > 0 && l == min_len && dist > too_far)) {
                    best_len = l;
                    pares.push_back(((uint32_t)dist << 16) | (uint32_t)l);
                }
            }
            cand = prev[cand];
        }
    }
    for (int i = m; i < n; ++i) off[i] = (int32_t)pares.size();
    off[n] = (int32_t)pares.size();
    return m;
}

// DP de parsing otimo sobre uma fronteira de Pareto ja pronta.
int dp_otimo_core(const uint8_t* in, int n, int m, int min_len, int maxl,
                  const int32_t* off, const uint32_t* pares, int iteracoes,
                  int podar,
                  int32_t* out_starts, int32_t* out_lens, int32_t* out_dists,
                  int64_t* out_count, int64_t* out_bits) {
    static thread_local std::vector<int32_t> gs, gl, gd, best_s, best_l, best_d;
    static thread_local std::vector<int32_t> dp, ms, ml, md;
    static thread_local std::vector<uint32_t> act;
    gs.clear(); gl.clear(); gd.clear();
    int64_t cll[286] = {0}, cd[30] = {0};
    {
        int pos = 0;
        while (pos < n) {
            if (pos < m) {
                int a = off[pos], b = off[pos + 1];
                if (b > a) {
                    uint32_t pr = pares[b - 1];
                    int L = (int)(pr & 0xFFFFu);
                    int d = (int)(pr >> 16);
                    if (L > n - pos) L = n - pos;
                    gs.push_back(pos);
                    gl.push_back(L);
                    gd.push_back(d);
                    cll[TABS.len_sym[L]]++;
                    cd[TABS.dist_sym[d]]++;
                    pos += L;
                    continue;
                }
            }
            cll[in[pos]]++;
            ++pos;
        }
        cll[256]++;
    }
    int LL[286], DL[30];
    huffman_cpp(cll, 286, 15, LL);
    huffman_cpp(cd, 30, 15, DL);
    int64_t best_bits = bits_dos_tokens_cpp(cll, cd, LL, DL);
    best_s = gs;
    best_l = gl;
    best_d = gd;

    dp.resize((size_t)n + 1);
    act.resize((size_t)n + 1);
    const int INF = 0x3f3f3f3f;
    int maxd = 1;
    {
        // maior distancia presente na fronteira (limita dist_cost)
        for (int i = 0; i < m; ++i) {
            int a = off[i], b = off[i + 1];
            if (a < b) {
                int d = (int)(pares[b - 1] >> 16);
                if (d > maxd) maxd = d;
            }
        }
        if (maxd > 32768) maxd = 32768;
    }
    static thread_local std::vector<int32_t> dist_cost;
    dist_cost.assign((size_t)maxd + 1, 0);
    for (int it = 0; it < iteracoes; ++it) {
        int lit_cost[256];
        for (int b = 0; b < 256; ++b) lit_cost[b] = LL[b] > 0 ? LL[b] : 15;
        int len_cost[259];
        for (int l = min_len; l <= maxl; ++l) {
            int cl = LL[TABS.len_sym[l]];
            len_cost[l] = (cl > 0 ? cl : 15) + TABS.len_ex[l];
        }
        for (int d = 1; d <= maxd; ++d) {
            int dl = DL[TABS.dist_sym[d]];
            dist_cost[d] = (dl > 0 ? dl : 15) + TABS.dist_ex[d];
        }
        const int* offp = off;
        const uint32_t* pp = pares;
        const uint8_t* inp = in;
        int* dpp = dp.data();
        uint32_t* actp = act.data();
        const int* dcost = dist_cost.data();
        const int extra_poda = (podar > 0) ? (podar - 1) : 0x3fffffff;
        // `podar` = k > 0: em cada segmento [prev_len+1, L] da fronteira,
        // relaxa so os k maiores comprimentos (L-k+1..L); 0 = todos (exato).
        for (int j = 0; j <= n; ++j) dpp[j] = INF;
        dpp[0] = 0;
        for (int i = 0; i < n; ++i) {
            int cur = dpp[i];
            int lc = cur + lit_cost[inp[i]];
            if (lc < dpp[i + 1]) { dpp[i + 1] = lc; actp[i + 1] = 0; }
            if (i < m) {
                int a = offp[i], b = offp[i + 1];
                if (a < b) {
                    int prev_len = min_len - 1;
                    for (int k = a; k < b; ++k) {
                        uint32_t pr = pp[k];
                        int L = (int)(pr & 0xFFFFu);
                        int d = (int)(pr >> 16);
                        int base = cur + dcost[d];
                        uint32_t code_base = (uint32_t)d << 9;
                        int lo = prev_len + 1;
                        int l0 = L - extra_poda;
                        if (l0 < lo) l0 = lo;
                        if (l0 == L) {
                            int v = base + len_cost[L];
                            int j = i + L;
                            if (v < dpp[j]) { dpp[j] = v; actp[j] = code_base | (uint32_t)L; }
                        } else {
                            int* dpj = dpp + i + l0;
                            uint32_t* actj = actp + i + l0;
                            const int* lcst = len_cost + l0;
                            for (int l = l0; l <= L; ++l, ++dpj, ++actj, ++lcst) {
                                int v = base + *lcst;
                                if (v < *dpj) { *dpj = v; *actj = code_base | (uint32_t)l; }
                            }
                        }
                        prev_len = L;
                    }
                }
            }
        }
        ms.clear(); ml.clear(); md.clear();
        int64_t cll2[286] = {0}, cd2[30] = {0};
        int j = n;
        while (j > 0) {
            uint32_t code = actp[j];
            if (code == 0) {
                --j;
                cll2[inp[j]]++;
            } else {
                int l = (int)(code & 511u);
                int d = (int)(code >> 9);
                int s = j - l;
                ms.push_back(s);
                ml.push_back(l);
                md.push_back(d);
                cll2[TABS.len_sym[l]]++;
                cd2[TABS.dist_sym[d]]++;
                j = s;
            }
        }
        std::reverse(ms.begin(), ms.end());
        std::reverse(ml.begin(), ml.end());
        std::reverse(md.begin(), md.end());
        cll2[256]++;
        huffman_cpp(cll2, 286, 15, LL);
        huffman_cpp(cd2, 30, 15, DL);
        int64_t bits = bits_dos_tokens_cpp(cll2, cd2, LL, DL);
        if (bits < best_bits) {
            best_bits = bits;
            best_s = ms;
            best_l = ml;
            best_d = md;
        }
    }

    int64_t k = (int64_t)best_s.size();
    for (int64_t i = 0; i < k; ++i) {
        out_starts[i] = best_s[(size_t)i];
        out_lens[i] = best_l[(size_t)i];
        out_dists[i] = best_d[(size_t)i];
    }
    *out_count = k;
    if (out_bits) *out_bits = best_bits;
    return 0;
}

}  // namespace

extern "C" {

GPURAR_EXPORT int gpurar_lz77_greedy_cpu(const uint8_t* in, uint32_t n,
                                         int32_t min_len, int32_t max_len,
                                         int32_t janela, int32_t cadeia,
                                         int32_t lazy, int32_t max_lazy,
                                         int32_t too_far, int32_t* out_starts,
                                         int32_t* out_lens, int32_t* out_dists,
                                         int64_t* out_count) {
    if (!out_count) return 1;
    *out_count = 0;
    if (!in || n == 0 || min_len < 1 || max_len < min_len || janela < 1) return 0;
    const int m = (int)n - (int)min_len + 1;
    if (m < 2) return 0;
    const int C = cadeia < 1 ? 1 : (int)cadeia;
    const int start = (min_len <= 3) ? (int)min_len : 0;

    g.prev.resize((size_t)m);
    g.blen.resize((size_t)m);
    g.bcand.resize((size_t)m);
    g.ok.resize((size_t)m);
    size_t tsize = 16;
    while (tsize < (size_t)m * 2) tsize <<= 1;
    if (g.tab_val.size() < tsize) {
        g.tab_val.resize(tsize);
        g.tab_key.resize(tsize);
    }
    const uint32_t mask = (uint32_t)(tsize - 1);
    std::fill(g.tab_val.begin(), g.tab_val.begin() + tsize, -1);

    int32_t* prev = g.prev.data();
    int32_t* blen = g.blen.data();
    int32_t* bcand = g.bcand.data();
    uint8_t* okv = g.ok.data();
    int32_t* tab_val = g.tab_val.data();
    uint32_t* tab_key = g.tab_key.data();

    // 1) hashes + cadeia prev + melhor match por posicao
    for (int i = 0; i < m; ++i) {
        uint32_t h = 0;
        for (int j = 0; j < min_len; ++j) h = h * 257u + (uint32_t)in[i + j];
        uint32_t idx = misturar(h) & mask;
        int32_t p = -1;
        while (true) {
            int32_t v = tab_val[idx];
            if (v == -1) {
                tab_val[idx] = i;
                tab_key[idx] = h;
                break;
            }
            if (tab_key[idx] == h) {
                p = v;
                tab_val[idx] = i;
                break;
            }
            idx = (idx + 1) & mask;
        }
        prev[i] = p;

        int lim = max_len;
        if (i + lim > (int)n) lim = (int)n - i;
        int best_len = 0;
        int best_cand = -1;
        int cand = p;
        for (int c = 1; c <= C && cand >= 0; ++c) {
            if (i - cand > janela) break;
            if (best_len >= lim) break;
            if (best_len > 0 && in[cand + best_len] != in[i + best_len]) {
                cand = prev[cand];
                continue;
            }
            int l = start;
            while (l < lim && in[cand + l] == in[i + l]) ++l;
            if (l > best_len) {
                best_len = l;
                best_cand = cand;
            }
            cand = prev[cand];
        }
        if (too_far > 0 && best_cand >= 0 && best_len == min_len &&
            i - best_cand > too_far) {
            best_cand = -1;
            best_len = 0;
        }
        bcand[i] = best_cand;
        blen[i] = best_len;
    }

    // 2) elegibilidade (lazy / max_lazy)
    for (int i = 0; i < m; ++i) {
        int L = blen[i];
        bool ok = (L >= min_len) &&
                  (lazy == 0 || (max_lazy > 0 && L >= max_lazy) || i == m - 1 ||
                   L >= blen[i + 1]);
        okv[i] = ok ? 1 : 0;
    }

    // 3) selecao gulosa disjunta (primeiro elegivel >= posicao atual)
    int64_t count = 0;
    int pos = 0;
    while (pos < m) {
        while (pos < m && !okv[pos]) ++pos;
        if (pos >= m) break;
        int L = blen[pos];
        out_starts[count] = pos;
        out_lens[count] = L;
        out_dists[count] = pos - bcand[pos];
        ++count;
        pos += L;
    }
    *out_count = count;
    return 0;
}

GPURAR_EXPORT int gpurar_lz77_opt_cpu(const uint8_t* in, uint32_t n,
                                      int32_t min_len, int32_t max_len,
                                      int32_t janela, int32_t cadeia,
                                      int32_t too_far, int32_t iteracoes,
                                      int32_t podar, int32_t* out_starts,
                                      int32_t* out_lens, int32_t* out_dists,
                                      int64_t* out_count, int64_t* out_bits) {
    if (!out_count) return 1;
    *out_count = 0;
    if (out_bits) *out_bits = 0;
    if (!in || n == 0 || min_len < 1 || max_len < min_len || janela < 1) return 0;
    const int m = (int)n - (int)min_len + 1;
    if (m < 2) return 0;
    const int C = cadeia < 1 ? 1 : (int)cadeia;
    const int jan = janela > 32768 ? 32768 : (int)janela;
    const int maxl = max_len > 258 ? 258 : (int)max_len;
    static thread_local std::vector<int32_t> off;
    static thread_local std::vector<uint32_t> pares;
    build_pareto_cpu(in, (int)n, min_len, maxl, jan, C, too_far, off, pares);
    return dp_otimo_core(in, (int)n, m, min_len, maxl, off.data(), pares.data(),
                         iteracoes, podar, out_starts, out_lens, out_dists,
                         out_count, out_bits);
}

GPURAR_EXPORT int gpurar_dp_pareto_cpu(const uint8_t* in, uint32_t n,
                                       const int32_t* off, int32_t m,
                                       const uint32_t* pares, int32_t min_len,
                                       int32_t max_len, int32_t iteracoes,
                                       int32_t podar, int32_t* out_starts,
                                       int32_t* out_lens, int32_t* out_dists,
                                       int64_t* out_count, int64_t* out_bits) {
    if (!out_count) return 1;
    *out_count = 0;
    if (out_bits) *out_bits = 0;
    if (!in || n == 0 || min_len < 1 || max_len < min_len) return 0;
    const int m_esp = (int)n - (int)min_len + 1;
    if (m < 2 || m != m_esp || !off || !pares) return 0;
    const int maxl = max_len > 258 ? 258 : (int)max_len;
    return dp_otimo_core(in, (int)n, (int)m, min_len, maxl, off, pares,
                         iteracoes, podar, out_starts, out_lens, out_dists,
                         out_count, out_bits);
}

}  // extern "C"
