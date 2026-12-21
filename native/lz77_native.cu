// LZ77 guloso nativo em CUDA (matching + selecao), com CUB (radix sort/scan).
//
// Pipeline (tudo em kernels, sem laco Python):
//   1. hash de k-gramas -> chave u64 = (hash << 32) | pos (ordena por hash e,
//      dentro dele, por posicao crescente) -> cub::DeviceRadixSort::SortKeys
//   2. rank[pos] = indice na ordem ordenada
//   3. por posicao i (1 thread), ate C ocorrencias anteriores do mesmo hash:
//      comprimento do match por comparacao byte a byte; escolhe o mais longo
//      (empate -> o mais proximo); respeita janela e max_len
//   4. lazy matching (opcional): candidato em i e descartado se o match em i+1
//      for mais longo
//   5. selecao gulosa disjunta: nxt[i] = primeiro candidato elegivel >= fim do
//      match i (scan de sufixo com cub::DeviceScan / MinOp); cadeia alcancavel
//      do inicio por potencias f^(2^k) (O(log n) rodadas); ranking por
//      duplicacao de ponteiros; espalha resultados (starts, lens, dists)
//
// API (host pointers):
//   int gpurar_lz77_greedy(const uint8_t* in, uint32_t n, int32_t min_len,
//                          int32_t max_len, int32_t janela, int32_t cadeia,
//                          int32_t lazy, int32_t* out_starts, int32_t* out_lens,
//                          int32_t* out_dists, int64_t* out_count);
//   Retorno: 0 ok; 1 erro CUDA.
//   out_* devem ter capacidade n; *out_count = numero de matches.

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__global__ void k_hash_keys(const uint8_t* __restrict__ in, int m, int k,
                            uint64_t* __restrict__ keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    uint32_t h = 0;
    for (int j = 0; j < k; ++j) h = h * 257u + (uint32_t)in[i + j];
    keys[i] = ((uint64_t)h << 32) | (uint32_t)i;
}

__global__ void k_rank(const uint64_t* __restrict__ keys, int m, int* __restrict__ rank) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    uint32_t pos = (uint32_t)(keys[j] & 0xFFFFFFFFull);
    rank[pos] = j;
}

__global__ void k_cands(const uint64_t* __restrict__ keys, const int* __restrict__ rank,
                        const uint8_t* __restrict__ in, int n, int m, int min_len,
                        int max_len, int janela, int C, int too_far,
                        int* __restrict__ out_cand, int* __restrict__ out_len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int j = rank[i];
    uint32_t hi = (uint32_t)(keys[j] >> 32);
    int best_len = 0;
    int best_cand = -1;
    int lim = max_len;
    if (i + lim > n) lim = n - i;
    // hash base-257 e injetivo para k <= 3 bytes: os k primeiros batem
    int start = (min_len <= 3) ? min_len : 0;
    if (start > lim) start = lim;
    for (int c = 1; c <= C; ++c) {
        if (j < c) break;
        uint64_t kp = keys[j - c];
        if ((uint32_t)(kp >> 32) != hi) break;  // mesmo hash nao existe mais
        int cand = (int)(uint32_t)(kp & 0xFFFFFFFFull);
        if (i - cand > janela) break;  // mais antigo => distancia so cresce
        if (best_len >= lim) break;
        // rejeicao rapida: para vencer best_len o byte em best_len tem que bater
        if (best_len > 0 && in[cand + best_len] != in[i + best_len]) continue;
        int l = start;
        while (l < lim && in[cand + l] == in[i + l]) ++l;
        if (l > best_len) {  // empate mantem o mais proximo (c menor)
            best_len = l;
            best_cand = cand;
        }
    }
    // como o zlib (TOO_FAR): descarta match minimo a distancia grande
    if (too_far > 0 && best_cand >= 0 && best_len == min_len && i - best_cand > too_far) {
        best_cand = -1;
        best_len = 0;
    }
    out_cand[i] = best_cand;
    out_len[i] = best_len;
}

__global__ void k_elig(const int* __restrict__ cand_len, int m, int min_len, int lazy,
                       int max_lazy, int* __restrict__ endv, int* __restrict__ sc_rev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int L = cand_len[i];
    bool ok = (L >= min_len) &&
              (lazy == 0 || (max_lazy > 0 && L >= max_lazy) || i == m - 1 ||
               L >= cand_len[i + 1]);
    endv[i] = ok ? (i + L) : -1;
    sc_rev[m - 1 - i] = ok ? i : m;  // invertido para scan inclusivo de minimo
}

struct MinOp {
    __device__ __forceinline__ int operator()(const int& a, const int& b) const {
        return a < b ? a : b;
    }
};

__global__ void k_nxt(const int* __restrict__ endv, const int* __restrict__ scan, int m,
                      int* __restrict__ nxt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > m) return;
    if (i == m) { nxt[m] = m; return; }
    int e = endv[i];
    int v = m;
    if (e >= 0 && e < m) v = scan[(m - 1) - e];  // suf[e]
    nxt[i] = v;
}

__global__ void k_set_one(uint8_t* vis, int idx) { if (idx >= 0) vis[idx] = 1; }

__global__ void k_expand(const int* __restrict__ powIn, int* __restrict__ powOut,
                         uint8_t* __restrict__ vis, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > m) return;
    int j = powIn[i];
    if (i < m && vis[i] && j < m) {
        volatile uint8_t* v = vis;  // corrida benigna: so marca sucessores da cadeia
        v[j] = 1;
    }
    powOut[i] = powIn[j];
}

__global__ void k_rank_init(const uint8_t* __restrict__ vis, const int* __restrict__ nxt,
                            int m, int* __restrict__ jump, int* __restrict__ dist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > m) return;
    if (i == m) { jump[m] = m; dist[m] = 0; return; }
    if (vis[i]) { jump[i] = nxt[i]; dist[i] = 1; }
    else { jump[i] = m; dist[i] = 0; }
}

__global__ void k_double(const int* __restrict__ jumpIn, const int* __restrict__ distIn,
                         int* __restrict__ jumpOut, int* __restrict__ distOut, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > m) return;
    int j = jumpIn[i];
    jumpOut[i] = jumpIn[j];
    distOut[i] = distIn[i] + distIn[j];
}

__global__ void k_scatter(const uint8_t* __restrict__ vis, const int* __restrict__ dist,
                          int chain_len, const int* __restrict__ cand,
                          const int* __restrict__ cand_len, int m,
                          int* __restrict__ os, int* __restrict__ ol,
                          int* __restrict__ od) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    if (!vis[i]) return;
    int r = chain_len - dist[i];
    os[r] = i;
    ol[r] = cand_len[i];
    od[r] = i - cand[i];
}

// ---------------------------------------------------------------------------
// Fronteira de Pareto por posicao (para parsing otimo em CPU):
// pares uint32 = (dist << 16) | len, por posicao em ordem da varredura
// (distancia crescente, comprimento estritamente crescente). Mesma logica do
// build_pareto_cpu no lz77_cpu.cpp.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int pareto_scan_pos(
        const uint64_t* __restrict__ keys, const int* __restrict__ rank,
        const uint8_t* __restrict__ in, int n, int i, int min_len, int max_len,
        int janela, int C, int too_far, uint32_t* out_pairs, int base) {
    int j = rank[i];
    uint32_t hi = (uint32_t)(keys[j] >> 32);
    int lim = max_len;
    if (i + lim > n) lim = n - i;
    int start = (min_len <= 3) ? min_len : 0;
    if (start > lim) start = lim;
    int best_len = 0;
    int cnt = 0;
    for (int c = 1; c <= C; ++c) {
        if (j < c) break;
        uint64_t kp = keys[j - c];
        if ((uint32_t)(kp >> 32) != hi) break;
        int cand = (int)(uint32_t)(kp & 0xFFFFFFFFull);
        int dist = i - cand;
        if (dist > janela) break;
        if (best_len >= lim) break;
        if (best_len > 0 && in[cand + best_len] != in[i + best_len]) continue;
        int l = start;
        while (l < lim && in[cand + l] == in[i + l]) ++l;
        if (l >= min_len && l > best_len) {
            if (!(too_far > 0 && l == min_len && dist > too_far)) {
                best_len = l;
                if (out_pairs) out_pairs[base + cnt] = ((uint32_t)dist << 16) | (uint32_t)l;
                ++cnt;
            }
        }
    }
    return cnt;
}

__global__ void k_pareto_count(const uint64_t* __restrict__ keys,
                               const int* __restrict__ rank,
                               const uint8_t* __restrict__ in, int n, int m,
                               int min_len, int max_len, int janela, int C,
                               int too_far, int32_t* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    counts[i] = pareto_scan_pos(keys, rank, in, n, i, min_len, max_len, janela,
                                C, too_far, nullptr, 0);
}

__global__ void k_pareto_fill(const uint64_t* __restrict__ keys,
                              const int* __restrict__ rank,
                              const uint8_t* __restrict__ in, int n, int m,
                              int min_len, int max_len, int janela, int C,
                              int too_far, const int32_t* __restrict__ off,
                              uint32_t* __restrict__ pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    pareto_scan_pos(keys, rank, in, n, i, min_len, max_len, janela, C, too_far,
                    pairs, off[i]);
}

__global__ void k_zero_i32(int32_t* p) { if (threadIdx.x == 0) *p = 0; }

// ---------------------------------------------------------------------------
// Host: buffers persistentes
// ---------------------------------------------------------------------------
struct Scratch {
    uint8_t* in = nullptr; size_t in_cap = 0;
    uint64_t* keysA = nullptr; uint64_t* keysB = nullptr;
    size_t keys_cap = 0; size_t keysB_cap = 0;
    uint8_t* tmp = nullptr; size_t tmp_cap = 0;
    int* rank = nullptr; int* cand = nullptr; int* clen = nullptr;
    int* endv = nullptr; int* sc = nullptr; int* scan = nullptr; int* nxt = nullptr;
    uint8_t* vis = nullptr;
    int* powA = nullptr; int* powB = nullptr;
    int* jumpA = nullptr; int* jumpB = nullptr;
    int* distA = nullptr; int* distB = nullptr;
    int* os = nullptr; int* ol = nullptr; int* od = nullptr;
    int32_t* pcnt = nullptr; size_t pcnt_cap = 0;
    int32_t* poff = nullptr; size_t poff_cap = 0;
    uint32_t* ppares = nullptr; size_t ppares_cap = 0;
    size_t int_cap = 0;  // capacidade dos arrays int de tamanho m (+1)
};
static Scratch g;

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "[lz77_native] CUDA erro %d (%s) em %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); cudaGetLastError(); return 1; } } while (0)

static int crescer(void** p, size_t* cap, size_t precisa) {
    if (precisa <= *cap) return 0;
    if (*p) cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    if (cudaMalloc(p, precisa) != cudaSuccess) return 1;
    *cap = precisa;
    return 0;
}

static int preparar(size_t m) {
    size_t n_int = m + 1;
    if (n_int <= g.int_cap) return 0;
    int** ips[] = {&g.rank, &g.cand, &g.clen, &g.endv, &g.sc, &g.scan, &g.nxt,
                   &g.powA, &g.powB, &g.jumpA, &g.jumpB, &g.distA, &g.distB,
                   &g.os, &g.ol, &g.od};
    for (size_t k = 0; k < sizeof(ips) / sizeof(ips[0]); ++k) {
        if (*ips[k]) cudaFree(*ips[k]);
        *ips[k] = nullptr;
        if (cudaMalloc((void**)ips[k], n_int * sizeof(int)) != cudaSuccess) return 1;
    }
    if (g.vis) cudaFree(g.vis);
    g.vis = nullptr;
    if (cudaMalloc((void**)&g.vis, n_int) != cudaSuccess) return 1;
    g.int_cap = n_int;
    return 0;
}

static int preparar_tmp(size_t precisa) {
    if (precisa <= g.tmp_cap) return 0;
    if (g.tmp) cudaFree(g.tmp);
    g.tmp = nullptr;
    g.tmp_cap = 0;
    if (cudaMalloc((void**)&g.tmp, precisa) != cudaSuccess) return 1;
    g.tmp_cap = precisa;
    return 0;
}

static int lz77_greedy_impl(const uint8_t* in, const uint8_t* dev_in, uint32_t n,
                            int32_t min_len, int32_t max_len, int32_t janela,
                            int32_t cadeia, int32_t lazy, int32_t max_lazy, int32_t too_far,
                            int32_t* out_starts, int32_t* out_lens, int32_t* out_dists,
                            int64_t* out_count) {
    if (!out_count) return 1;
    *out_count = 0;
    if ((!in && !dev_in) || n == 0 || min_len < 1) return 0;
    int m = (int)n - min_len + 1;
    if (m < 2) return 0;
    int C = cadeia < 1 ? 1 : cadeia;
    int bloco = 256;

    if (crescer((void**)&g.keysA, &g.keys_cap, (size_t)m * sizeof(uint64_t))) return 1;
    if (crescer((void**)&g.keysB, &g.keysB_cap, (size_t)m * sizeof(uint64_t))) return 1;
    if (preparar((size_t)m)) return 1;

    const uint8_t* src_dev = dev_in;
    if (!src_dev) {
        if (crescer((void**)&g.in, &g.in_cap, n)) return 1;
        CUDA_OK(cudaMemcpy(g.in, in, n, cudaMemcpyHostToDevice));
        src_dev = g.in;
    }

    int grid = (m + bloco - 1) / bloco;
    k_hash_keys<<<grid, bloco>>>(src_dev, m, min_len, g.keysA);
    CUDA_OK(cudaGetLastError());

    // sort das chaves u64 (hash<<32 | pos) via CUB
    size_t temp_bytes = 0;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, g.keysA, g.keysB, m));
    if (preparar_tmp(temp_bytes ? temp_bytes : 1)) return 1;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(g.tmp, temp_bytes, g.keysA, g.keysB, m));

    k_rank<<<grid, bloco>>>(g.keysB, m, g.rank);
    CUDA_OK(cudaGetLastError());
    k_cands<<<grid, bloco>>>(g.keysB, g.rank, src_dev, (int)n, m, min_len, max_len, janela,
                             C, too_far, g.cand, g.clen);
    CUDA_OK(cudaGetLastError());
    k_elig<<<grid, bloco>>>(g.clen, m, min_len, lazy, max_lazy, g.endv, g.sc);
    CUDA_OK(cudaGetLastError());

    // scan inclusivo de minimo em g.sc -> g.scan (CUB)
    size_t scan_bytes = 0;
    CUDA_OK(cub::DeviceScan::InclusiveScan(nullptr, scan_bytes, g.sc, g.scan, MinOp(), m));
    if (preparar_tmp(scan_bytes > g.tmp_cap ? scan_bytes : g.tmp_cap)) return 1;
    CUDA_OK(cub::DeviceScan::InclusiveScan(g.tmp, scan_bytes, g.sc, g.scan, MinOp(), m));

    k_nxt<<<(m + 1 + bloco - 1) / bloco, bloco>>>(g.endv, g.scan, m, g.nxt);
    CUDA_OK(cudaGetLastError());
    int head = m;
    // head = primeiro candidato elegivel >= 0 = suf(0) = scan[m-1]
    CUDA_OK(cudaMemcpy(&head, g.scan + (m - 1), sizeof(int), cudaMemcpyDeviceToHost));
    if (head >= m) return 0;  // nenhum candidato

    // vis: expansao de alcance a partir do head com potencias f^(2^k)
    CUDA_OK(cudaMemset(g.vis, 0, (size_t)m + 1));
    k_set_one<<<1, 1>>>(g.vis, head);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(g.powA, g.nxt, (size_t)(m + 1) * sizeof(int), cudaMemcpyDeviceToDevice));
    int rounds = 0;
    for (int t = m; t > 0; t >>= 1) ++rounds;
    ++rounds;
    int* pIn = g.powA;
    int* pOut = g.powB;
    for (int r = 0; r < rounds; ++r) {
        k_expand<<<(m + 1 + bloco - 1) / bloco, bloco>>>(pIn, pOut, g.vis, m);
        int* t = pIn; pIn = pOut; pOut = t;
    }
    CUDA_OK(cudaGetLastError());

    // ranking por duplicacao de ponteiros
    k_rank_init<<<(m + 1 + bloco - 1) / bloco, bloco>>>(g.vis, g.nxt, m, g.jumpA, g.distA);
    CUDA_OK(cudaGetLastError());
    int* jIn = g.jumpA; int* jOut = g.jumpB;
    int* dIn = g.distA; int* dOut = g.distB;
    for (int r = 0; r < rounds; ++r) {
        k_double<<<(m + 1 + bloco - 1) / bloco, bloco>>>(jIn, dIn, jOut, dOut, m);
        int* tj = jIn; jIn = jOut; jOut = tj;
        int* td = dIn; dIn = dOut; dOut = td;
    }
    CUDA_OK(cudaGetLastError());
    int chain_len = 0;
    CUDA_OK(cudaMemcpy(&chain_len, dIn + head, sizeof(int), cudaMemcpyDeviceToHost));
    if (chain_len <= 0) return 0;

    k_scatter<<<grid, bloco>>>(g.vis, dIn, chain_len, g.cand, g.clen, m, g.os, g.ol, g.od);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(out_starts, g.os, (size_t)chain_len * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_lens, g.ol, (size_t)chain_len * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(out_dists, g.od, (size_t)chain_len * sizeof(int), cudaMemcpyDeviceToHost));
    *out_count = chain_len;
    return 0;
}

extern "C" {

GPURAR_EXPORT int gpurar_lz77_greedy(const uint8_t* in, uint32_t n, int32_t min_len,
                                     int32_t max_len, int32_t janela, int32_t cadeia,
                                     int32_t lazy, int32_t max_lazy, int32_t too_far,
                                     int32_t* out_starts, int32_t* out_lens,
                                     int32_t* out_dists, int64_t* out_count) {
    return lz77_greedy_impl(in, nullptr, n, min_len, max_len, janela, cadeia, lazy,
                            max_lazy, too_far, out_starts, out_lens, out_dists, out_count);
}

GPURAR_EXPORT int gpurar_lz77_greedy_dev(const uint8_t* d_in, uint32_t n, int32_t min_len,
                                         int32_t max_len, int32_t janela, int32_t cadeia,
                                         int32_t lazy, int32_t max_lazy, int32_t too_far,
                                         int32_t* out_starts, int32_t* out_lens,
                                         int32_t* out_dists, int64_t* out_count) {
    return lz77_greedy_impl(nullptr, d_in, n, min_len, max_len, janela, cadeia, lazy,
                            max_lazy, too_far, out_starts, out_lens, out_dists, out_count);
}

GPURAR_EXPORT int gpurar_lz77_pareto(const uint8_t* in, uint32_t n,
                                     int32_t min_len, int32_t max_len,
                                     int32_t janela, int32_t cadeia,
                                     int32_t too_far, int32_t* out_off,
                                     uint32_t* out_pairs, uint32_t cap_pairs,
                                     int64_t* out_total, int32_t* out_m) {
    if (!out_total || !out_m) return 1;
    *out_total = 0;
    *out_m = 0;
    if (!in || n == 0 || min_len < 1 || max_len < min_len || janela < 1) return 0;
    int m = (int)n - min_len + 1;
    if (m < 2) { *out_m = m > 0 ? m : 0; return 0; }
    int C = cadeia < 1 ? 1 : cadeia;
    int jan = janela > 32768 ? 32768 : janela;
    int maxl = max_len > 258 ? 258 : max_len;
    int bloco = 256;

    if (crescer((void**)&g.in, &g.in_cap, n)) return 1;
    if (crescer((void**)&g.keysA, &g.keys_cap, (size_t)m * sizeof(uint64_t))) return 1;
    if (crescer((void**)&g.keysB, &g.keysB_cap, (size_t)m * sizeof(uint64_t))) return 1;
    if (preparar((size_t)m)) return 1;
    if (crescer((void**)&g.pcnt, &g.pcnt_cap, (size_t)m * sizeof(int32_t))) return 1;
    if (crescer((void**)&g.poff, &g.poff_cap, (size_t)(m + 1) * sizeof(int32_t))) return 1;

    CUDA_OK(cudaMemcpy(g.in, in, n, cudaMemcpyHostToDevice));
    int grid = (m + bloco - 1) / bloco;
    k_hash_keys<<<grid, bloco>>>(g.in, m, min_len, g.keysA);
    CUDA_OK(cudaGetLastError());
    size_t temp_bytes = 0;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, g.keysA, g.keysB, m));
    if (preparar_tmp(temp_bytes ? temp_bytes : 1)) return 1;
    CUDA_OK(cub::DeviceRadixSort::SortKeys(g.tmp, temp_bytes, g.keysA, g.keysB, m));
    k_rank<<<grid, bloco>>>(g.keysB, m, g.rank);
    CUDA_OK(cudaGetLastError());
    k_pareto_count<<<grid, bloco>>>(g.keysB, g.rank, g.in, (int)n, m, min_len,
                                    maxl, jan, C, too_far, g.pcnt);
    CUDA_OK(cudaGetLastError());
    k_zero_i32<<<1, 1>>>(g.poff);
    CUDA_OK(cudaGetLastError());
    size_t scan_bytes = 0;
    CUDA_OK(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, g.pcnt, g.poff + 1, m));
    if (preparar_tmp(scan_bytes > g.tmp_cap ? scan_bytes : g.tmp_cap)) return 1;
    CUDA_OK(cub::DeviceScan::InclusiveSum(g.tmp, scan_bytes, g.pcnt, g.poff + 1, m));
    int total = 0;
    CUDA_OK(cudaMemcpy(&total, g.poff + m, 4, cudaMemcpyDeviceToHost));
    *out_total = total;
    *out_m = m;
    if ((size_t)total > g.ppares_cap && total > 0) {
        if (g.ppares) cudaFree(g.ppares);
        g.ppares = nullptr;
        g.ppares_cap = 0;
        if (cudaMalloc((void**)&g.ppares, (size_t)total * sizeof(uint32_t)) != cudaSuccess) return 1;
        g.ppares_cap = (size_t)total;
    }
    if ((uint32_t)total > cap_pairs || (total > 0 && !out_pairs)) return 2;
    if (total > 0) {
        k_pareto_fill<<<grid, bloco>>>(g.keysB, g.rank, g.in, (int)n, m, min_len,
                                       maxl, jan, C, too_far, g.poff, g.ppares);
        CUDA_OK(cudaGetLastError());
    }
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(out_off, g.poff, (size_t)(m + 1) * sizeof(int32_t),
                       cudaMemcpyDeviceToHost));
    if (total > 0)
        CUDA_OK(cudaMemcpy(out_pairs, g.ppares, (size_t)total * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
    return 0;
}

}  // extern "C"
