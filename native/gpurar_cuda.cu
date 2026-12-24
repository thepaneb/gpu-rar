// Núcleo CUDA nativo do formato .gpurar (algoritmo 2) — sem Python/torch.
//
// Reutiliza o mesmo código host de native/gpurar_core.cpp (incluído com
// GPURAR_CUDA_BUILD e prefixo gpurar_cuda_) e substitui as etapas pesadas do
// payload alg1/alg2 por kernels CUDA próprios, com fallback CPU automático:
//
//   compressão (por chunk, 100% na GPU até o bit-packing Huffman):
//     - BWT: suffix array por prefix-doubling circular com chaves u64
//       (rank[i] << b | rank[i+k]) + cub::DeviceRadixSort::SortPairs + scan;
//     - MTF encode em blocos de 8192 (1 thread/bloco na GPU, lista em shared);
//     - RLE encode (flags + scan + scatter de inícios de run);
//     - comprimentos únicos/inv (radix sort de chaves int32 + unique + busca
//       binária);
//     - Huffman canônico (comprimentos/códigos no host, iguais ao core):
//       histograma na GPU, ExclusiveSum dos tamanhos, atomicOr nas palavras
//       de 32 bits e atomicMin no gap array.
//   bzip2 (codec 21): BWT cíclico (SA sem sentinela) na GPU via hook em
//     third_party/bzip2/blocksort.c (GPURAR_BZIP2_GPU); MTF/RLE/Huffman e
//     decoder continuam no código vendor CPU (stream bzip2 padrão).
//   descompressão (payload na GPU):
//     - Huffman decode paralelo por palavra de 32 bits (contagem + scan +
//       preenchimento, tabela de decodificação no host como no core);
//     - gather de comprimentos, RLE decode por busca binária nos inícios;
//     - MTF decode em blocos (1 thread/bloco, lista em shared);
//     - BWT decode: LF mapping com histogramas por bloco + pointer doubling
//       e escrita direta dos bytes.
//
// O resultado é byte-idêntico ao CPU (gpurar_core.dll) e interoperável com o
// decoder Python. Chunks acima de GPU_MAX_CHUNK (ou qualquer falha de
// alocação/CUDA) caem automaticamente no caminho CPU dentro da mesma DLL.
//
// API C (mesmos nomes do core, prefixo gpurar_cuda_):
//   int gpurar_cuda_gpurar_compress(const uint8_t*, uint64_t, uint64_t, int32_t,
//                                   uint8_t**, uint64_t*);
//   int gpurar_cuda_gpurar_decompress(const uint8_t*, uint64_t,
//                                     uint8_t**, uint64_t*);
//   int gpurar_cuda_disponivel();            // 1 se há device CUDA
//   const char* gpurar_cuda_nome();          // nome do device (ou "")
//   const char* gpurar_cuda_ultimo_motor();  // "gpu" ou "cpu" no último payload
//   mais free/ultimo_erro/versao/crc32/deflate_* (com prefixo gpurar_cuda_).

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>
#include <memory>

#define GPURAR_PREFIX gpurar_cuda_
#define GPURAR_CUDA_BUILD 1
#include "gpurar_core.cpp"

// Funções C dos outros TUs linkados no gpurar_cuda (LZ77/pack/inflate/DP CPU).
extern "C" {
int gpurar_lz77_greedy(const uint8_t* in, uint32_t n, int32_t min_len, int32_t max_len,
                       int32_t janela, int32_t cadeia, int32_t lazy, int32_t max_lazy,
                       int32_t too_far, int32_t* out_starts, int32_t* out_lens,
                       int32_t* out_dists, int64_t* out_count);
int gpurar_lz77_greedy_dev(const uint8_t* d_in, uint32_t n, int32_t min_len,
                           int32_t max_len, int32_t janela, int32_t cadeia,
                           int32_t lazy, int32_t max_lazy, int32_t too_far,
                           int32_t* out_starts, int32_t* out_lens,
                           int32_t* out_dists, int64_t* out_count);
int gpurar_lz77_pareto(const uint8_t* in, uint32_t n, int32_t min_len, int32_t max_len,
                       int32_t janela, int32_t cadeia, int32_t too_far, int32_t* out_off,
                       uint32_t* out_pairs, uint32_t cap_pairs, int64_t* out_total,
                       int32_t* out_m);
int gpurar_tokens_begin(const uint8_t* in, uint32_t n, const int32_t* starts,
                        const int32_t* lens, const int32_t* dists, int32_t n_matches,
                        int32_t* counts_ll, int32_t* counts_d, int64_t* extra_len,
                        int64_t* extra_dist, int32_t* n_tokens);
int gpurar_pack_block(const int32_t* hdr_vals, const int32_t* hdr_bits, int32_t n_hdr,
                      const uint16_t* ll_len, const uint16_t* ll_rev, const uint16_t* d_len,
                      const uint16_t* d_rev, uint32_t* out_words, uint32_t cap_words,
                      int64_t* total_bits, int32_t* n_words);
int gpurar_inflate_batch(const uint8_t* comp_all, const uint32_t* comp_off,
                         const uint32_t* comp_len, uint8_t* out_all, const uint32_t* out_off,
                         const uint32_t* out_cap, int32_t* written, int n_entries);
int gpurar_dp_pareto_cpu(const uint8_t* in, uint32_t n, const int32_t* off, int32_t m,
                         const uint32_t* pares, int32_t min_len, int32_t max_len,
                         int32_t iteracoes, int32_t podar, int32_t* out_starts,
                         int32_t* out_lens, int32_t* out_dists, int64_t* out_count,
                         int64_t* out_bits);
}

namespace {

constexpr int GPU_MAX_CHUNK = 8 << 20;
constexpr int TPB = 256;
constexpr int MTF_BLOCK_GPU = 8192;
constexpr int MTF_ALF = 257;  // símbolos do BWT vêm de bytes + sentinela (0..256)
constexpr int BWT_TILE = 1024;

struct DBuf {
    void* p = nullptr;
    size_t cap = 0;
    bool reservar(size_t bytes) {
        if (bytes <= cap) return true;
        if (p) {
            cudaFree(p);
            p = nullptr;
            cap = 0;
        }
        if (bytes == 0) return true;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            p = nullptr;
            cudaGetLastError();
            return false;
        }
        cap = bytes;
        return true;
    }
    template <class T>
    T* ptr() {
        return (T*)p;
    }
};

struct Pool {
    // arrays int32 do tamanho do chunk (m = n + 1)
    DBuf t, rank_a, rank_b, vals_a, vals_b, flag, inc, bwt, seq;
    DBuf starts_pos, vals, lens, sorted, uniq, inv, leni, offi;
    DBuf keys_a, keys_b;
    DBuf counts, lentbl, revtbl, words, raw;
    DBuf small1, small2, small3, small4;
    DBuf dec_words, dec_gap, dec_tsym, dec_tlen, dec_bstart;
    DBuf dec_nxt, dec_dist, dec_nxt2, dec_dist2;
    DBuf hist_mat, out_bytes, in_dev;
    DBuf cub_tmp;
    bool alocar(DBuf& b, size_t n, size_t elem) { return b.reservar(n * elem); }
    void* tmp(size_t bytes) {
        if (!cub_tmp.reservar(bytes)) return nullptr;
        return cub_tmp.p;
    }
};

Pool g_pool;
bool g_ultimo_gpu = false;

#define CK(call)                                                             \
    do {                                                                     \
        cudaError_t _e = (call);                                             \
        if (_e != cudaSuccess) {                                             \
            g_erro = cudaGetErrorString(_e);                                 \
            cudaGetLastError();                                              \
            return false;                                                    \
        }                                                                    \
    } while (0)

template <class T>
bool h2d(T* dev, const T* host, size_t n) {
    if (n == 0) return true;
    if (cudaMemcpy(dev, host, n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        g_erro = cudaGetErrorString(cudaGetLastError());
        cudaGetLastError();
        return false;
    }
    return true;
}

template <class T>
bool d2h(T* host, const T* dev, size_t n) {
    if (n == 0) return true;
    if (cudaMemcpy(host, dev, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        g_erro = cudaGetErrorString(cudaGetLastError());
        cudaGetLastError();
        return false;
    }
    return true;
}

inline int grade(int n, int t) { return (n + t - 1) / t; }
inline int bit_width_u32(uint32_t v) {
    int b = 0;
    while ((1u << b) <= v) ++b;
    return b;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__global__ void k_init_t_rank(const uint8_t* __restrict__ in, int n, int offset,
                              const int* __restrict__ map_t, int* __restrict__ t,
                              int* __restrict__ rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int v = (int)in[i] - offset;
        t[i] = v;
        rank[i] = map_t[v];
    }
    if (i == 0) {
        t[n] = 0;
        rank[n] = map_t[0];
    }
}

__global__ void k_make_keys(const int* __restrict__ rank, int m, int k, int b,
                            uint64_t* __restrict__ keys, int* __restrict__ vals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int j = i + k;
    if (j >= m) j -= m;
    keys[i] = ((uint64_t)(uint32_t)rank[i] << b) | (uint64_t)(uint32_t)rank[j];
    vals[i] = i;
}

__global__ void k_diff_keys(const uint64_t* __restrict__ keys, int m, int* __restrict__ flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    flag[i] = (i == 0 || keys[i] != keys[i - 1]) ? 1 : 0;
}

__global__ void k_scatter_rank(const int* __restrict__ vals, const int* __restrict__ inc, int m,
                               int* __restrict__ rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    rank[vals[i]] = inc[i] - 1;
}

__global__ void k_invert_rank(const int* __restrict__ rank, int m, int* __restrict__ sa) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    sa[rank[i]] = i;
}

__global__ void k_bwt_from_sa(const int* __restrict__ sa, const int* __restrict__ t, int m,
                              int* __restrict__ bwt, int* __restrict__ primary) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    int p = sa[j];
    if (p == 0) {
        atomicMin(primary, j);
        p = m;
    }
    bwt[j] = t[p - 1];
}

// MTF: 1 thread por bloco de 8192; lista (símbolos em ordem de recência) e
// posição inversa em shared memory. Custo por elemento O(rank).
__global__ void k_mtf_encode(const int* __restrict__ x, int n, int block,
                             int* __restrict__ out) {
    extern __shared__ int sh[];
    int* lista = sh;
    int* pos = sh + MTF_ALF;
    if (threadIdx.x != 0) return;
    int b0 = blockIdx.x * block;
    int B = n - b0;
    if (B > block) B = block;
    if (B <= 0) return;
    for (int i = 0; i < MTF_ALF; ++i) {
        lista[i] = i;
        pos[i] = i;
    }
    for (int j = 0; j < B; ++j) {
        int s = x[b0 + j];
        int r = pos[s];
        out[b0 + j] = r;
        for (int k = r; k > 0; --k) {
            int v = lista[k - 1];
            lista[k] = v;
            pos[v] = k;
        }
        lista[0] = s;
        pos[s] = 0;
    }
}

__global__ void k_mtf_decode(const int* __restrict__ x, int n, int block,
                             int* __restrict__ out, int* __restrict__ erro) {
    extern __shared__ int sh[];
    int* lista = sh;
    if (threadIdx.x != 0) return;
    int b0 = blockIdx.x * block;
    int B = n - b0;
    if (B > block) B = block;
    if (B <= 0) return;
    for (int i = 0; i < MTF_ALF; ++i) lista[i] = i;
    for (int j = 0; j < B; ++j) {
        int r = x[b0 + j];
        if ((unsigned)r >= (unsigned)MTF_ALF) {
            atomicExch(erro, 1);
            r = 0;
        }
        int s = lista[r];
        out[b0 + j] = s;
        for (int k = r; k > 0; --k) lista[k] = lista[k - 1];
        lista[0] = s;
    }
}

__global__ void k_rle_flag(const int* __restrict__ x, int m, int* __restrict__ flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    flag[i] = (i == 0 || x[i] != x[i - 1]) ? 1 : 0;
}

__global__ void k_rle_start_pos(const int* __restrict__ inc, int m, int* __restrict__ starts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    int antes = (i == 0) ? 0 : inc[i - 1];
    if (inc[i] != antes) starts[inc[i] - 1] = i;
}

__global__ void k_rle_build(const int* __restrict__ x, const int* __restrict__ starts, int K,
                            int m, int* __restrict__ vals, int* __restrict__ lens) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= K) return;
    int a = starts[r];
    int b = (r + 1 < K) ? starts[r + 1] : m;
    vals[r] = x[a];
    lens[r] = b - a;
}

__global__ void k_unique_flag(const int* __restrict__ sorted, int K, int* __restrict__ flag) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    flag[i] = (i == 0 || sorted[i] != sorted[i - 1]) ? 1 : 0;
}

__global__ void k_unique_scatter(const int* __restrict__ sorted, const int* __restrict__ incU,
                                 int K, int* __restrict__ uniq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    int antes = (i == 0) ? 0 : incU[i - 1];
    if (incU[i] != antes) uniq[incU[i] - 1] = sorted[i];
}

__global__ void k_inv_lookup(const int* __restrict__ lens, int K, const int* __restrict__ uniq,
                             int U, int* __restrict__ inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    int v = lens[i];
    int lo = 0, hi = U;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (uniq[mid] < v)
            lo = mid + 1;
        else
            hi = mid;
    }
    inv[i] = lo;
}

__global__ void k_max_reduce(const int* __restrict__ x, int n, int* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int local = 0;
    bool tem = false;
    for (; i < n; i += stride) {
        int v = x[i];
        if (!tem || v > local) {
            local = v;
            tem = true;
        }
    }
    if (tem) atomicMax(out, local);
}

__global__ void k_hist(const int* __restrict__ x, int n, int A, int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        int v = x[i];
        if ((unsigned)v < (unsigned)A) atomicAdd(&counts[v], 1);
    }
}

__global__ void k_init_words(uint32_t* __restrict__ words, uint32_t* __restrict__ raw, int nw,
                             uint32_t initraw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < nw; i += stride) {
        words[i] = 0;
        raw[i] = initraw;
    }
}

__global__ void k_huff_len(const int* __restrict__ seq, const int* __restrict__ len_tbl, int K,
                           int* __restrict__ leni) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    leni[i] = len_tbl[seq[i]];
}

__global__ void k_huff_pack(const int* __restrict__ seq, const int* __restrict__ offi,
                            const int* __restrict__ rev_tbl, int K,
                            uint32_t* __restrict__ words, uint32_t* __restrict__ raw) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    int off = offi[i];
    int w = off >> 5;
    int sh = off & 31;
    uint64_t val = (uint64_t)(uint32_t)rev_tbl[seq[i]] << sh;
    atomicOr(&words[w], (uint32_t)val);
    uint32_t hi = (uint32_t)(val >> 32);
    if (hi) atomicOr(&words[w + 1], hi);
    atomicMin(&raw[w], (uint32_t)sh);
}

// ---- decode Huffman (uma thread por palavra de 32 bits) ----
__device__ __forceinline__ uint32_t ler32(const uint32_t* __restrict__ words, int nw, int pp) {
    int w = pp >> 5;
    if (w > nw - 2) w = nw - 2;
    int sh = pp & 31;
    uint32_t lo = words[w] >> sh;
    uint32_t hi = (sh == 0) ? 0u : (words[w + 1] << (32 - sh));
    return lo | hi;
}

__global__ void k_huff_dec_count(const uint32_t* __restrict__ words,
                                 const uint8_t* __restrict__ gap,
                                 const int* __restrict__ tab_len, int nw, int n_bits,
                                 uint32_t mask, int* __restrict__ counts,
                                 int* __restrict__ erro) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nw) return;
    int ini = w * 32 + (int)gap[w];
    bool ativo = (gap[w] < 32) && (ini < n_bits);
    int limite = w * 32 + 32;
    int cnt = 0;
    int pp = ini;
    while (ativo) {
        uint32_t v = ler32(words, nw, pp) & mask;
        int l = tab_len[(int)v];
        if (l <= 0) {
            atomicExch(erro, 1);
            counts[w] = 0;
            return;
        }
        ++cnt;
        pp += l;
        ativo = (pp < limite) && (pp < n_bits);
    }
    counts[w] = cnt;
}

__global__ void k_huff_dec_fill(const uint32_t* __restrict__ words,
                                const uint8_t* __restrict__ gap,
                                const int* __restrict__ tab_sym,
                                const int* __restrict__ tab_len, int nw, int n_bits,
                                uint32_t mask, const int* __restrict__ starts,
                                int* __restrict__ out, int* __restrict__ erro) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= nw) return;
    int ini = w * 32 + (int)gap[w];
    bool ativo = (gap[w] < 32) && (ini < n_bits);
    int limite = w * 32 + 32;
    int pos = starts[w];
    int pp = ini;
    while (ativo) {
        uint32_t v = ler32(words, nw, pp) & mask;
        int l = tab_len[(int)v];
        if (l <= 0) {
            atomicExch(erro, 1);
            return;
        }
        out[pos++] = tab_sym[(int)v];
        pp += l;
        ativo = (pp < limite) && (pp < n_bits);
    }
}

__global__ void k_gather_lens(const int* __restrict__ inv, int K, const int* __restrict__ uniq,
                              int k, int* __restrict__ lens, int* __restrict__ erro) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    int idx = inv[i];
    if (idx < 0 || idx >= k) {
        atomicExch(erro, 1);
        lens[i] = 1;
        return;
    }
    int v = uniq[idx];
    if (v <= 0) {
        atomicExch(erro, 1);
        lens[i] = 1;
        return;
    }
    lens[i] = v;
}

__global__ void k_rle_expand(const int* __restrict__ starts, const int* __restrict__ vals, int K,
                             int m, int* __restrict__ out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; p < m; p += stride) {
        int lo = 0, hi = K;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (starts[mid] <= p)
                lo = mid;
            else
                hi = mid;
        }
        out[p] = vals[lo];
    }
}

// ---- BWT decode (LF mapping + pointer doubling) ----
__global__ void k_lf_block_hist(const int* __restrict__ bwt, int m, int A, int tile, int nb,
                                int* __restrict__ hist_mat) {
    extern __shared__ int sh[];
    int b = blockIdx.x;
    int ini = b * tile;
    int fim = ini + tile;
    if (fim > m) fim = m;
    for (int s = threadIdx.x; s < A; s += blockDim.x) sh[s] = 0;
    __syncthreads();
    for (int p = ini + threadIdx.x; p < fim; p += blockDim.x) {
        int s = bwt[p];
        if ((unsigned)s < (unsigned)A) atomicAdd(&sh[s], 1);
    }
    __syncthreads();
    for (int s = threadIdx.x; s < A; s += blockDim.x) hist_mat[(size_t)s * nb + b] = sh[s];
}

// transforma histogramas por bloco em bases exclusivas (ocorrências do símbolo
// antes do início de cada bloco). 1 bloco da grid por símbolo, 1 thread.
__global__ void k_lf_scan_blocks(int* __restrict__ hist_mat, int nb) {
    int s = blockIdx.x;
    int* row = hist_mat + (size_t)s * nb;
    int run = 0;
    for (int b = 0; b < nb; ++b) {
        int v = row[b];
        row[b] = run;
        run += v;
    }
}

__global__ void k_lf_build(const int* __restrict__ bwt, int m, int A, int tile, int nb,
                           const int* __restrict__ bases, const int* __restrict__ starts,
                           int primary, int* __restrict__ nxt, int* __restrict__ dist) {
    extern __shared__ int local[];
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    int ini = b * tile;
    int fim = ini + tile;
    if (fim > m) fim = m;
    for (int s = 0; s < A; ++s) local[s] = bases[(size_t)s * nb + b];
    for (int p = ini; p < fim; ++p) {
        int s = bwt[p];
        int occ = local[s]++;
        int lf = starts[s] + occ;
        if (p == primary) {
            nxt[p] = m;
            dist[p] = 0;
        } else {
            nxt[p] = lf;
            dist[p] = 1;
        }
    }
    if (b == 0) {
        nxt[m] = m;
        dist[m] = 0;
    }
}

__global__ void k_lf_double(const int* __restrict__ nxt, const int* __restrict__ dist, int nn,
                            int* __restrict__ nxt2, int* __restrict__ dist2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < nn; i += stride) {
        int j = nxt[i];
        nxt2[i] = nxt[j];
        dist2[i] = dist[i] + dist[j];
    }
}

__global__ void k_bwt_output(const int* __restrict__ bwt, const int* __restrict__ dist, int m,
                             int off_mod, uint8_t* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < m; i += stride) {
        int64_t pos = ((int64_t)dist[i] + m - 1) % m;
        if (pos < m - 1) out[pos] = (uint8_t)((bwt[i] + off_mod) & 0xFF);
    }
}

// ---------------------------------------------------------------------------
// Host: compressão
// ---------------------------------------------------------------------------
bool bwt_encode_gpu(const uint8_t* ch, int n, int*& d_bwt_out, uint64_t& primary_out,
                    int64_t& offset_out) {
    int m = n + 1;
    if (!g_pool.alocar(g_pool.t, m, 4) || !g_pool.alocar(g_pool.rank_a, m, 4) ||
        !g_pool.alocar(g_pool.rank_b, m, 4) || !g_pool.alocar(g_pool.vals_a, m, 4) ||
        !g_pool.alocar(g_pool.vals_b, m, 4) || !g_pool.alocar(g_pool.flag, m, 4) ||
        !g_pool.alocar(g_pool.inc, m, 4) || !g_pool.alocar(g_pool.bwt, m, 4) ||
        !g_pool.alocar(g_pool.keys_a, m, 8) || !g_pool.alocar(g_pool.keys_b, m, 8) ||
        !g_pool.alocar(g_pool.small2, MTF_ALF, 4) || !g_pool.alocar(g_pool.small3, 1, 4))
        return false;

    int mn = 255;
    for (int i = 0; i < n; ++i)
        if ((int)ch[i] < mn) mn = (int)ch[i];
    int offset = mn - 1;
    int cnt[MTF_ALF];
    std::memset(cnt, 0, sizeof(cnt));
    cnt[0] = 1;  // sentinela
    for (int i = 0; i < n; ++i) ++cnt[(int)ch[i] - offset];
    int map_t[MTF_ALF];
    std::memset(map_t, 0, sizeof(map_t));
    int classes = 0;
    for (int v = 0; v < MTF_ALF; ++v)
        if (cnt[v] > 0) map_t[v] = classes++;
    int* d_map = g_pool.small2.ptr<int>();
    if (!h2d(d_map, map_t, (size_t)MTF_ALF)) return false;

    int* d_t = g_pool.t.ptr<int>();
    int* rank = g_pool.rank_a.ptr<int>();
    int* rank_novo = g_pool.rank_b.ptr<int>();
    uint64_t* keys_a = g_pool.keys_a.ptr<uint64_t>();
    uint64_t* keys_b = g_pool.keys_b.ptr<uint64_t>();
    int* vals_a = g_pool.vals_a.ptr<int>();
    int* vals_b = g_pool.vals_b.ptr<int>();
    int* flag = g_pool.flag.ptr<int>();
    int* inc = g_pool.inc.ptr<int>();

    if (!g_pool.alocar(g_pool.in_dev, (size_t)n, 1)) return false;
    uint8_t* d_in = g_pool.in_dev.ptr<uint8_t>();
    if (!h2d(d_in, ch, (size_t)n)) return false;
    k_init_t_rank<<<grade(n, TPB), TPB>>>(d_in, n, offset, d_map, d_t, rank);
    CK(cudaGetLastError());

    int k = 1;
    while (k < m && classes < m) {
        int b = bit_width_u32((uint32_t)(classes - 1));
        if (b < 1) b = 1;
        k_make_keys<<<grade(m, TPB), TPB>>>(rank, m, k, b, keys_a, vals_a);
        CK(cudaGetLastError());
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, keys_a, keys_b, vals_a, vals_b, m, 0,
                                           2 * b));
        void* tmp = g_pool.tmp(tb);
        if (!tmp) return false;
        CK(cub::DeviceRadixSort::SortPairs(tmp, tb, keys_a, keys_b, vals_a, vals_b, m, 0,
                                           2 * b));
        k_diff_keys<<<grade(m, TPB), TPB>>>(keys_b, m, flag);
        CK(cudaGetLastError());
        size_t sb = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, sb, flag, inc, m));
        tmp = g_pool.tmp(sb);
        if (!tmp) return false;
        CK(cub::DeviceScan::InclusiveSum(tmp, sb, flag, inc, m));
        k_scatter_rank<<<grade(m, TPB), TPB>>>(vals_b, inc, m, rank_novo);
        CK(cudaGetLastError());
        int novo_classes = 0;
        CK(cudaMemcpy(&novo_classes, inc + (m - 1), 4, cudaMemcpyDeviceToHost));
        classes = novo_classes;
        std::swap(rank, rank_novo);
        k <<= 1;
    }
    if (classes != m) {
        g_erro = "BWT CUDA nao convergiu em classes unicas";
        return false;
    }
    int* sa = vals_a;
    k_invert_rank<<<grade(m, TPB), TPB>>>(rank, m, sa);
    CK(cudaGetLastError());

    int* d_bwt = g_pool.bwt.ptr<int>();
    int init_prim = 0x7F7F7F7F;
    int* d_prim = g_pool.small3.ptr<int>();
    if (!h2d(d_prim, &init_prim, 1)) return false;
    k_bwt_from_sa<<<grade(m, TPB), TPB>>>(sa, d_t, m, d_bwt, d_prim);
    CK(cudaGetLastError());
    int prim = 0;
    if (!d2h(&prim, d_prim, 1)) return false;
    if (prim < 0 || prim >= m) {
        g_erro = "BWT CUDA: primary invalido";
        return false;
    }
    d_bwt_out = d_bwt;
    primary_out = (uint64_t)prim;
    offset_out = (int64_t)offset;
    return true;
}

bool rle_encode_gpu(const int* d_seq, int m, int*& d_vals_out, int*& d_lens_out, int& K_out) {
    if (!g_pool.alocar(g_pool.flag, m, 4) || !g_pool.alocar(g_pool.inc, m, 4) ||
        !g_pool.alocar(g_pool.starts_pos, m, 4) || !g_pool.alocar(g_pool.vals, m, 4) ||
        !g_pool.alocar(g_pool.lens, m, 4))
        return false;
    int* flag = g_pool.flag.ptr<int>();
    int* inc = g_pool.inc.ptr<int>();
    k_rle_flag<<<grade(m, TPB), TPB>>>(d_seq, m, flag);
    CK(cudaGetLastError());
    size_t sb = 0;
    CK(cub::DeviceScan::InclusiveSum(nullptr, sb, flag, inc, m));
    void* tmp = g_pool.tmp(sb);
    if (!tmp) return false;
    CK(cub::DeviceScan::InclusiveSum(tmp, sb, flag, inc, m));
    int K = 0;
    CK(cudaMemcpy(&K, inc + (m - 1), 4, cudaMemcpyDeviceToHost));
    if (K <= 0 || K > m) {
        g_erro = "RLE CUDA: contagem invalida";
        return false;
    }
    int* starts_pos = g_pool.starts_pos.ptr<int>();
    int* vals = g_pool.vals.ptr<int>();
    int* lens = g_pool.lens.ptr<int>();
    k_rle_start_pos<<<grade(m, TPB), TPB>>>(inc, m, starts_pos);
    k_rle_build<<<grade(K, TPB), TPB>>>(d_seq, starts_pos, K, m, vals, lens);
    CK(cudaGetLastError());
    d_vals_out = vals;
    d_lens_out = lens;
    K_out = K;
    return true;
}

bool unique_inv_gpu(const int* d_lens, int K, int m, int*& d_uniq_out, int*& d_inv_out,
                    int& U_out) {
    if (!g_pool.alocar(g_pool.sorted, K, 4) || !g_pool.alocar(g_pool.flag, K, 4) ||
        !g_pool.alocar(g_pool.inc, K, 4) || !g_pool.alocar(g_pool.uniq, K, 4) ||
        !g_pool.alocar(g_pool.inv, K, 4))
        return false;
    int* sorted = g_pool.sorted.ptr<int>();
    size_t tb = 0;
    int bits_k = bit_width_u32((uint32_t)m);  // comprimentos de run <= m
    CK(cub::DeviceRadixSort::SortKeys(nullptr, tb, d_lens, sorted, K, 0, bits_k));
    void* tmp = g_pool.tmp(tb);
    if (!tmp) return false;
    CK(cub::DeviceRadixSort::SortKeys(tmp, tb, d_lens, sorted, K, 0, bits_k));
    int* flag = g_pool.flag.ptr<int>();
    int* inc = g_pool.inc.ptr<int>();
    k_unique_flag<<<grade(K, TPB), TPB>>>(sorted, K, flag);
    CK(cudaGetLastError());
    size_t sb = 0;
    CK(cub::DeviceScan::InclusiveSum(nullptr, sb, flag, inc, K));
    tmp = g_pool.tmp(sb);
    if (!tmp) return false;
    CK(cub::DeviceScan::InclusiveSum(tmp, sb, flag, inc, K));
    int U = 0;
    CK(cudaMemcpy(&U, inc + (K - 1), 4, cudaMemcpyDeviceToHost));
    if (U <= 0 || U > K) {
        g_erro = "unique CUDA: contagem invalida";
        return false;
    }
    int* uniq = g_pool.uniq.ptr<int>();
    int* inv = g_pool.inv.ptr<int>();
    k_unique_scatter<<<grade(K, TPB), TPB>>>(sorted, inc, K, uniq);
    k_inv_lookup<<<grade(K, TPB), TPB>>>(d_lens, K, uniq, U, inv);
    CK(cudaGetLastError());
    d_uniq_out = uniq;
    d_inv_out = inv;
    U_out = U;
    return true;
}

bool huff_encode_gpu(const int* d_seq, int K, HuffStream& hs) {
    if (K <= 0) return false;
    if (!g_pool.alocar(g_pool.small1, 1, 4)) return false;
    int* d_max = g_pool.small1.ptr<int>();
    CK(cudaMemset(d_max, 0, 4));
    k_max_reduce<<<grade(K, TPB), TPB>>>(d_seq, K, d_max);
    CK(cudaGetLastError());
    int maxsym = 0;
    if (!d2h(&maxsym, d_max, 1)) return false;
    int A = maxsym + 1;
    if (A <= 0 || A > 257 + 1000000) {
        g_erro = "Huffman CUDA: alfabeto invalido";
        return false;
    }
    // histograma na GPU
    if (!g_pool.alocar(g_pool.counts, A, 4)) return false;
    int* d_counts = g_pool.counts.ptr<int>();
    CK(cudaMemset(d_counts, 0, (size_t)A * 4));
    k_hist<<<grade(K, TPB), TPB>>>(d_seq, K, A, d_counts);
    CK(cudaGetLastError());
    std::vector<int32_t> counts32((size_t)A, 0);
    if (!d2h(counts32.data(), d_counts, (size_t)A)) return false;
    std::vector<uint64_t> counts((size_t)A, 0);
    for (int s = 0; s < A; ++s) counts[(size_t)s] = (uint64_t)(uint32_t)counts32[(size_t)s];

    std::vector<int> lens;
    huffman_lengths(counts, A, 16, lens);
    std::vector<uint32_t> codes;
    canonical_codes(lens, A, codes);
    int maxl = 0;
    for (int s = 0; s < A; ++s)
        if (lens[(size_t)s] > maxl) maxl = lens[(size_t)s];
    int L = std::max(1, maxl);
    uint64_t n_bits = 0;
    for (int s = 0; s < A; ++s) n_bits += counts[(size_t)s] * (uint64_t)lens[(size_t)s];
    if (n_bits == 0) return false;

    hs.n_bits = n_bits;
    hs.L = (uint8_t)L;
    hs.syms.clear();
    hs.slens.clear();
    for (int s = 0; s < A; ++s) {
        if (lens[(size_t)s] > 0) {
            hs.syms.push_back(s);
            hs.slens.push_back((uint8_t)lens[(size_t)s]);
        }
    }

    if (!g_pool.alocar(g_pool.lentbl, A, 4) || !g_pool.alocar(g_pool.revtbl, A, 4) ||
        !g_pool.alocar(g_pool.leni, K, 4) || !g_pool.alocar(g_pool.offi, K, 4))
        return false;
    std::vector<int32_t> lt((size_t)A, 0);
    std::vector<uint32_t> rt((size_t)A, 0);
    for (int s = 0; s < A; ++s) {
        int l = lens[(size_t)s];
        lt[(size_t)s] = l;
        if (l > 0) rt[(size_t)s] = rev_bits(codes[(size_t)s], l);
    }
    int* d_lt = g_pool.lentbl.ptr<int>();
    int* d_rt = g_pool.revtbl.ptr<int>();
    if (!h2d(d_lt, lt.data(), (size_t)A) || !h2d(d_rt, (int*)rt.data(), (size_t)A)) return false;

    size_t nw64 = (n_bits + 31) / 32 + 2;
    if (nw64 > 0x3FFFFFFF) return false;
    int nw = (int)nw64;
    if (!g_pool.alocar(g_pool.words, (size_t)nw, 4) || !g_pool.alocar(g_pool.raw, (size_t)nw, 4))
        return false;
    uint32_t* d_words = g_pool.words.ptr<uint32_t>();
    uint32_t* d_raw = g_pool.raw.ptr<uint32_t>();
    int* leni = g_pool.leni.ptr<int>();
    int* offi = g_pool.offi.ptr<int>();
    uint32_t init_raw = (uint32_t)(n_bits + 64);
    k_init_words<<<grade(nw, TPB), TPB>>>(d_words, d_raw, nw, init_raw);
    CK(cudaGetLastError());
    k_huff_len<<<grade(K, TPB), TPB>>>(d_seq, d_lt, K, leni);
    CK(cudaGetLastError());
    size_t sb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, sb, leni, offi, K));
    void* tmp = g_pool.tmp(sb);
    if (!tmp) return false;
    CK(cub::DeviceScan::ExclusiveSum(tmp, sb, leni, offi, K));
    k_huff_pack<<<grade(K, TPB), TPB>>>(d_seq, offi, d_rt, K, d_words, d_raw);
    CK(cudaGetLastError());

    std::vector<uint32_t> words((size_t)nw, 0), raw((size_t)nw, 0);
    if (!d2h(words.data(), d_words, (size_t)nw) || !d2h(raw.data(), d_raw, (size_t)nw)) return false;
    std::vector<uint8_t> gap((size_t)nw, 32);
    uint64_t cur = ~0ull;
    for (size_t ii = (size_t)nw; ii-- > 0;) {
        uint64_t abspos = (uint64_t)ii * 32 + (uint64_t)raw[ii];
        if (abspos < cur) cur = abspos;
        uint64_t base = (uint64_t)ii * 32;
        uint64_t g = cur > base ? cur - base : 0;
        if (g > 32) g = 32;
        gap[ii] = (uint8_t)g;
    }
    hs.words = std::move(words);
    hs.gap = std::move(gap);
    return true;
}

// ---------------------------------------------------------------------------
// Host: descompressão
// ---------------------------------------------------------------------------
struct StreamPayload {
    uint64_t n_bits = 0;
    std::vector<int64_t> syms;
    std::vector<uint8_t> slens;
    std::vector<uint32_t> words;
    std::vector<uint8_t> gap;
};

bool ler_stream(Reader& r, StreamPayload& sp) {
    uint64_t n_bits = r.u64();
    (void)r.u8();  // Lh (recalculado como no decode_huff)
    uint64_t n_words = r.u64();
    uint64_t n_syms = r.u64();
    if (n_syms > (1ull << 24) || n_words > (1ull << 31)) return false;
    uint64_t minimo = n_syms * 9 + n_words * 5;
    if (minimo > r.rest()) return false;
    sp.n_bits = n_bits;
    sp.syms.resize((size_t)n_syms);
    sp.slens.resize((size_t)n_syms);
    sp.words.resize((size_t)n_words);
    sp.gap.resize((size_t)n_words);
    for (uint64_t i = 0; i < n_syms; ++i) sp.syms[(size_t)i] = r.i64();
    for (uint64_t i = 0; i < n_syms; ++i) sp.slens[(size_t)i] = r.u8();
    for (uint64_t i = 0; i < n_words; ++i) sp.words[(size_t)i] = r.u32();
    for (uint64_t i = 0; i < n_words; ++i) sp.gap[(size_t)i] = r.u8();
    return true;
}

bool decode_huff_gpu(const StreamPayload& sp, DBuf& out_buf, int& K_out) {
    K_out = 0;
    if (sp.n_bits == 0) return true;
    if (sp.n_bits > 0x7FFFFFFFull) return false;
    int n_bits = (int)sp.n_bits;
    int nw = (int)sp.words.size();
    if (nw < 2 || sp.gap.size() != sp.words.size() || sp.n_bits == 0) return false;
    int n_syms = (int)sp.syms.size();
    if (n_syms <= 0) return false;
    int maxs = 0;
    for (int i = 0; i < n_syms; ++i) {
        int64_t s = sp.syms[(size_t)i];
        if (s < 0 || s > (1 << 24)) return false;
        if ((int)s > maxs) maxs = (int)s;
    }
    std::vector<int> lens((size_t)maxs + 1, 0);
    for (int i = 0; i < n_syms; ++i) lens[(size_t)sp.syms[(size_t)i]] = (int)sp.slens[(size_t)i];
    int maxl = 0;
    for (int l : lens)
        if (l > maxl) maxl = l;
    int L = std::max(1, maxl);
    if (L > 20) return false;
    std::vector<uint32_t> codes;
    canonical_codes(lens, maxs + 1, codes);
    size_t tsize = (size_t)1 << L;
    std::vector<int32_t> tsym(tsize, 0);
    std::vector<int32_t> tlen(tsize, 0);
    for (int s = 0; s <= maxs; ++s) {
        int l = lens[(size_t)s];
        if (l <= 0) continue;
        uint32_t c = rev_bits(codes[(size_t)s], l);
        size_t step = (size_t)1 << l;
        for (size_t idx = c; idx < tsize; idx += step) {
            tlen[idx] = l;
            tsym[idx] = s;
        }
    }
    uint32_t mask = (uint32_t)(tsize - 1);

    if (!g_pool.alocar(g_pool.dec_words, (size_t)nw, 4) ||
        !g_pool.alocar(g_pool.dec_gap, (size_t)nw, 1) ||
        !g_pool.alocar(g_pool.dec_tsym, tsize, 4) ||
        !g_pool.alocar(g_pool.dec_tlen, tsize, 4) ||
        !g_pool.alocar(g_pool.inc, (size_t)nw, 4) ||
        !g_pool.alocar(g_pool.flag, (size_t)nw, 4) ||
        !g_pool.alocar(g_pool.small4, 1, 4))
        return false;
    uint32_t* d_words = g_pool.dec_words.ptr<uint32_t>();
    uint8_t* d_gap = g_pool.dec_gap.ptr<uint8_t>();
    int* d_tsym = g_pool.dec_tsym.ptr<int>();
    int* d_tlen = g_pool.dec_tlen.ptr<int>();
    int* d_counts = g_pool.inc.ptr<int>();
    int* d_starts = g_pool.flag.ptr<int>();
    int* d_erro = g_pool.small4.ptr<int>();
    if (!h2d(d_words, sp.words.data(), (size_t)nw) || !h2d(d_gap, sp.gap.data(), (size_t)nw) ||
        !h2d(d_tsym, tsym.data(), tsize) || !h2d(d_tlen, tlen.data(), tsize))
        return false;
    CK(cudaMemset(d_erro, 0, 4));
    k_huff_dec_count<<<grade(nw, TPB), TPB>>>(d_words, d_gap, d_tlen, nw, n_bits, mask, d_counts,
                                              d_erro);
    CK(cudaGetLastError());
    size_t sb = 0;
    CK(cub::DeviceScan::ExclusiveSum(nullptr, sb, d_counts, d_starts, nw));
    void* tmp = g_pool.tmp(sb);
    if (!tmp) return false;
    CK(cub::DeviceScan::ExclusiveSum(tmp, sb, d_counts, d_starts, nw));
    int erro = 0;
    if (!d2h(&erro, d_erro, 1)) return false;
    if (erro) {
        g_erro = "Huffman CUDA: codigo invalido";
        return false;
    }
    int last_start = 0, last_count = 0;
    if (!d2h(&last_start, d_starts + (nw - 1), 1) || !d2h(&last_count, d_counts + (nw - 1), 1))
        return false;
    int K = last_start + last_count;
    if (K < 0 || K > GPU_MAX_CHUNK + 1) return false;
    K_out = K;
    if (K == 0) return true;
    if (!out_buf.reservar((size_t)K * 4)) return false;
    int* d_out = out_buf.ptr<int>();
    k_huff_dec_fill<<<grade(nw, TPB), TPB>>>(d_words, d_gap, d_tsym, d_tlen, nw, n_bits, mask,
                                             d_starts, d_out, d_erro);
    CK(cudaGetLastError());
    if (!d2h(&erro, d_erro, 1)) return false;
    if (erro) {
        g_erro = "Huffman CUDA: preenchimento invalido";
        return false;
    }
    return true;
}

bool bwt_decode_gpu(const int* d_bwt, int m, int primary, int64_t offset, DBuf& out_bytes) {
    // máximo símbolo
    if (!g_pool.alocar(g_pool.small1, 1, 4)) return false;
    int* d_max = g_pool.small1.ptr<int>();
    CK(cudaMemset(d_max, 0, 4));
    k_max_reduce<<<grade(m, TPB), TPB>>>(d_bwt, m, d_max);
    CK(cudaGetLastError());
    int maxsym = 0;
    if (!d2h(&maxsym, d_max, 1)) return false;
    if (maxsym < 0 || maxsym > 1024) return false;
    int A = maxsym + 1;

    if (!g_pool.alocar(g_pool.counts, (size_t)A, 4)) return false;
    int* d_counts = g_pool.counts.ptr<int>();
    CK(cudaMemset(d_counts, 0, (size_t)A * 4));
    k_hist<<<grade(m, TPB), TPB>>>(d_bwt, m, A, d_counts);
    CK(cudaGetLastError());
    std::vector<int32_t> counts((size_t)A, 0);
    if (!d2h(counts.data(), d_counts, (size_t)A)) return false;
    std::vector<int32_t> starts((size_t)A, 0);
    int acc = 0;
    for (int s = 0; s < A; ++s) {
        starts[(size_t)s] = acc;
        acc += counts[(size_t)s];
    }
    if (acc != m) return false;

    // histogramas por tile + bases exclusivas
    int tile = BWT_TILE;
    int nb = grade(m, tile);
    if (!g_pool.alocar(g_pool.hist_mat, (size_t)A * (size_t)nb, 4) ||
        !g_pool.alocar(g_pool.rank_a, (size_t)A, 4) ||
        !g_pool.alocar(g_pool.small2, (size_t)A, 4))
        return false;
    int* hist_mat = g_pool.hist_mat.ptr<int>();
    size_t sh_hist = (size_t)A * 4;
    if (sh_hist > 48 * 1024) return false;  // A <= 1024 -> 4 KB, sempre ok
    k_lf_block_hist<<<nb, TPB, sh_hist>>>(d_bwt, m, A, tile, nb, hist_mat);
    CK(cudaGetLastError());
    k_lf_scan_blocks<<<A, 1>>>(hist_mat, nb);
    CK(cudaGetLastError());

    int* d_starts_upload = g_pool.small2.ptr<int>();
    if (!h2d(d_starts_upload, starts.data(), (size_t)A)) return false;

    int nn = m + 1;
    if (!g_pool.alocar(g_pool.dec_nxt, (size_t)nn, 4) ||
        !g_pool.alocar(g_pool.dec_dist, (size_t)nn, 4) ||
        !g_pool.alocar(g_pool.dec_nxt2, (size_t)nn, 4) ||
        !g_pool.alocar(g_pool.dec_dist2, (size_t)nn, 4))
        return false;
    int* nxt = g_pool.dec_nxt.ptr<int>();
    int* dist = g_pool.dec_dist.ptr<int>();
    int* nxt2 = g_pool.dec_nxt2.ptr<int>();
    int* dist2 = g_pool.dec_dist2.ptr<int>();

    size_t sh_lf = (size_t)A * 4;
    k_lf_build<<<nb, 1, sh_lf>>>(d_bwt, m, A, tile, nb, hist_mat, d_starts_upload, primary, nxt,
                                 dist);
    CK(cudaGetLastError());
    int rounds = 0;
    for (size_t t = (size_t)m; t > 0; t >>= 1) ++rounds;
    for (int r = 0; r < rounds; ++r) {
        k_lf_double<<<grade(nn, TPB), TPB>>>(nxt, dist, nn, nxt2, dist2);
        CK(cudaGetLastError());
        std::swap(nxt, nxt2);
        std::swap(dist, dist2);
    }
    if (!out_bytes.reservar((size_t)m)) return false;
    uint8_t* d_out = out_bytes.ptr<uint8_t>();
    int off_mod = (int)(offset & 0xFF);
    k_bwt_output<<<grade(m, TPB), TPB>>>(d_bwt, dist, m, off_mod, d_out);
    CK(cudaGetLastError());
    return true;
}

// ---------------------------------------------------------------------------
// BWT para bzip2: rotacoes ciclicas de bytes SEM sentinela (SA + origPtr).
// Usado pelo hook de blocksort.c quando GPURAR_BZIP2_GPU esta definido.
// ---------------------------------------------------------------------------
constexpr int BZ2_BWT_MIN_GPU = 256 * 1024;  // <256 KB: overhead/ganho misto; 900k (nivel 9) segue em GPU

__global__ void k_bz2_init_rank(const uint8_t* __restrict__ in, int n,
                                const int* __restrict__ map_t, int* __restrict__ rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) rank[i] = map_t[(int)in[i]];
}

__global__ void k_bz2_tie_keys(const int* __restrict__ rank, int n,
                               uint64_t* __restrict__ keys, int* __restrict__ vals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = ((uint64_t)(uint32_t)rank[i] << 32) | (uint64_t)(uint32_t)i;
    vals[i] = i;
}

bool bz2_bwt_sort_gpu(const uint8_t* blk, int n, uint32_t* sa_out) {
    if (n < BZ2_BWT_MIN_GPU) return false;
    static const bool tem_device = []() {
        int nd = 0;
        cudaError_t e = cudaGetDeviceCount(&nd);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return nd > 0;
    }();
    if (!tem_device) return false;

    int cnt[256];
    std::memset(cnt, 0, sizeof(cnt));
    for (int i = 0; i < n; ++i) ++cnt[(int)blk[i]];
    int map_t[256];
    int classes = 0;
    for (int v = 0; v < 256; ++v) {
        map_t[v] = cnt[v] ? classes++ : 0;
    }
    if (classes <= 1) {
        // Bloco constante: todas as rotacoes sao iguais; qualquer ordem vale.
        for (int i = 0; i < n; ++i) sa_out[i] = (uint32_t)i;
        return true;
    }
    if (!g_pool.alocar(g_pool.t, n, 4) || !g_pool.alocar(g_pool.rank_a, n, 4) ||
        !g_pool.alocar(g_pool.rank_b, n, 4) || !g_pool.alocar(g_pool.vals_a, n, 4) ||
        !g_pool.alocar(g_pool.vals_b, n, 4) || !g_pool.alocar(g_pool.flag, n, 4) ||
        !g_pool.alocar(g_pool.inc, n, 4) || !g_pool.alocar(g_pool.keys_a, n, 8) ||
        !g_pool.alocar(g_pool.keys_b, n, 8) || !g_pool.alocar(g_pool.small2, 256, 4) ||
        !g_pool.alocar(g_pool.in_dev, (size_t)n, 1))
        return false;

    int* d_map = g_pool.small2.ptr<int>();
    uint8_t* d_in = g_pool.in_dev.ptr<uint8_t>();
    if (!h2d(d_map, map_t, 256) || !h2d(d_in, blk, (size_t)n)) return false;

    int* rank = g_pool.rank_a.ptr<int>();
    int* rank_novo = g_pool.rank_b.ptr<int>();
    uint64_t* keys_a = g_pool.keys_a.ptr<uint64_t>();
    uint64_t* keys_b = g_pool.keys_b.ptr<uint64_t>();
    int* vals_a = g_pool.vals_a.ptr<int>();
    int* vals_b = g_pool.vals_b.ptr<int>();
    int* flag = g_pool.flag.ptr<int>();
    int* inc = g_pool.inc.ptr<int>();

    k_bz2_init_rank<<<grade(n, TPB), TPB>>>(d_in, n, d_map, rank);
    CK(cudaGetLastError());

    int k = 1;
    while (k < n && classes < n) {
        int b = bit_width_u32((uint32_t)(classes - 1));
        if (b < 1) b = 1;
        k_make_keys<<<grade(n, TPB), TPB>>>(rank, n, k, b, keys_a, vals_a);
        CK(cudaGetLastError());
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, keys_a, keys_b, vals_a, vals_b, n, 0,
                                           2 * b));
        void* tmp = g_pool.tmp(tb);
        if (!tmp) return false;
        CK(cub::DeviceRadixSort::SortPairs(tmp, tb, keys_a, keys_b, vals_a, vals_b, n, 0,
                                           2 * b));
        k_diff_keys<<<grade(n, TPB), TPB>>>(keys_b, n, flag);
        CK(cudaGetLastError());
        size_t sb = 0;
        CK(cub::DeviceScan::InclusiveSum(nullptr, sb, flag, inc, n));
        tmp = g_pool.tmp(sb);
        if (!tmp) return false;
        CK(cub::DeviceScan::InclusiveSum(tmp, sb, flag, inc, n));
        k_scatter_rank<<<grade(n, TPB), TPB>>>(vals_b, inc, n, rank_novo);
        CK(cudaGetLastError());
        int novo_classes = 0;
        CK(cudaMemcpy(&novo_classes, inc + (n - 1), 4, cudaMemcpyDeviceToHost));
        bool estavel = (novo_classes == classes);
        classes = novo_classes;
        std::swap(rank, rank_novo);
        if (estavel) break;
        k <<= 1;
    }

    int* d_sa = nullptr;
    if (classes == n) {
        if (!g_pool.alocar(g_pool.bwt, n, 4)) return false;
        d_sa = g_pool.bwt.ptr<int>();
        k_invert_rank<<<grade(n, TPB), TPB>>>(rank, n, d_sa);
        CK(cudaGetLastError());
    } else {
        // Rotacoes identicas (bloco periodico): desempata pelo indice original.
        k_bz2_tie_keys<<<grade(n, TPB), TPB>>>(rank, n, keys_a, vals_a);
        CK(cudaGetLastError());
        size_t tb = 0;
        CK(cub::DeviceRadixSort::SortPairs(nullptr, tb, keys_a, keys_b, vals_a, vals_b, n, 0,
                                           64));
        void* tmp = g_pool.tmp(tb);
        if (!tmp) return false;
        CK(cub::DeviceRadixSort::SortPairs(tmp, tb, keys_a, keys_b, vals_a, vals_b, n, 0, 64));
        d_sa = vals_b;
    }
    if (!d2h(sa_out, (const uint32_t*)d_sa, (size_t)n)) return false;
    return true;
}

}  // namespace

extern "C" int gpurar_bz2_gpu_bwt_hook(const unsigned char* block, int nblock,
                                        unsigned int* fmap) {
    if (!block || !fmap || nblock <= 0) return 0;
    try {
        if (!bz2_bwt_sort_gpu(block, nblock, fmap)) return 0;
        return 1;
    } catch (...) {
        cudaGetLastError();
        return 0;
    }
}

namespace gpurar_gpu {

bool filtro_dev(int filtro, bool reverter, const uint8_t* d_in, uint8_t* d_out, uint32_t n);
bool filtro_aplicar_chunks_dev(int filtro, const uint8_t* d_in, uint8_t* d_out, size_t n,
                               size_t chunk_size);
static bool bcj_gpu_jobs_dev(bool reverter, const uint8_t* d_in, uint8_t* d_out,
                             uint32_t n, const uint32_t* d_off, const uint32_t* d_cap,
                             int njobs, const std::vector<uint32_t>& h_off,
                             const std::vector<uint32_t>& h_cap);
static bool delta_revert_jobs_dev(const uint8_t* d_in, uint8_t* d_out, uint32_t n,
                                  const uint32_t* d_off, const uint32_t* d_cap,
                                  int njobs);

bool encode_payload_gpu(const uint8_t* ch, size_t n, int alg, std::vector<uint8_t>& out) {
    g_ultimo_gpu = false;
    if (alg != 1 && alg != 2) return false;
    if (n == 0 || n > (size_t)GPU_MAX_CHUNK) return false;
    try {
        int ni = (int)n;
        int m = ni + 1;
        cudaGetLastError();
        int* d_bwt = nullptr;
        uint64_t primary = 0;
        int64_t offset = 0;
        if (!bwt_encode_gpu(ch, ni, d_bwt, primary, offset)) return false;
        int* d_seq = d_bwt;
        if (alg == 2) {
            if (!g_pool.alocar(g_pool.seq, m, 4)) return false;
            int* d_rank = g_pool.seq.ptr<int>();
            size_t sh = (size_t)(2 * MTF_ALF) * 4;
            k_mtf_encode<<<grade(m, MTF_BLOCK_GPU), 1, sh>>>(d_bwt, m, MTF_BLOCK_GPU, d_rank);
            CK(cudaGetLastError());
            d_seq = d_rank;
        }
        int* d_vals = nullptr;
        int* d_lens = nullptr;
        int K = 0;
        if (!rle_encode_gpu(d_seq, m, d_vals, d_lens, K)) return false;
        int* d_uniq = nullptr;
        int* d_inv = nullptr;
        int U = 0;
        if (!unique_inv_gpu(d_lens, K, m, d_uniq, d_inv, U)) return false;
        std::vector<int32_t> uniq_h((size_t)U, 0);
        if (!d2h(uniq_h.data(), d_uniq, (size_t)U)) return false;
        HuffStream hv, hl;
        if (!huff_encode_gpu(d_vals, K, hv)) return false;
        if (!huff_encode_gpu(d_inv, K, hl)) return false;
        Vec vout;
        vout.u64(primary);
        vout.i64(offset);
        put_stream(vout, hv);
        put_stream(vout, hl);
        vout.u64((uint64_t)U);
        for (int i = 0; i < U; ++i) vout.i64((int64_t)uniq_h[(size_t)i]);
        out.swap(vout.b);
        g_ultimo_gpu = true;
        return true;
    } catch (...) {
        cudaGetLastError();
        return false;
    }
}

bool decode_payload_gpu(const uint8_t* p, size_t len, int alg, std::vector<uint8_t>& out) {
    g_ultimo_gpu = false;
    if (alg != 1 && alg != 2) return false;
    try {
        Reader r{p, len, 0};
        uint64_t primary = r.u64();
        int64_t offset = r.i64();
        StreamPayload s1, s2;
        if (!ler_stream(r, s1) || !ler_stream(r, s2)) return false;
        uint64_t k = r.u64();
        if (k == 0 || k > (1ull << 24) || k * 8 > r.rest()) return false;
        std::vector<int64_t> uniq64((size_t)k);
        for (uint64_t i = 0; i < k; ++i) uniq64[(size_t)i] = r.i64();
        if (r.off != r.len) return false;
        std::vector<int32_t> uniq_h((size_t)k);
        for (uint64_t i = 0; i < k; ++i) {
            int64_t v = uniq64[(size_t)i];
            if (v <= 0 || v > (1ll << 26)) return false;
            if (i > 0 && v <= uniq64[(size_t)(i - 1)]) return false;  // precisa estritamente crescente
            uniq_h[(size_t)i] = (int32_t)v;
        }
        if (primary >= (uint64_t)(GPU_MAX_CHUNK + 1)) return false;

        cudaGetLastError();
        int K1 = 0, K2 = 0;
        if (!decode_huff_gpu(s1, g_pool.t, K1)) return false;
        if (!decode_huff_gpu(s2, g_pool.rank_a, K2)) return false;
        if (K1 <= 0 || K1 != K2) return false;
        int K = K1;

        // lens[i] = uniq[inv[i]]
        if (!g_pool.alocar(g_pool.seq, K, 4) || !g_pool.alocar(g_pool.vals, K, 4) ||
            !g_pool.alocar(g_pool.uniq, (size_t)k, 4) || !g_pool.alocar(g_pool.small4, 1, 4))
            return false;
        int* lens = g_pool.seq.ptr<int>();
        int* run_starts = g_pool.vals.ptr<int>();
        int* d_uniq = g_pool.uniq.ptr<int>();
        int* d_erro = g_pool.small4.ptr<int>();
        if (!h2d(d_uniq, uniq_h.data(), (size_t)k)) return false;
        CK(cudaMemset(d_erro, 0, 4));
        k_gather_lens<<<grade(K, TPB), TPB>>>(g_pool.rank_a.ptr<int>(), K, d_uniq, (int)k, lens,
                                              d_erro);
        CK(cudaGetLastError());
        int erro = 0;
        if (!d2h(&erro, d_erro, 1)) return false;
        if (erro) return false;

        // RLE decode: inícios por ExclusiveSum(lens) + expansão por busca binária
        size_t sb = 0;
        CK(cub::DeviceScan::ExclusiveSum(nullptr, sb, lens, run_starts, K));
        void* tmp = g_pool.tmp(sb);
        if (!tmp) return false;
        CK(cub::DeviceScan::ExclusiveSum(tmp, sb, lens, run_starts, K));
        int last_start = 0, last_len = 0;
        if (!d2h(&last_start, run_starts + (K - 1), 1) || !d2h(&last_len, lens + (K - 1), 1))
            return false;
        int64_t m64 = (int64_t)last_start + (int64_t)last_len;
        if (m64 < 1 || m64 > (int64_t)GPU_MAX_CHUNK + 1) return false;
        int m = (int)m64;
        if (primary >= (uint64_t)m) return false;
        if (!g_pool.alocar(g_pool.bwt, m, 4)) return false;
        int* d_ranks = g_pool.bwt.ptr<int>();
        k_rle_expand<<<grade(m, TPB), TPB>>>(run_starts, g_pool.t.ptr<int>(), K, m, d_ranks);
        CK(cudaGetLastError());

        int* d_bwt = d_ranks;
        if (alg == 2) {
            if (!g_pool.alocar(g_pool.rank_b, m, 4)) return false;
            int* d_seq = g_pool.rank_b.ptr<int>();
            CK(cudaMemset(d_erro, 0, 4));
            size_t sh = (size_t)MTF_ALF * 4;
            k_mtf_decode<<<grade(m, MTF_BLOCK_GPU), 1, sh>>>(d_ranks, m, MTF_BLOCK_GPU, d_seq,
                                                             d_erro);
            CK(cudaGetLastError());
            if (!d2h(&erro, d_erro, 1)) return false;
            if (erro) return false;
            d_bwt = d_seq;
        }
        if (!bwt_decode_gpu(d_bwt, m, (int)primary, offset, g_pool.out_bytes)) return false;
        out.resize((size_t)(m - 1));
        if (!d2h(out.data(), g_pool.out_bytes.ptr<uint8_t>(), (size_t)(m - 1))) return false;
        g_ultimo_gpu = true;
        return true;
    } catch (...) {
        cudaGetLastError();
        return false;
    }
}

// ---------------------------------------------------------------------------
// Onda 1 GPU em lote: LZ4 (3), Snappy (4), LZF (5) e LZFX (9).
//   - compressao: matching/selecao no pipeline LZ77 CUDA (gpurar_lz77_greedy,
//     em lz77_native.cu) por chunk; a montagem do stream (tokens LZ4/Snappy/
//     LZF) e linear no host. O stream gerado e valido no formato padrao, mas
//     pode diferir do encoder CPU (nao e byte-identico ao CPU).
//   - descompressao: kernel k_decode_lz_batch com 1 thread por chunk lendo
//     corpos comprimidos e escrevendo em buffers de saida independentes
//     (lote de ate 64 chunks / 64 MiB de saida por grupo).
// Em qualquer erro/limite/device ausente, as funcoes retornam false e o core
// executa o caminho CPU normal.
// ---------------------------------------------------------------------------
inline __host__ __device__ uint16_t dev_lz_read16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline __host__ __device__ uint32_t dev_lz_read32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

// Copia direta (literais): blocos de 8 bytes via memcpy (o compilador gera
// leituras/escritas seguras para ponteiros sem alinhamento) + cauda.
inline __device__ void dev_copy_fwd(uint8_t* dst, const uint8_t* src, uint32_t len) {
    uint32_t k = 0;
    for (; k + 8 <= len; k += 8) {
        uint64_t v;
        memcpy(&v, src + k, 8);
        memcpy(dst + k, &v, 8);
    }
    for (; k < len; ++k) dst[k] = src[k];
}

// Copia de match com possivel sobreposicao. off>=8 nao sobrepoe a palavra de
// 8 bytes corrente (source termina antes de dst+k); off=1/2/4 usa padrao
// periodico em palavras de 8 bytes; demais offsets usam copia byte a byte.
inline __device__ void dev_copy_match(uint8_t* dst, uint32_t op, uint32_t off, uint32_t ml) {
    uint8_t* d = dst + op;
    const uint8_t* s = d - off;
    if (off >= 8) {
        uint32_t k = 0;
        for (; k + 8 <= ml; k += 8) {
            uint64_t v;
            memcpy(&v, s + k, 8);
            memcpy(d + k, &v, 8);
        }
        for (; k < ml; ++k) d[k] = s[k];
    } else if (off == 1) {
        uint8_t b = d[-1];
        uint64_t w = 0x0101010101010101ULL * (uint64_t)b;
        uint32_t k = 0;
        for (; k + 8 <= ml; k += 8) memcpy(d + k, &w, 8);
        for (; k < ml; ++k) d[k] = b;
    } else if (off == 2) {
        uint16_t p = (uint16_t)((uint16_t)d[-2] | ((uint16_t)d[-1] << 8));
        uint64_t w = (uint64_t)p | ((uint64_t)p << 16) | ((uint64_t)p << 32) |
                     ((uint64_t)p << 48);
        uint32_t k = 0;
        for (; k + 8 <= ml; k += 8) memcpy(d + k, &w, 8);
        for (; k < ml; ++k) d[k] = (k & 1u) ? d[-1] : d[-2];
    } else if (off == 4) {
        uint32_t p;
        memcpy(&p, d - 4, 4);
        uint64_t w = (uint64_t)p | ((uint64_t)p << 32);
        uint32_t k = 0;
        for (; k + 8 <= ml; k += 8) memcpy(d + k, &w, 8);
        for (; k < ml; ++k) d[k] = d[-4 + (int)(k & 3u)];
    } else {
        for (uint32_t k = 0; k < ml; ++k) d[k] = s[k];
    }
}

__device__ int dev_decode_lz4(const uint8_t* src, uint32_t len, uint8_t* dst, uint32_t cap) {
    uint32_t ip = 0, op = 0;
    while (ip < len) {
        uint8_t token = src[ip++];
        uint32_t lit = (uint32_t)(token >> 4);
        if (lit == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) return -1;
                s = src[ip++];
                lit += s;
            } while (s == 255);
        }
        if (lit > len - ip || lit > cap - op) return -1;
        dev_copy_fwd(dst + op, src + ip, lit);
        op += lit;
        ip += lit;
        if (ip == len) break;
        if (len - ip < 2) return -1;
        uint32_t off = (uint32_t)dev_lz_read16(src + ip);
        ip += 2;
        if (off == 0 || off > op) return -1;
        uint32_t ml = (uint32_t)(token & 15);
        if (ml == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) return -1;
                s = src[ip++];
                ml += s;
            } while (s == 255);
        }
        ml += 4;
        if (ml > cap - op) return -1;
        dev_copy_match(dst, op, off, ml);
        op += ml;
    }
    return (int)op;
}

__device__ int dev_decode_snappy(const uint8_t* src, uint32_t len, uint8_t* dst, uint32_t cap) {
    uint32_t ip = 0, op = 0;
    uint64_t declared = 0;
    int shift = 0;
    while (true) {
        if (ip >= len) return -1;
        uint8_t c = src[ip++];
        declared |= (uint64_t)(c & 0x7Fu) << shift;
        if (!(c & 0x80u)) break;
        shift += 7;
        if (shift > 63) return -1;
    }
    if (declared > cap) return -1;
    uint32_t alvo = (uint32_t)declared;
    while (ip < len) {
        uint8_t tag = src[ip++];
        uint32_t tipo = tag & 3u;
        if (tipo == 0) {
            uint32_t l = (uint32_t)(tag >> 2);
            if (l < 60) {
                ++l;
            } else {
                int nb = (int)l - 59;
                if (nb < 1 || nb > 4 || (uint32_t)nb > len - ip) return -1;
                uint64_t v = 0;
                for (int i = 0; i < nb; ++i) v |= (uint64_t)src[ip + i] << (8 * i);
                ip += (uint32_t)nb;
                if (v >= 0xFFFFFFFFull) return -1;
                l = (uint32_t)(v + 1);
            }
            if (l > len - ip || l > alvo - op) return -1;
            dev_copy_fwd(dst + op, src + ip, l);
            op += l;
            ip += l;
        } else {
            uint32_t l = 0, off = 0;
            if (tipo == 1) {
                l = (uint32_t)((tag >> 2) & 7u) + 4;
                if (ip >= len) return -1;
                off = ((uint32_t)(tag & 0xE0u) << 3) | (uint32_t)src[ip++];
            } else if (tipo == 2) {
                l = (uint32_t)(tag >> 2) + 1;
                if (len - ip < 2) return -1;
                off = (uint32_t)dev_lz_read16(src + ip);
                ip += 2;
            } else {
                l = (uint32_t)(tag >> 2) + 1;
                if (len - ip < 4) return -1;
                uint64_t o64 = (uint64_t)dev_lz_read32(src + ip);
                ip += 4;
                if (o64 > 0xFFFFFFFFull) return -1;
                off = (uint32_t)o64;
            }
            if (off == 0 || off > op || l > alvo - op) return -1;
            dev_copy_match(dst, op, off, l);
            op += l;
        }
    }
    if (op != alvo) return -1;
    return (int)op;
}

__device__ int dev_decode_lzf(const uint8_t* src, uint32_t len, uint8_t* dst, uint32_t cap) {
    uint32_t ip = 0, op = 0;
    while (ip < len) {
        uint8_t ctrl = src[ip++];
        if (ctrl < 32) {
            uint32_t cnt = (uint32_t)ctrl + 1;
            if (cnt > len - ip || cnt > cap - op) return -1;
            dev_copy_fwd(dst + op, src + ip, cnt);
            op += cnt;
            ip += cnt;
        } else {
            uint32_t lf = (uint32_t)(ctrl >> 5);
            uint32_t off = (uint32_t)(ctrl & 0x1F) << 8;
            if (lf == 7) {
                if (ip >= len) return -1;
                lf += src[ip++];
            }
            if (ip >= len) return -1;
            off += src[ip++];
            uint32_t dist = off + 1;
            uint32_t cnt = lf + 2;
            if (dist > op || cnt > cap - op) return -1;
            dev_copy_match(dst, op, dist, cnt);
            op += cnt;
        }
    }
    return (int)op;
}

__global__ void k_decode_lz_batch(const uint8_t* __restrict__ comp_all,
                                  const uint32_t* __restrict__ comp_off,
                                  const uint32_t* __restrict__ comp_len,
                                  uint8_t* __restrict__ out_all,
                                  const uint32_t* __restrict__ out_off,
                                  const uint32_t* __restrict__ out_cap, int alg,
                                  int n_jobs, int32_t* __restrict__ written) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    const uint8_t* src = comp_all + comp_off[j];
    uint8_t* dst = out_all + out_off[j];
    uint32_t len = comp_len[j];
    uint32_t cap = out_cap[j];
    int r = -1;
    if (alg == 3) r = dev_decode_lz4(src, len, dst, cap);
    else if (alg == 4) r = dev_decode_snappy(src, len, dst, cap);
    else if (alg == 5 || alg == 9) r = dev_decode_lzf(src, len, dst, cap);
    written[j] = r;
}

// ---------------------------------------------------------------------------
// Descompressao GPU paralela por posicao (Onda 1 - otimizacao):
//   1) k_parse_lz_jobs: 1 thread/job varre o stream e escreve tokens
//      (start local, len+flag match, valor = offset de match ou offset do
//      literal no corpo comprimido) em arrays globais;
//   2) k_fill_lz_parents: 1 thread por byte de saida faz busca binaria no
//      token que cobre a posicao; literais ja recebem o byte, matches
//      apontam parent[p] = p - offset;
//   3) pointer jumping (k_jump_lz) O(log N) rodadas: cada parent anda 2^r
//      passos ate o literal raiz;
//   4) k_gather_lz: out[p] = literal[parent[p]].
// Assim a copia de matches (inclusive overlapping/periodicos longos) fica
// totalmente paralela; o parser continua serial por chunk (poucos bytes).
// ---------------------------------------------------------------------------
inline __host__ __device__ int dev_lz_emit(uint32_t base, uint32_t op, uint32_t len, bool match,
                                  uint32_t val, uint32_t cap, uint32_t* desc,
                                  uint32_t* tval, uint32_t* tstart, int32_t* ntok) {
    if (len == 0) return 0;
    if ((uint32_t)*ntok >= cap) return -1;
    uint32_t k = base + (uint32_t)(*ntok);
    desc[k] = match ? (0x80000000u | len) : len;
    tval[k] = val;
    tstart[k] = op;
    ++(*ntok);
    return 0;
}

__host__ __device__ int dev_parse_lz4_tokens(const uint8_t* src, uint32_t len, uint32_t cap,
                                    uint32_t base, uint32_t* desc, uint32_t* tval,
                                    uint32_t* tstart, int32_t* ntok) {
    uint32_t ip = 0, op = 0;
    while (ip < len) {
        uint8_t token = src[ip++];
        uint32_t lit = (uint32_t)(token >> 4);
        if (lit == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) return -1;
                s = src[ip++];
                lit += s;
            } while (s == 255);
        }
        if (lit > len - ip || lit > cap - op) return -1;
        if (lit > 0) {
            if (dev_lz_emit(base, op, lit, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += lit;
            ip += lit;
        }
        if (ip == len) break;
        if (len - ip < 2) return -1;
        uint32_t off = (uint32_t)dev_lz_read16(src + ip);
        ip += 2;
        if (off == 0 || off > op) return -1;
        uint32_t ml = (uint32_t)(token & 15);
        if (ml == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) return -1;
                s = src[ip++];
                ml += s;
            } while (s == 255);
        }
        ml += 4;
        if (ml > cap - op) return -1;
        if (dev_lz_emit(base, op, ml, true, off, cap, desc, tval, tstart, ntok) != 0)
            return -1;
        op += ml;
    }
    return op == cap ? 0 : -1;
}

__host__ __device__ int dev_parse_snappy_tokens(const uint8_t* src, uint32_t len, uint32_t cap,
                                       uint32_t base, uint32_t* desc, uint32_t* tval,
                                       uint32_t* tstart, int32_t* ntok) {
    uint32_t ip = 0, op = 0;
    uint64_t declared = 0;
    int shift = 0;
    while (true) {
        if (ip >= len) return -1;
        uint8_t c = src[ip++];
        declared |= (uint64_t)(c & 0x7Fu) << shift;
        if (!(c & 0x80u)) break;
        shift += 7;
        if (shift > 63) return -1;
    }
    if (declared != (uint64_t)cap) return -1;
    while (ip < len) {
        uint8_t tag = src[ip++];
        uint32_t tipo = tag & 3u;
        if (tipo == 0) {
            uint32_t l = (uint32_t)(tag >> 2);
            if (l < 60) {
                ++l;
            } else {
                int nb = (int)l - 59;
                if (nb < 1 || nb > 4 || (uint32_t)nb > len - ip) return -1;
                uint64_t v = 0;
                for (int i = 0; i < nb; ++i) v |= (uint64_t)src[ip + i] << (8 * i);
                ip += (uint32_t)nb;
                if (v >= 0xFFFFFFFFull) return -1;
                l = (uint32_t)(v + 1);
            }
            if (l > len - ip || l > cap - op) return -1;
            if (dev_lz_emit(base, op, l, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += l;
            ip += l;
        } else {
            uint32_t l = 0, off = 0;
            if (tipo == 1) {
                l = (uint32_t)((tag >> 2) & 7u) + 4;
                if (ip >= len) return -1;
                off = ((uint32_t)(tag & 0xE0u) << 3) | (uint32_t)src[ip++];
            } else if (tipo == 2) {
                l = (uint32_t)(tag >> 2) + 1;
                if (len - ip < 2) return -1;
                off = (uint32_t)dev_lz_read16(src + ip);
                ip += 2;
            } else {
                l = (uint32_t)(tag >> 2) + 1;
                if (len - ip < 4) return -1;
                uint64_t o64 = (uint64_t)dev_lz_read32(src + ip);
                ip += 4;
                if (o64 > 0xFFFFFFFFull) return -1;
                off = (uint32_t)o64;
            }
            if (off == 0 || off > op || l > cap - op) return -1;
            if (dev_lz_emit(base, op, l, true, off, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += l;
        }
    }
    return op == cap ? 0 : -1;
}

__host__ __device__ int dev_parse_lzf_tokens(const uint8_t* src, uint32_t len, uint32_t cap,
                                    uint32_t base, uint32_t* desc, uint32_t* tval,
                                    uint32_t* tstart, int32_t* ntok) {
    uint32_t ip = 0, op = 0;
    while (ip < len) {
        uint8_t ctrl = src[ip++];
        if (ctrl < 32) {
            uint32_t cnt = (uint32_t)ctrl + 1;
            if (cnt > len - ip || cnt > cap - op) return -1;
            if (dev_lz_emit(base, op, cnt, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += cnt;
            ip += cnt;
        } else {
            uint32_t lf = (uint32_t)(ctrl >> 5);
            uint32_t off = (uint32_t)(ctrl & 0x1F) << 8;
            if (lf == 7) {
                if (ip >= len) return -1;
                lf += src[ip++];
            }
            if (ip >= len) return -1;
            off += src[ip++];
            uint32_t dist = off + 1;
            uint32_t cnt = lf + 2;
            if (dist > op || cnt > cap - op) return -1;
            if (dev_lz_emit(base, op, cnt, true, dist, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += cnt;
        }
    }
    return op == cap ? 0 : -1;
}

__host__ __device__ int dev_parse_lzvn_tokens(const uint8_t* src, uint32_t len, uint32_t cap,
                                     uint32_t base, uint32_t* desc, uint32_t* tval,
                                     uint32_t* tstart, int32_t* ntok) {
    uint32_t ip = 0, op = 0, prev_d = 0;
    while (ip < len) {
        uint8_t o = src[ip];
        if (o == 0x06u) {  // end-of-stream: 0x06 + 7 bytes de padding
            return (ip + 8 == len && op == cap) ? 0 : -1;
        }
        if (o == 0x0Eu || o == 0x16u) {  // nop
            ++ip;
            continue;
        }
        if (o >= 0xE1u && o <= 0xEFu) {  // literal curto 1..15
            uint32_t L = (uint32_t)(o & 0x0Fu);
            ++ip;
            if (L > len - ip || L > cap - op) return -1;
            if (dev_lz_emit(base, op, L, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            ip += L;
            op += L;
            continue;
        }
        if (o == 0xE0u) {  // literal longo 16..271
            if (len - ip < 2) return -1;
            uint32_t L = (uint32_t)src[ip + 1] + 16;
            ip += 2;
            if (L > len - ip || L > cap - op) return -1;
            if (dev_lz_emit(base, op, L, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            ip += L;
            op += L;
            continue;
        }
        if (o == 0xF0u) {  // match longo usando distancia anterior (16..271)
            if (len - ip < 2) return -1;
            uint32_t M = (uint32_t)src[ip + 1] + 16;
            ip += 2;
            if (prev_d == 0 || prev_d > op || M > cap - op) return -1;
            if (dev_lz_emit(base, op, M, true, prev_d, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += M;
            continue;
        }
        if (o >= 0xF1u) {  // match curto usando distancia anterior (1..15)
            uint32_t M = (uint32_t)(o & 0x0Fu);
            ++ip;
            if (prev_d == 0 || prev_d > op || M > cap - op) return -1;
            if (dev_lz_emit(base, op, M, true, prev_d, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            op += M;
            continue;
        }
        bool is_med = (o >= 0xA0u && o <= 0xBFu);
        bool is_lrg = ((o & 0x07u) == 0x07u) &&
                      (o <= 0x6Fu || (o >= 0x87u && o <= 0x9Fu) || o == 0xC7u || o == 0xCFu);
        bool is_pre = ((o & 0x07u) == 0x06u) &&
                      ((o >= 0x46u && o <= 0x6Eu) || (o >= 0x86u && o <= 0x9Eu) ||
                       o == 0xC6u || o == 0xCEu);
        bool is_udef = (o == 0x1Eu || o == 0x26u || o == 0x2Eu || o == 0x36u || o == 0x3Eu ||
                        (o >= 0x70u && o <= 0x7Fu) || (o >= 0xD0u && o <= 0xDFu));
        if (is_udef) return -1;
        uint32_t L = 0, M = 0, D = 0, opc_len = 0;
        if (is_med) {
            if (len - ip < 3) return -1;
            L = (uint32_t)((o >> 3) & 0x03u);
            M = (uint32_t)(((o & 0x07u) << 2) | (src[ip + 1] & 0x03u)) + 3;
            D = (uint32_t)(src[ip + 1] >> 2) | ((uint32_t)src[ip + 2] << 6);
            opc_len = 3;
        } else if (is_lrg) {
            if (len - ip < 3) return -1;
            L = (uint32_t)((o >> 6) & 0x03u);
            M = (uint32_t)((o >> 3) & 0x07u) + 3;
            D = (uint32_t)src[ip + 1] | ((uint32_t)src[ip + 2] << 8);
            opc_len = 3;
        } else if (is_pre) {
            L = (uint32_t)((o >> 6) & 0x03u);
            M = (uint32_t)((o >> 3) & 0x07u) + 3;
            D = prev_d;
            opc_len = 1;
        } else {  // sml_d
            if (len - ip < 2) return -1;
            L = (uint32_t)((o >> 6) & 0x03u);
            M = (uint32_t)((o >> 3) & 0x07u) + 3;
            D = (uint32_t)((o & 0x07u) << 8) | (uint32_t)src[ip + 1];
            opc_len = 2;
        }
        if (len - ip <= opc_len + L) return -1;
        ip += opc_len;
        if (L > cap - op) return -1;
        if (L > 0) {
            if (dev_lz_emit(base, op, L, false, ip, cap, desc, tval, tstart, ntok) != 0)
                return -1;
            ip += L;
            op += L;
        }
        if (D == 0 || D > op || M > cap - op) return -1;
        if (dev_lz_emit(base, op, M, true, D, cap, desc, tval, tstart, ntok) != 0)
            return -1;
        op += M;
        if (!is_pre) prev_d = D;
    }
    return -1;
}

__global__ void k_parse_lz_jobs(const uint8_t* __restrict__ comp_all,
                                const uint32_t* __restrict__ comp_off,
                                const uint32_t* __restrict__ comp_len,
                                const uint32_t* __restrict__ out_base,
                                const uint32_t* __restrict__ out_cap, int alg, int n_jobs,
                                uint32_t* __restrict__ tok_desc,
                                uint32_t* __restrict__ tok_val,
                                uint32_t* __restrict__ tok_start,
                                int32_t* __restrict__ tok_n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_jobs) return;
    uint32_t base = out_base[j];
    uint32_t cap = out_cap[j];
    const uint8_t* src = comp_all + comp_off[j];
    uint32_t len = comp_len[j];
    int32_t ntok = 0;
    int r = -1;
    if (alg == 3) r = dev_parse_lz4_tokens(src, len, cap, base, tok_desc, tok_val, tok_start, &ntok);
    else if (alg == 4) r = dev_parse_snappy_tokens(src, len, cap, base, tok_desc, tok_val, tok_start, &ntok);
    else if (alg == 5 || alg == 9) r = dev_parse_lzf_tokens(src, len, cap, base, tok_desc, tok_val, tok_start, &ntok);
    else if (alg == 25) r = dev_parse_lzvn_tokens(src, len, cap, base, tok_desc, tok_val, tok_start, &ntok);
    tok_n[j] = (r == 0 && ntok >= 0 && (uint32_t)ntok <= cap) ? ntok : -1;
}

// Indice grosso: 1 entrada por bloco de 64 bytes de saida, com o indice do
// token que cobre o inicio do bloco. Substitui a busca binaria por byte no
// k_fill_lz_parents por um salto + avanco curto entre tokens vizinhos.
// Tokenizacao no host (para poucos chunks grandes: o parser CUDA serial
// por chunk desperdica lanes do warp e domina o tempo em 1 MiB). Usa as
// mesmas funcoes dev_parse_* marcadas __host__ __device__, garantindo as
// mesmas validacoes de formato/limites.
static bool host_parse_lz_tokens(int alg, const uint8_t* src, uint32_t len, uint32_t cap,
                                 std::vector<uint32_t>& desc, std::vector<uint32_t>& val,
                                 std::vector<uint32_t>& start, uint32_t& ntok) {
    size_t cap_tok = (size_t)len + 2u;
    desc.resize(cap_tok);
    val.resize(cap_tok);
    start.resize(cap_tok);
    int32_t nt = 0;
    int r = -1;
    if (alg == 3) r = dev_parse_lz4_tokens(src, len, cap, 0u, desc.data(), val.data(),
                                           start.data(), &nt);
    else if (alg == 4) r = dev_parse_snappy_tokens(src, len, cap, 0u, desc.data(), val.data(),
                                                   start.data(), &nt);
    else if (alg == 5 || alg == 9) r = dev_parse_lzf_tokens(src, len, cap, 0u, desc.data(),
                                                           val.data(), start.data(), &nt);
    else if (alg == 25) r = dev_parse_lzvn_tokens(src, len, cap, 0u, desc.data(), val.data(),
                                                  start.data(), &nt);
    if (r != 0 || nt < 0 || (size_t)nt > cap_tok) return false;
    ntok = (uint32_t)nt;
    return true;
}

__global__ void k_build_lz_buckets(const uint32_t* __restrict__ out_base,
                                   const uint32_t* __restrict__ out_cap,
                                   const int32_t* __restrict__ tok_n,
                                   const uint32_t* __restrict__ tok_start,
                                   int n_jobs, uint32_t nbuckets,
                                   uint32_t* __restrict__ buckets) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nbuckets) return;
    uint32_t s = b << 6;
    int lo = 0, hi = n_jobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (out_base[mid] <= s) lo = mid;
        else hi = mid - 1;
    }
    int j = lo;
    uint32_t base = out_base[j];
    uint32_t local = s - base;
    int32_t nt = tok_n[j];
    if (nt <= 0 || local >= out_cap[j]) { buckets[b] = 0u; return; }
    uint32_t l = base, r = base + (uint32_t)nt;
    while (l + 1 < r) {
        uint32_t mid = l + ((r - l) >> 1);
        if (tok_start[mid] <= local) l = mid;
        else r = mid;
    }
    buckets[b] = l;
}

__global__ void k_fill_lz_parents(const uint8_t* __restrict__ comp_all,
                                  const uint32_t* __restrict__ comp_off,
                                  const uint32_t* __restrict__ out_base,
                                  const uint32_t* __restrict__ out_cap,
                                  const int32_t* __restrict__ tok_n,
                                  const uint32_t* __restrict__ tok_desc,
                                  const uint32_t* __restrict__ tok_val,
                                  const uint32_t* __restrict__ tok_start,
                                  const uint32_t* __restrict__ buckets, int n_jobs,
                                  uint32_t group_out, uint32_t* __restrict__ parent,
                                  uint8_t* __restrict__ out_init) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= group_out) return;
    // localiza o job j tal que out_base[j] <= p < out_base[j] + out_cap[j]
    int lo = 0, hi = n_jobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (out_base[mid] <= p) lo = mid;
        else hi = mid - 1;
    }
    int j = lo;
    uint32_t base = out_base[j];
    uint32_t local = p - base;
    uint32_t cap = out_cap[j];
    int32_t nt = tok_n[j];
    if (local >= cap || nt <= 0) return;
    uint32_t tok_end = base + (uint32_t)nt;
    uint32_t bucket_start = (p >> 6) << 6;
    uint32_t l = (bucket_start < base) ? base : buckets[p >> 6];
    if (l < base || l >= tok_end) return;
    while (l + 1 < tok_end && tok_start[l + 1] <= local) ++l;
    if (tok_start[l] > local) return;
    uint32_t d = tok_desc[l];
    uint32_t len = d & 0x7FFFFFFFu;
    uint32_t ts = tok_start[l];
    if (local >= ts + len) return;
    if (d & 0x80000000u) {
        parent[p] = p - tok_val[l];
    } else {
        parent[p] = p;
        out_init[p] = comp_all[comp_off[j] + tok_val[l] + (local - ts)];
    }
}

__global__ void k_jump_lz(const uint32_t* __restrict__ a, uint32_t* __restrict__ b,
                          uint32_t n, int* __restrict__ flag) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    // Raizes (literais e posicoes ja resolvidas) so copiam o proprio indice,
    // evitando 4 leituras aleatorias por rodada.
    uint32_t q = a[p];
    if (q == p) { b[p] = p; return; }
    // Quatro passos de pointer jumping por rodada (4^r): menos rodadas e
    // menos escritas que o dobramento 2x, mantendo os mesmos destinos raiz.
    uint32_t r = a[q];
    uint32_t s = a[r];
    uint32_t t = a[s];
    b[p] = t;
    if (a[t] != t) atomicOr(flag, 1);
}

__global__ void k_gather_lz(const uint32_t* __restrict__ root,
                            const uint8_t* __restrict__ init, uint8_t* __restrict__ out,
                            uint32_t n) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    out[p] = init[root[p]];
}

inline std::vector<uint8_t> codec_lzvn_body_from_matches(const uint8_t* in, size_t n,
                                                        const int32_t* starts,
                                                        const int32_t* lens,
                                                        const int32_t* dists, int64_t nm) {
    std::vector<uint8_t> out;
    out.reserve(n + (n >> 3) + 64);
    auto emit_lit = [&](size_t from, size_t count) {
        const uint8_t* p = in + from;
        size_t L = count;
        while (L > 15) {
            size_t x = L < 271 ? L : 271;
            out.push_back(0xE0);
            out.push_back((uint8_t)(x - 16));
            out.insert(out.end(), p, p + x);
            p += x;
            L -= x;
        }
        if (L > 0) {
            out.push_back((uint8_t)(0xE0 + L));
            out.insert(out.end(), p, p + L);
        }
    };
    size_t cursor = 0;
    uint32_t prev_d = 0;
    auto emit_match_rest = [&](int64_t M) {
        while (M > 15) {
            int64_t x = M < 271 ? M : 271;
            out.push_back(0xF0);
            out.push_back((uint8_t)(x - 16));
            M -= x;
        }
        if (M > 0) out.push_back((uint8_t)(0xF0 + M));
    };
    for (int64_t i = 0; i < nm; ++i) {
        int64_t s = starts ? starts[i] : -1;
        int64_t L = lens ? lens[i] : 0;
        int64_t D = dists ? dists[i] : 0;
        if (s < (int64_t)cursor || s >= (int64_t)n || L < 3 || L > (int64_t)n - s ||
            D < 1 || D > 65535 || D > s) {
            throw std::runtime_error("LZVN: matches LZ77 invalidos para o stream");
        }
        size_t run = (size_t)(s - (int64_t)cursor);
        size_t k = run < 3 ? run : 3;  // literais embutidos no opcode de match
        emit_lit(cursor, run - k);
        int64_t M = L;
        if ((uint32_t)D == prev_d) {
            if (k > 0) {
                // pre_d: LLMMM110, usando a distancia anterior (sem bytes de D).
                // A restricao de bits do formato limita M <= 10 - 2*L no opcode.
                int64_t max0 = 10 - 2 * (int64_t)k;
                int64_t m0 = M < max0 ? M : max0;
                out.push_back((uint8_t)((k << 6) | ((m0 - 3) << 3) | 6));
                out.insert(out.end(), in + (s - (int64_t)k), in + s);
                M -= m0;
            }
            emit_match_rest(M);
        } else {
            // sml_d (D<1536) ou lrg_d (D 16 bits) com L literais embutidos;
            // idem M <= 10 - 2*L no opcode combinado.
            int64_t max0 = 10 - 2 * (int64_t)k;
            int64_t m0 = M < max0 ? M : max0;
            if (D < 1536) {
                out.push_back((uint8_t)((k << 6) | ((m0 - 3) << 3) | ((D >> 8) & 0x07)));
                out.push_back((uint8_t)(D & 0xFF));
            } else {
                out.push_back((uint8_t)((k << 6) | ((m0 - 3) << 3) | 0x07));
                out.push_back((uint8_t)(D & 0xFF));
                out.push_back((uint8_t)((D >> 8) & 0xFF));
            }
            out.insert(out.end(), in + (s - (int64_t)k), in + s);
            M -= m0;
            emit_match_rest(M);
            prev_d = (uint32_t)D;
        }
        cursor = (size_t)(s + L);
    }
    emit_lit(cursor, n - cursor);
    out.push_back(0x06);  // EOS de 8 bytes
    for (int i = 0; i < 7; ++i) out.push_back(0);
    return out;
}

// ---------------------------------------------------------------------------
// LZVN (ID 25): encoder sequencial por chunk na GPU (1 thread/bloco, hash
// table uint16 em shared: 8192 buckets ate 32 KiB, 16384 acima) para chunks
// pequenos (<=64 KiB). Evita o custo por chunk do pipeline LZ77+CUB
// (sorts/scans/sincronizacoes) quando ha muitos chunks.
// O stream gerado e LZVN valido; nao e byte-identico ao vendor.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t dev_lz_hash4(const uint8_t* p, int shift) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                 ((uint32_t)p[3] << 24);
    return (v * 2654435761u) >> shift;
}

__device__ __forceinline__ uint32_t lzvn_dev_emit_lit(const uint8_t* in, uint32_t from,
                                                      uint32_t count, uint8_t* out,
                                                      uint32_t op, uint32_t cap,
                                                      bool& ok) {
    const uint8_t* p = in + from;
    uint32_t L = count;
    while (L > 15) {
        uint32_t x = L < 271 ? L : 271;
        if (op + 2 + x > cap) { ok = false; return op; }
        out[op++] = 0xE0;
        out[op++] = (uint8_t)(x - 16);
        for (uint32_t i = 0; i < x; ++i) out[op++] = p[i];
        p += x;
        L -= x;
    }
    if (L > 0) {
        if (op + 1 + L > cap) { ok = false; return op; }
        out[op++] = (uint8_t)(0xE0 + L);
        for (uint32_t i = 0; i < L; ++i) out[op++] = p[i];
    }
    return op;
}

__device__ __forceinline__ uint32_t lzvn_dev_emit_match_rest(uint8_t* out, uint32_t op,
                                                             uint32_t M, uint32_t cap,
                                                             bool& ok) {
    while (M > 15) {
        uint32_t x = M < 271 ? M : 271;
        if (op + 2 > cap) { ok = false; return op; }
        out[op++] = 0xF0;
        out[op++] = (uint8_t)(x - 16);
        M -= x;
    }
    if (M > 0) {
        if (op + 1 > cap) { ok = false; return op; }
        out[op++] = (uint8_t)(0xF0 + M);
    }
    return op;
}

// Codifica a faixa [start, total) de src (posicoes absolutas dentro do
// chunk) usando a tabela hash em shared. Para a 2a metade do split, start=n0
// e a tabela pode vir pre-preenchida com posicoes da 1a metade; distancias
// absolutas (pos-cand) continuam validas apos concatenar os streams.
__device__ bool dev_enc_lzvn_range(const uint8_t* src, uint32_t total, uint32_t start,
                                   uint16_t* tab, uint8_t* dst, uint32_t cap,
                                   int shift, uint32_t& out_len) {
    uint32_t op = 0;
    bool ok = true;
    uint32_t pos = start, lit_start = start, prev_d = 0;
    while (pos + 4 <= total) {
        uint32_t h = dev_lz_hash4(src + pos, shift);
        uint16_t cand16 = tab[h];
        tab[h] = (uint16_t)pos;
        uint32_t best_len = 0, best_dist = 0;
        if (cand16 != 0xFFFFu) {
            uint32_t cand = (uint32_t)cand16;
            if (cand < pos) {
                uint32_t dist = pos - cand;
                uint32_t lim = total - pos;
                uint32_t l = 0;
                while (l < lim && src[cand + l] == src[pos + l]) ++l;
                if (l >= 4 && dist <= 65535) {
                    best_len = l;
                    best_dist = dist;
                }
            }
        }
        if (best_len >= 4) {
            uint32_t run = pos - lit_start;
            uint32_t k = run < 3 ? run : 3;
            if (run > k) op = lzvn_dev_emit_lit(src, lit_start, run - k, dst, op, cap, ok);
            if (!ok) break;
            uint32_t M = best_len, D = best_dist;
            if (D == prev_d) {
                if (k > 0) {
                    uint32_t max0 = 10 - 2 * k;
                    uint32_t m0 = M < max0 ? M : max0;
                    if (op + 1 + k > cap) { ok = false; break; }
                    dst[op++] = (uint8_t)((k << 6) | ((m0 - 3) << 3) | 6);
                    for (uint32_t i = 0; i < k; ++i) dst[op++] = src[pos - k + i];
                    M -= m0;
                }
                op = lzvn_dev_emit_match_rest(dst, op, M, cap, ok);
            } else {
                uint32_t max0 = 10 - 2 * k;
                uint32_t m0 = M < max0 ? M : max0;
                uint32_t hdr = (k << 6) | ((m0 - 3) << 3);
                if (D < 1536) {
                    if (op + 2 + k > cap) { ok = false; break; }
                    dst[op++] = (uint8_t)(hdr | ((D >> 8) & 0x07));
                    dst[op++] = (uint8_t)(D & 0xFF);
                } else {
                    if (op + 3 + k > cap) { ok = false; break; }
                    dst[op++] = (uint8_t)(hdr | 0x07);
                    dst[op++] = (uint8_t)(D & 0xFF);
                    dst[op++] = (uint8_t)((D >> 8) & 0xFF);
                }
                for (uint32_t i = 0; i < k; ++i) dst[op++] = src[pos - k + i];
                M -= m0;
                op = lzvn_dev_emit_match_rest(dst, op, M, cap, ok);
                if (ok) prev_d = D;
            }
            if (!ok) break;
            for (uint32_t j = pos + 1; j < pos + best_len; j += 4) {
                if (j + 4 <= total) tab[dev_lz_hash4(src + j, shift)] = (uint16_t)j;
            }
            pos += best_len;
            lit_start = pos;
        } else {
            ++pos;
        }
    }
    if (ok && lit_start < total)
        op = lzvn_dev_emit_lit(src, lit_start, total - lit_start, dst, op, cap, ok);
    if (ok && op + 8 <= cap) {
        dst[op++] = 0x06;
        for (int i = 0; i < 7; ++i) dst[op++] = 0;
        out_len = op;
        return true;
    }
    out_len = op;
    return false;
}

template <int SHIFT>
__global__ void k_encode_lzvn_chunks(const uint8_t* __restrict__ in, uint32_t total,
                                     uint32_t chunk_size, uint32_t nch,
                                     uint8_t* __restrict__ out,
                                     uint32_t out_cap, uint32_t* __restrict__ lens) {
    constexpr int NB = 1 << SHIFT;
    __shared__ uint16_t tab[NB];
    for (int b = threadIdx.x; b < NB; b += blockDim.x) tab[b] = 0xFFFFu;
    __syncthreads();
    if (threadIdx.x != 0) return;
    uint32_t ci = blockIdx.x;
    if (ci >= nch) return;
    uint32_t off = ci * chunk_size;
    uint32_t n = total - off;
    if (n > chunk_size) n = chunk_size;
    const uint8_t* src = in + off;
    uint8_t* dst = out + (size_t)ci * (size_t)out_cap;
    uint32_t outlen = 0;
    bool ok = dev_enc_lzvn_range(src, n, 0, tab, dst, out_cap, 32 - SHIFT, outlen);
    lens[ci] = ok ? outlen : 0xFFFFFFFFu;
}

// LZVN 64 KiB: duas metades em warps distintos. A tabela de 4096 buckets da
// 2a metade e pre-preenchida em paralelo com as ultimas posicoes da 1a
// metade (atomicMax em uint32), permitindo matches que cruzam o meio do
// chunk. O host concatena o stream de A sem o EOS de 8 bytes + stream de B.
__global__ void k_encode_lzvn_chunks_split(const uint8_t* __restrict__ in, uint32_t total,
                                           uint32_t chunk_size, uint32_t nch,
                                           uint8_t* __restrict__ out, uint32_t half_cap,
                                           uint32_t* __restrict__ lens) {
    __shared__ uint16_t tab[2 * (4096 + 32)];
    __shared__ uint32_t dict[4096];
    for (int b = threadIdx.x; b < 2 * (4096 + 32); b += blockDim.x) tab[b] = 0xFFFFu;
    for (int b = threadIdx.x; b < 4096; b += blockDim.x) dict[b] = 0;
    __syncthreads();
    uint32_t ci = blockIdx.x;
    if (ci >= nch) return;
    uint32_t off = ci * chunk_size;
    uint32_t n = total - off;
    if (n > chunk_size) n = chunk_size;
    uint32_t n0 = (n + 1u) / 2u;
    const uint8_t* src = in + off;
    for (uint32_t p = threadIdx.x; p + 4 <= n0; p += blockDim.x) {
        uint32_t h = dev_lz_hash4(src + p, 20);
        atomicMax(&dict[h], p + 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 4096; b += blockDim.x) {
        uint32_t v = dict[b];
        tab[(4096u + 32u) + b] = v ? (uint16_t)(v - 1u) : 0xFFFFu;
    }
    __syncthreads();
    uint32_t s = (threadIdx.x == 0) ? 0u : (threadIdx.x == 32u ? 1u : 2u);
    if (s == 2u) return;
    uint8_t* abuf = out + (size_t)ci * (size_t)(2u * half_cap);
    uint8_t* bbuf = abuf + half_cap;
    uint32_t outlen = 0;
    bool ok = false;
    if (s == 0u) {
        ok = dev_enc_lzvn_range(src, n0, 0u, tab, abuf, half_cap, 20, outlen);
    } else {
        ok = dev_enc_lzvn_range(src, n, n0, tab + (4096u + 32u), bbuf, half_cap, 20, outlen);
    }
    lens[ci * 2u + s] = ok ? outlen : 0xFFFFFFFFu;
}

struct LzvnEncDev {
    uint8_t *in = nullptr, *out = nullptr, *filt = nullptr;
    uint32_t* lens = nullptr;
    size_t cap_in = 0, cap_out = 0, cap_filt = 0, cap_lens = 0;
};
static LzvnEncDev g_le;

static bool le_alloc(void** p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (*p) {
        cudaFree(*p);
        *p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(p, need) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cap = need;
    return true;
}

bool compress_lzvn_small_gpu(const uint8_t* in, size_t n, size_t chunk_size, int filtro,
                             std::vector<std::vector<uint8_t>>& bodies) {
    g_ultimo_gpu = false;
    if (!in || n == 0 || chunk_size == 0 || chunk_size > 65536 || n > 0xFFFFFFFFull)
        return false;
    size_t nch = (n + chunk_size - 1) / chunk_size;
    if (nch > 0x7FFFFFFFull) return false;
    bool split = chunk_size > 32768;
    uint32_t cap = 0, half_cap = 0, stride = 0;
    size_t out_bytes = 0, lens_bytes = 0;
    if (split) {
        size_t half = (chunk_size + 1) / 2;
        half_cap = (uint32_t)(half + (half >> 3) + 256);
        stride = half_cap * 2u;
        out_bytes = nch * (size_t)stride;
        lens_bytes = nch * 2 * sizeof(uint32_t);
    } else {
        cap = (uint32_t)(chunk_size + (chunk_size >> 3) + 256);
        out_bytes = nch * (size_t)cap;
        lens_bytes = nch * sizeof(uint32_t);
    }
    if (out_bytes > n * 4 + (1u << 20)) return false;  // chunks minusculos: usa pipeline CUB
    if (!le_alloc(reinterpret_cast<void**>(&g_le.in), g_le.cap_in, n)) return false;
    if (!le_alloc(reinterpret_cast<void**>(&g_le.out), g_le.cap_out, out_bytes)) return false;
    if (!le_alloc(reinterpret_cast<void**>(&g_le.lens), g_le.cap_lens, lens_bytes)) return false;
    if (cudaMemcpy(g_le.in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const uint8_t* src_dev = g_le.in;
    if (filtro != 0) {
        if (n > 0x7FFFFFFFull) return false;
        if (!le_alloc(reinterpret_cast<void**>(&g_le.filt), g_le.cap_filt, n)) return false;
        if (!filtro_aplicar_chunks_dev(filtro, g_le.in, g_le.filt, n, chunk_size)) return false;
        src_dev = g_le.filt;
    }
    if (split)
        k_encode_lzvn_chunks_split<<<(unsigned)nch, 256>>>(
            src_dev, (uint32_t)n, (uint32_t)chunk_size, (uint32_t)nch, g_le.out,
            half_cap, g_le.lens);
    else
        k_encode_lzvn_chunks<13><<<(unsigned)nch, 256>>>(
            src_dev, (uint32_t)n, (uint32_t)chunk_size, (uint32_t)nch, g_le.out,
            cap, g_le.lens);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (split) {
        std::vector<uint32_t> h_lens(nch * 2);
        if (cudaMemcpy(h_lens.data(), g_le.lens, lens_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < nch; ++i) {
            uint32_t l0 = h_lens[i * 2], l1 = h_lens[i * 2 + 1];
            if (l0 == 0xFFFFFFFFu || l1 == 0xFFFFFFFFu || l0 < 8 || l1 < 8 ||
                l0 > half_cap || l1 > half_cap)
                return false;
        }
        std::vector<uint8_t> h_out(out_bytes);
        if (cudaMemcpy(h_out.data(), g_le.out, out_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        bodies.assign(nch, {});
        for (size_t i = 0; i < nch; ++i) {
            const uint8_t* a = h_out.data() + i * (size_t)stride;
            const uint8_t* b = a + half_cap;
            uint32_t l0 = h_lens[i * 2], l1 = h_lens[i * 2 + 1];
            if (a[l0 - 8] != 0x06 || b[l1 - 8] != 0x06) return false;
            auto& body = bodies[i];
            body.assign(a, a + l0 - 8);
            body.insert(body.end(), b, b + l1);
        }
    } else {
        std::vector<uint32_t> h_lens(nch);
        if (cudaMemcpy(h_lens.data(), g_le.lens, lens_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < nch; ++i)
            if (h_lens[i] == 0xFFFFFFFFu || h_lens[i] > cap) return false;
        std::vector<uint8_t> h_out(out_bytes);
        if (cudaMemcpy(h_out.data(), g_le.out, out_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        bodies.assign(nch, {});
        for (size_t i = 0; i < nch; ++i) {
            bodies[i].assign(h_out.begin() + i * (size_t)cap,
                             h_out.begin() + i * (size_t)cap + (size_t)h_lens[i]);
        }
    }
    g_ultimo_gpu = true;
    return true;
}

// ---------------------------------------------------------------------------
// LZ4/Snappy/LZF (LZF/LZFX): encoder sequencial por chunk na GPU (1
// thread/bloco, hash table uint16 em shared) para chunks pequenos (<=64 KiB),
// gerando o stream completo no dispositivo (sem CUB/stream builder host).
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool dev_lz4_emit_lit(uint8_t* dst, uint32_t cap, uint32_t& op,
                                                 const uint8_t* src, uint32_t start,
                                                 uint32_t lit, bool token_hi_only) {
    uint32_t hi = lit < 15 ? lit : 15;
    if (token_hi_only) {
        if (op >= cap) return false;
        dst[op++] = (uint8_t)(hi << 4);
        if (lit >= 15) {
            uint32_t v = lit - 15;
            while (v >= 255) {
                if (op >= cap) return false;
                dst[op++] = 255;
                v -= 255;
            }
            if (op >= cap) return false;
            dst[op++] = (uint8_t)v;
        }
    }
    if ((uint64_t)op + lit > (uint64_t)cap) return false;
    for (uint32_t i = 0; i < lit; ++i) dst[op++] = src[start + i];
    return true;
}

// total = n (tamanho do chunk/stream); start = posicao inicial da faixa a
// codificar (0 para o chunk inteiro; n0 para a segunda metade no split LZ4,
// com posicoes absolutas dentro do chunk). tail_tok_off/tail_len retornam a
// posicao do token literal final e o tamanho desse literal (usados no merge).
__device__ bool dev_enc_lz4_chunk(const uint8_t* src, uint32_t n, uint16_t* tab,
                                  uint8_t* dst, uint32_t cap, uint32_t& out_len,
                                  int shift, uint32_t start = 0,
                                  uint32_t* tail_tok_off = nullptr,
                                  uint32_t* tail_len = nullptr) {
    uint32_t op = 0;
    if (n <= start) { out_len = 0; return true; }
    if (n - start < 13) {
        if (tail_tok_off) *tail_tok_off = 0;
        if (tail_len) *tail_len = n - start;
        if (!dev_lz4_emit_lit(dst, cap, op, src, start, n - start, true)) return false;
        out_len = op;
        return true;
    }
    uint32_t pos = start, anchor = start;
    while (pos + 12 <= n) {
        uint32_t h = dev_lz_hash4(src + pos, shift);
        uint16_t c16 = tab[h];
        tab[h] = (uint16_t)pos;
        uint32_t best = 0, bdist = 0;
        if (c16 != 0xFFFFu) {
            uint32_t cand = (uint32_t)c16;
            if (cand < pos) {
                uint32_t dist = pos - cand;
                if (dist <= 65535u) {
                    uint32_t maxl = n - 5u - pos;
                    uint32_t l = 0;
                    while (l < maxl && src[cand + l] == src[pos + l]) ++l;
                    if (l >= 4u) { best = l; bdist = dist; }
                }
            }
        }
        if (best >= 4u) {
            uint32_t lit = pos - anchor;
            uint32_t hi = lit < 15 ? lit : 15;
            uint32_t ml = best - 4u;
            uint32_t lo = ml < 15 ? ml : 15;
            if (op >= cap) return false;
            dst[op++] = (uint8_t)((hi << 4) | lo);
            if (lit >= 15) {
                uint32_t v = lit - 15;
                while (v >= 255) {
                    if (op >= cap) return false;
                    dst[op++] = 255;
                    v -= 255;
                }
                if (op >= cap) return false;
                dst[op++] = (uint8_t)v;
            }
            if ((uint64_t)op + lit > (uint64_t)cap) return false;
            for (uint32_t i = 0; i < lit; ++i) dst[op++] = src[anchor + i];
            if (op + 2 > cap) return false;
            dst[op++] = (uint8_t)(bdist & 255u);
            dst[op++] = (uint8_t)((bdist >> 8) & 255u);
            if (ml >= 15) {
                uint32_t v = ml - 15;
                while (v >= 255) {
                    if (op >= cap) return false;
                    dst[op++] = 255;
                    v -= 255;
                }
                if (op >= cap) return false;
                dst[op++] = (uint8_t)v;
            }
            for (uint32_t j = pos + 1; j < pos + best; j += 4) {
                if (j + 4 <= n) tab[dev_lz_hash4(src + j, shift)] = (uint16_t)j;
            }
            pos += best;
            anchor = pos;
        } else {
            ++pos;
        }
    }
    if (tail_tok_off) *tail_tok_off = op;
    if (tail_len) *tail_len = n - anchor;
    if (!dev_lz4_emit_lit(dst, cap, op, src, anchor, n - anchor, true)) return false;
    out_len = op;
    return true;
}

__device__ __forceinline__ bool dev_snappy_lit(uint8_t* dst, uint32_t cap, uint32_t& op,
                                               const uint8_t* src, uint32_t start,
                                               uint32_t len) {
    if (len == 0) return true;
    uint32_t v = len - 1u;
    if (v < 60u) {
        if (op >= cap) return false;
        dst[op++] = (uint8_t)(v << 2);
    } else {
        int nb = 1;
        while (nb < 4 && (v >> (8 * nb)) != 0) ++nb;
        if (op >= cap) return false;
        dst[op++] = (uint8_t)((59 + nb) << 2);
        for (int i = 0; i < nb; ++i) {
            if (op >= cap) return false;
            dst[op++] = (uint8_t)((v >> (8 * i)) & 255u);
        }
    }
    if ((uint64_t)op + len > (uint64_t)cap) return false;
    for (uint32_t i = 0; i < len; ++i) dst[op++] = src[start + i];
    return true;
}

__device__ bool dev_enc_snappy_chunk(const uint8_t* src, uint32_t n, uint16_t* tab,
                                     uint8_t* dst, uint32_t cap, uint32_t& out_len,
                                     bool with_header) {
    uint32_t op = 0;
    if (with_header) {
        uint32_t v = n;
        while (v >= 128u) {
            if (op >= cap) return false;
            dst[op++] = (uint8_t)((v & 127u) | 128u);
            v >>= 7;
        }
        if (op >= cap) return false;
        dst[op++] = (uint8_t)v;
    }
    if (n == 0) { out_len = op; return true; }
    uint32_t pos = 0, lit_start = 0;
    while (pos + 4 <= n) {
        uint32_t h = dev_lz_hash4(src + pos, 19);
        uint16_t c16 = tab[h];
        tab[h] = (uint16_t)pos;
        uint32_t best = 0, bdist = 0;
        if (c16 != 0xFFFFu) {
            uint32_t cand = (uint32_t)c16;
            if (cand < pos) {
                uint32_t dist = pos - cand;
                if (dist <= 65535u) {
                    uint32_t maxl = n - pos;
                    uint32_t l = 0;
                    while (l < maxl && src[cand + l] == src[pos + l]) ++l;
                    if (l >= 4u) { best = l; bdist = dist; }
                }
            }
        }
        if (best >= 4u) {
            if (!dev_snappy_lit(dst, cap, op, src, lit_start, pos - lit_start)) return false;
            uint32_t rem = best;
            while (rem > 0) {
                uint32_t chunk = rem < 64u ? rem : 64u;
                if (op + 3 > cap) return false;
                dst[op++] = (uint8_t)(((chunk - 1u) << 2) | 0x02u);
                dst[op++] = (uint8_t)(bdist & 255u);
                dst[op++] = (uint8_t)((bdist >> 8) & 255u);
                rem -= chunk;
            }
            for (uint32_t j = pos + 1; j < pos + best; j += 4) {
                if (j + 4 <= n) tab[dev_lz_hash4(src + j, 19)] = (uint16_t)j;
            }
            pos += best;
            lit_start = pos;
        } else {
            ++pos;
        }
    }
    if (!dev_snappy_lit(dst, cap, op, src, lit_start, n - lit_start)) return false;
    out_len = op;
    return true;
}

__device__ __forceinline__ bool dev_lzf_lit(uint8_t* dst, uint32_t cap, uint32_t& op,
                                            const uint8_t* src, uint32_t start,
                                            uint32_t len) {
    uint32_t cur = start, rem = len;
    while (rem > 0) {
        uint32_t c = rem < 32u ? rem : 32u;
        if (op + 1 + c > cap) return false;
        dst[op++] = (uint8_t)(c - 1u);
        for (uint32_t i = 0; i < c; ++i) dst[op++] = src[cur + i];
        cur += c;
        rem -= c;
    }
    return true;
}

__device__ bool dev_enc_lzf_chunk(const uint8_t* src, uint32_t n, uint16_t* tab,
                                  uint8_t* dst, uint32_t cap, uint32_t& out_len) {
    uint32_t op = 0;
    if (n == 0) { out_len = 0; return true; }
    uint32_t pos = 0, lit_start = 0;
    while (pos + 4 <= n) {
        uint32_t h = dev_lz_hash4(src + pos, 19);
        uint16_t c16 = tab[h];
        tab[h] = (uint16_t)pos;
        uint32_t best = 0, bdist = 0;
        if (c16 != 0xFFFFu) {
            uint32_t cand = (uint32_t)c16;
            if (cand < pos) {
                uint32_t dist = pos - cand;
                if (dist <= 8192u) {
                    uint32_t maxl = n - pos;
                    if (maxl > 264u) maxl = 264u;
                    uint32_t l = 0;
                    while (l < maxl && src[cand + l] == src[pos + l]) ++l;
                    if (l >= 3u) { best = l; bdist = dist; }
                }
            }
        }
        if (best >= 3u) {
            if (!dev_lzf_lit(dst, cap, op, src, lit_start, pos - lit_start)) return false;
            uint32_t off = bdist - 1u;
            if (best <= 8u) {
                if (op + 2 > cap) return false;
                dst[op++] = (uint8_t)(((best - 2u) << 5) | (off >> 8));
            } else {
                if (op + 3 > cap) return false;
                dst[op++] = (uint8_t)((7u << 5) | (off >> 8));
                dst[op++] = (uint8_t)(best - 9u);
            }
            dst[op++] = (uint8_t)(off & 255u);
            for (uint32_t j = pos + 1; j < pos + best; j += 4) {
                if (j + 4 <= n) tab[dev_lz_hash4(src + j, 19)] = (uint16_t)j;
            }
            pos += best;
            lit_start = pos;
        } else {
            ++pos;
        }
    }
    if (!dev_lzf_lit(dst, cap, op, src, lit_start, n - lit_start)) return false;
    out_len = op;
    return true;
}

template <int ALG, int SHIFT>
__global__ void k_encode_lz_chunks(const uint8_t* __restrict__ in, uint32_t total,
                                   uint32_t chunk_size, uint32_t nch,
                                   uint8_t* __restrict__ out, uint32_t out_cap,
                                   uint32_t* __restrict__ lens) {
    constexpr int NB = 1 << SHIFT;
    __shared__ uint16_t tab[NB];
    for (int b = threadIdx.x; b < NB; b += blockDim.x) tab[b] = 0xFFFFu;
    __syncthreads();
    if (threadIdx.x != 0) return;
    uint32_t ci = blockIdx.x;
    if (ci >= nch) return;
    uint32_t off = ci * chunk_size;
    uint32_t n = total - off;
    if (n > chunk_size) n = chunk_size;
    const uint8_t* src = in + off;
    uint8_t* dst = out + (size_t)ci * (size_t)out_cap;
    uint32_t len = 0;
    bool ok = false;
    if (ALG == 3)
        ok = dev_enc_lz4_chunk(src, n, tab, dst, out_cap, len, 32 - SHIFT);
    else if (ALG == 4)
        ok = dev_enc_snappy_chunk(src, n, tab, dst, out_cap, len, true);
    else
        ok = dev_enc_lzf_chunk(src, n, tab, dst, out_cap, len);
    lens[ci] = ok ? len : 0xFFFFFFFFu;
}

template <int ALG>
__global__ void k_encode_lz_chunks_split(const uint8_t* __restrict__ in, uint32_t total,
                                         uint32_t chunk_size, uint32_t nch,
                                         uint8_t* __restrict__ out, uint32_t stride,
                                         uint32_t half_cap, uint32_t* __restrict__ lens) {
    // Padding de 32 entradas (64 B) entre as tabelas mantem as duas metades
    // em bancos deslocados; as metades rodam em warps distintos (threads 0 e
    // 32) para nao dividir o mesmo warp e evitar divergencia SIMT.
    __shared__ uint16_t tab[2 * (8192 + 32)];
    for (int b = threadIdx.x; b < 2 * (8192 + 32); b += blockDim.x) tab[b] = 0xFFFFu;
    __syncthreads();
    uint32_t s = (threadIdx.x == 0) ? 0u : (threadIdx.x == 32u ? 1u : 2u);
    if (s == 2u) return;
    uint32_t ci = blockIdx.x;
    if (ci >= nch) return;
    uint32_t off = ci * chunk_size;
    uint32_t n = total - off;
    if (n > chunk_size) n = chunk_size;
    uint32_t n0 = (n + 1u) / 2u;
    uint32_t start = (s == 0) ? 0u : n0;
    uint32_t len = (s == 0) ? n0 : (n - n0);
    uint8_t* dst = out + (size_t)ci * (size_t)stride + (size_t)s * (size_t)half_cap;
    uint16_t* mytab = tab + s * (8192u + 32u);
    uint32_t outlen = 0;
    bool ok = false;
    if (ALG == 4)
        ok = dev_enc_snappy_chunk(in + off + start, len, mytab, dst, half_cap, outlen, false);
    else
        ok = dev_enc_lzf_chunk(in + off + start, len, mytab, dst, half_cap, outlen);
    lens[ci * 2u + s] = ok ? outlen : 0xFFFFFFFFu;
}

// LZ4 em 64 KiB: duas metades em warps distintos (thread 0 e 32). A segunda
// metade usa uma tabela de 4096 buckets pre-preenchida em paralelo com as
// ultimas posicoes da primeira metade (atomicMax em uint32) para enxergar
// matches que cruzam o meio do chunk. O host funde os dois streams LZ4
// (prefixo de A + token combinado com o primeiro token de B + resto de B).
__global__ void k_encode_lz4_chunks_split(const uint8_t* __restrict__ in, uint32_t total,
                                          uint32_t chunk_size, uint32_t nch,
                                          uint8_t* __restrict__ out, uint32_t half_cap,
                                          uint32_t* __restrict__ meta) {
    __shared__ uint16_t tab[2 * (4096 + 32)];
    __shared__ uint32_t dict[4096];
    for (int b = threadIdx.x; b < 2 * (4096 + 32); b += blockDim.x) tab[b] = 0xFFFFu;
    for (int b = threadIdx.x; b < 4096; b += blockDim.x) dict[b] = 0;
    __syncthreads();
    uint32_t ci = blockIdx.x;
    if (ci >= nch) return;
    uint32_t off = ci * chunk_size;
    uint32_t n = total - off;
    if (n > chunk_size) n = chunk_size;
    uint32_t n0 = (n + 1u) / 2u;
    const uint8_t* src = in + off;
    for (uint32_t p = threadIdx.x; p + 4 <= n0; p += blockDim.x) {
        uint32_t h = dev_lz_hash4(src + p, 20);
        atomicMax(&dict[h], p + 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 4096; b += blockDim.x) {
        uint32_t v = dict[b];
        tab[(4096u + 32u) + b] = v ? (uint16_t)(v - 1u) : 0xFFFFu;
    }
    __syncthreads();
    uint32_t s = (threadIdx.x == 0) ? 0u : (threadIdx.x == 32u ? 1u : 2u);
    if (s == 2u) return;
    uint8_t* abuf = out + (size_t)ci * (size_t)(2u * half_cap);
    uint8_t* bbuf = abuf + half_cap;
    uint32_t outlen = 0;
    bool ok = false;
    if (s == 0u) {
        uint32_t tok = 0, tlen = 0;
        ok = dev_enc_lz4_chunk(src, n0, tab, abuf, half_cap, outlen, 20, 0u, &tok, &tlen);
        meta[ci * 4 + 0] = ok ? outlen : 0xFFFFFFFFu;
        meta[ci * 4 + 1] = tok;
        meta[ci * 4 + 2] = tlen;
    } else {
        ok = dev_enc_lz4_chunk(src, n, tab + (4096u + 32u), bbuf, half_cap, outlen, 20, n0,
                               nullptr, nullptr);
        meta[ci * 4 + 3] = ok ? outlen : 0xFFFFFFFFu;
    }
}

static bool lz4_merge_split_host(const uint8_t* A, uint32_t a_len, uint32_t tail_tok,
                                 uint32_t tail_len, const uint8_t* B, uint32_t b_len,
                                 std::vector<uint8_t>& out) {
    out.clear();
    if (b_len == 0) {
        out.assign(A, A + a_len);
        return true;
    }
    if (tail_tok > a_len) return false;
    uint32_t lit_off = tail_tok + 1;
    if (tail_len >= 15) lit_off += 1u + (tail_len - 15u) / 255u;
    if ((uint64_t)lit_off + tail_len > a_len) return false;
    uint32_t ip = 0;
    uint8_t tok = B[ip++];
    uint32_t b_lit = tok >> 4;
    if (b_lit == 15) {
        uint8_t x;
        do {
            if (ip >= b_len) return false;
            x = B[ip++];
            b_lit += x;
        } while (x == 255);
    }
    uint32_t b_lit_off = ip;
    if ((uint64_t)ip + b_lit > b_len) return false;
    ip += b_lit;
    bool has_match = ip < b_len;
    uint32_t comb = tail_len + b_lit;
    uint8_t lo = has_match ? (uint8_t)(tok & 15u) : 0u;
    out.reserve((size_t)tail_tok + comb + 8 + (b_len - ip));
    out.insert(out.end(), A, A + tail_tok);
    uint32_t hi = comb < 15u ? comb : 15u;
    out.push_back((uint8_t)((hi << 4) | lo));
    if (comb >= 15u) {
        uint32_t v = comb - 15u;
        while (v >= 255u) {
            out.push_back(255);
            v -= 255u;
        }
        out.push_back((uint8_t)v);
    }
    out.insert(out.end(), A + lit_off, A + lit_off + tail_len);
    out.insert(out.end(), B + b_lit_off, B + b_lit_off + b_lit);
    if (has_match) {
        uint32_t match_pos = ip;
        if (ip + 2 > b_len) return false;
        ip += 2;
        if (lo == 15) {
            uint8_t x;
            do {
                if (ip >= b_len) return false;
                x = B[ip++];
            } while (x == 255);
        }
        out.insert(out.end(), B + match_pos, B + ip);
        out.insert(out.end(), B + ip, B + b_len);
    }
    return true;
}

bool compress_lz_small_gpu(int alg, const uint8_t* in, size_t n, size_t chunk_size, int filtro,
                           std::vector<std::vector<uint8_t>>& bodies) {
    g_ultimo_gpu = false;
    if (!(alg == 3 || alg == 4 || alg == 5 || alg == 9)) return false;
    if (!in || n == 0 || chunk_size == 0 || chunk_size > 65536 || n > 0xFFFFFFFFull)
        return false;
    size_t nch = (n + chunk_size - 1) / chunk_size;
    if (nch > 0x7FFFFFFFull) return false;
    bool lz4_split = chunk_size > 32768 && alg == 3;
    bool split = chunk_size > 32768 && alg != 3;
    uint32_t cap = 0, half_cap = 0, stride = 0;
    size_t out_bytes = 0, lens_bytes = 0;
    if (lz4_split || split) {
        size_t half = (chunk_size + 1) / 2;
        half_cap = (uint32_t)(half + (half >> 2) + 512);
        stride = half_cap * 2u;
        out_bytes = nch * (size_t)stride;
        lens_bytes = (lz4_split ? nch * 4 : nch * 2) * sizeof(uint32_t);
    } else {
        cap = (uint32_t)(chunk_size + (chunk_size >> 2) + 512);
        out_bytes = nch * (size_t)cap;
        lens_bytes = nch * sizeof(uint32_t);
    }
    if (out_bytes > n * 4 + (1u << 20)) return false;
    if (!le_alloc(reinterpret_cast<void**>(&g_le.in), g_le.cap_in, n)) return false;
    if (!le_alloc(reinterpret_cast<void**>(&g_le.out), g_le.cap_out, out_bytes)) return false;
    if (!le_alloc(reinterpret_cast<void**>(&g_le.lens), g_le.cap_lens, lens_bytes)) return false;
    if (cudaMemcpy(g_le.in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const uint8_t* src_dev = g_le.in;
    if (filtro != 0) {
        if (n > 0x7FFFFFFFull) return false;
        if (!le_alloc(reinterpret_cast<void**>(&g_le.filt), g_le.cap_filt, n)) return false;
        if (!filtro_aplicar_chunks_dev(filtro, g_le.in, g_le.filt, n, chunk_size)) return false;
        src_dev = g_le.filt;
    }
    if (lz4_split) {
        k_encode_lz4_chunks_split<<<(unsigned)nch, 256>>>(
            src_dev, (uint32_t)n, (uint32_t)chunk_size, (uint32_t)nch, g_le.out,
            half_cap, g_le.lens);
        if (cudaGetLastError() != cudaSuccess) return false;
        std::vector<uint32_t> meta(nch * 4);
        if (cudaMemcpy(meta.data(), g_le.lens, lens_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < nch; ++i) {
            if (meta[i * 4 + 0] == 0xFFFFFFFFu || meta[i * 4 + 3] == 0xFFFFFFFFu ||
                meta[i * 4 + 0] > half_cap || meta[i * 4 + 3] > half_cap)
                return false;
        }
        std::vector<uint8_t> h_out(out_bytes);
        if (cudaMemcpy(h_out.data(), g_le.out, out_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        bodies.assign(nch, {});
        for (size_t i = 0; i < nch; ++i) {
            const uint8_t* A = h_out.data() + i * (size_t)stride;
            const uint8_t* B = A + half_cap;
            if (!lz4_merge_split_host(A, meta[i * 4 + 0], meta[i * 4 + 1], meta[i * 4 + 2],
                                      B, meta[i * 4 + 3], bodies[i]))
                return false;
        }
    } else if (split) {
        if (alg == 4)
            k_encode_lz_chunks_split<4><<<(unsigned)nch, 256>>>(
                src_dev, (uint32_t)n, (uint32_t)chunk_size, (uint32_t)nch, g_le.out,
                stride, half_cap, g_le.lens);
        else
            k_encode_lz_chunks_split<5><<<(unsigned)nch, 256>>>(
                src_dev, (uint32_t)n, (uint32_t)chunk_size, (uint32_t)nch, g_le.out,
                stride, half_cap, g_le.lens);
        if (cudaGetLastError() != cudaSuccess) return false;
        std::vector<uint32_t> h_lens(nch * 2);
        if (cudaMemcpy(h_lens.data(), g_le.lens, lens_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < nch * 2; ++i)
            if (h_lens[i] == 0xFFFFFFFFu || h_lens[i] > half_cap) return false;
        std::vector<uint8_t> h_out(out_bytes);
        if (cudaMemcpy(h_out.data(), g_le.out, out_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        bodies.assign(nch, {});
        size_t pos_total = 0;
        for (size_t i = 0; i < nch; ++i) {
            size_t clen = std::min(chunk_size, n - pos_total);
            pos_total += clen;
            uint32_t l0 = h_lens[i * 2], l1 = h_lens[i * 2 + 1];
            auto& b = bodies[i];
            if (alg == 4) {
                uint32_t v = (uint32_t)clen;
                while (v >= 128u) {
                    b.push_back((uint8_t)((v & 127u) | 128u));
                    v >>= 7;
                }
                b.push_back((uint8_t)v);
            }
            const uint8_t* p0 = h_out.data() + i * (size_t)stride;
            const uint8_t* p1 = p0 + half_cap;
            b.insert(b.end(), p0, p0 + l0);
            b.insert(b.end(), p1, p1 + l1);
        }
    } else {
        if (alg == 3) {
            if (chunk_size > 32768)
                k_encode_lz_chunks<3, 14><<<(unsigned)nch, 256>>>(src_dev, (uint32_t)n,
                                                                  (uint32_t)chunk_size,
                                                                  (uint32_t)nch, g_le.out, cap,
                                                                  g_le.lens);
            else
                k_encode_lz_chunks<3, 13><<<(unsigned)nch, 256>>>(src_dev, (uint32_t)n,
                                                                  (uint32_t)chunk_size,
                                                                  (uint32_t)nch, g_le.out, cap,
                                                                  g_le.lens);
        } else if (alg == 4)
            k_encode_lz_chunks<4, 13><<<(unsigned)nch, 256>>>(src_dev, (uint32_t)n,
                                                              (uint32_t)chunk_size,
                                                              (uint32_t)nch, g_le.out, cap,
                                                              g_le.lens);
        else
            k_encode_lz_chunks<5, 13><<<(unsigned)nch, 256>>>(src_dev, (uint32_t)n,
                                                              (uint32_t)chunk_size,
                                                              (uint32_t)nch, g_le.out, cap,
                                                              g_le.lens);
        if (cudaGetLastError() != cudaSuccess) return false;
        std::vector<uint32_t> h_lens(nch);
        if (cudaMemcpy(h_lens.data(), g_le.lens, lens_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (size_t i = 0; i < nch; ++i)
            if (h_lens[i] == 0xFFFFFFFFu || h_lens[i] > cap) return false;
        std::vector<uint8_t> h_out(out_bytes);
        if (cudaMemcpy(h_out.data(), g_le.out, out_bytes,
                       cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        bodies.assign(nch, {});
        for (size_t i = 0; i < nch; ++i) {
            bodies[i].assign(h_out.begin() + i * (size_t)cap,
                             h_out.begin() + i * (size_t)cap + (size_t)h_lens[i]);
        }
    }
    g_ultimo_gpu = true;
    return true;
}

bool compress_batch_lz_gpu(int alg, const uint8_t* in, size_t n, size_t chunk_size, int nivel,
                           int filtro, std::vector<std::vector<uint8_t>>& bodies) {
    (void)nivel;  // GPU usa matching LZ77 proprio (nivel/HC nao alteram o stream GPU)
    g_ultimo_gpu = false;
    if (!(alg == 3 || alg == 4 || alg == 5 || alg == 9 || alg == 25)) return false;
    if (!in || n == 0 || chunk_size == 0) return false;
    if (n > 0xFFFFFFFFull) return false;
    if (alg == 25 && chunk_size <= 65536)
        return compress_lzvn_small_gpu(in, n, chunk_size, filtro, bodies);
    if ((alg == 3 || alg == 4 || alg == 5 || alg == 9) && chunk_size <= 65536) {
        if (compress_lz_small_gpu(alg, in, n, chunk_size, filtro, bodies)) return true;
    }
    int min_len, max_len, janela, cadeia;
    if (alg == 3 || alg == 4) {
        // max_len moderado (como o Deflate CUDA): o custo do k_cands cresce
        // com max_len*C; matches longos sao retomados nas posicoes seguintes.
        min_len = 4;
        max_len = 258;
        janela = 65535;
        cadeia = 64;
    } else if (alg == 25) {
        // LZVN: distancia ate 65535; matches menores usam opcodes nossos
        // (lrg_d + match-only), entao min_len 4 evita expandir o stream.
        min_len = 4;
        max_len = 258;
        janela = 65535;
        cadeia = 64;
    } else {
        min_len = 3;
        max_len = 264;
        janela = 8192;
        cadeia = 64;
    }
    size_t nch = (n + chunk_size - 1) / chunk_size;
    bodies.assign(nch, {});
    if (!le_alloc(reinterpret_cast<void**>(&g_le.in), g_le.cap_in, n)) return false;
    if (cudaMemcpy(g_le.in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const uint8_t* src_dev = g_le.in;
    std::vector<uint8_t> filt_host;
    const uint8_t* body_src = in;
    if (filtro != 0) {
        if (n > 0x7FFFFFFFull) return false;
        if (!le_alloc(reinterpret_cast<void**>(&g_le.filt), g_le.cap_filt, n)) return false;
        if (!filtro_aplicar_chunks_dev(filtro, g_le.in, g_le.filt, n, chunk_size)) return false;
        src_dev = g_le.filt;
        filt_host.resize(n);
        if (cudaMemcpy(filt_host.data(), g_le.filt, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        body_src = filt_host.data();
    }
    std::vector<int32_t> starts, lens, dists;
    size_t cap_vet = 0;
    cudaGetLastError();
    for (size_t ci = 0; ci < nch; ++ci) {
        size_t off = ci * chunk_size;
        size_t len = std::min(chunk_size, n - off);
        if (len == 0) continue;
        if (len > 0xFFFFFFFFull) return false;
        // Reusa os buffers entre chunks sem zerar: gpurar_lz77_greedy escreve
        // apenas as nm entradas validas que o conversor le.
        if (len > cap_vet) {
            starts.resize(len);
            lens.resize(len);
            dists.resize(len);
            cap_vet = len;
        }
        int64_t nm = 0;
        int rc = gpurar_lz77_greedy_dev(src_dev + off, (uint32_t)len, min_len, max_len,
                                        janela, cadeia, 0, 0, 0, starts.data(), lens.data(),
                                        dists.data(), &nm);
        if (rc != 0) return false;
        if (nm < 0 || (uint64_t)nm > (uint64_t)len) return false;
        if (alg == 3)
            bodies[ci] = codec_lz4_body_from_matches(body_src + off, len, starts.data(),
                                                     lens.data(), dists.data(), nm);
        else if (alg == 4)
            bodies[ci] = codec_snappy_body_from_matches(body_src + off, len, starts.data(),
                                                        lens.data(), dists.data(), nm);
        else if (alg == 25)
            bodies[ci] = codec_lzvn_body_from_matches(body_src + off, len, starts.data(),
                                                      lens.data(), dists.data(), nm);
        else
            bodies[ci] = codec_lzf_body_from_matches(body_src + off, len, starts.data(),
                                                     lens.data(), dists.data(), nm);
    }
    g_ultimo_gpu = true;
    return true;
}

// Reversao do filtro shuffle4 no dispositivo para todos os jobs do lote em
// um unico launch (blocos globais mapeados por prefixo de blocos por job).
__global__ void k_filtro_shuffle4_dec_jobs(const uint8_t* __restrict__ in,
                                           uint8_t* __restrict__ out,
                                           const uint32_t* __restrict__ off,
                                           const uint32_t* __restrict__ cap,
                                           const uint32_t* __restrict__ bpref,
                                           int njobs) {
    uint32_t bi = blockIdx.x;
    int lo = 0, hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (bpref[mid] <= bi) lo = mid;
        else hi = mid - 1;
    }
    int j = lo;
    uint32_t local_b = bi - bpref[j];
    uint32_t len = cap[j];
    uint32_t q = len >> 2;
    uint32_t r = len & 3u;
    const uint8_t* jin = in + off[j];
    uint8_t* jout = out + off[j];
    uint32_t g0 = local_b * 256u;
    if (g0 < q) {
        __shared__ uint8_t sm[4 * 256];
        uint32_t rem = q - g0;
        if (rem > 256u) rem = 256u;
        for (uint32_t lane = 0; lane < 4u; ++lane)
            for (uint32_t tt = threadIdx.x; tt < rem; tt += blockDim.x)
                sm[lane * 256u + tt] = jin[(size_t)lane * q + g0 + tt];
        __syncthreads();
        uint32_t total = rem * 4u;
        for (uint32_t o = threadIdx.x; o < total; o += blockDim.x) {
            uint32_t g = o >> 2, lane = o & 3u;
            jout[(size_t)(g0 + g) * 4u + lane] = sm[lane * 256u + g];
        }
    }
    if (local_b == 0u && r > 0u) {
        for (uint32_t tt = threadIdx.x; tt < r; tt += blockDim.x)
            jout[(size_t)4u * q + tt] = jin[(size_t)4u * q + tt];
    }
}

struct LzDecompDev {
    uint8_t *comp = nullptr, *out = nullptr, *init = nullptr;
    uint32_t* pool = nullptr;
    int* flag = nullptr;
    size_t cap_comp = 0, cap_out = 0, cap_init = 0, cap_pool = 0;
};
static LzDecompDev g_dd;

static bool dd_alloc(void** p, size_t& cap, size_t need) {
    if (*p && need <= cap) return true;
    if (*p) {
        cudaFree(*p);
        *p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(p, need) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cap = need;
    return true;
}

bool decompress_batch_lz_gpu(int alg, const std::vector<const uint8_t*>& bodies,
                             const std::vector<size_t>& lens,
                             const std::vector<uint64_t>& expected,
                             const std::vector<int>& filtros,
                             std::vector<std::vector<uint8_t>>& outs) {
    g_ultimo_gpu = false;
    if (!(alg == 3 || alg == 4 || alg == 5 || alg == 9 || alg == 25)) return false;
    if (bodies.size() != lens.size() || bodies.size() != expected.size()) return false;
    if (filtros.size() != bodies.size()) return false;
    outs.clear();
    outs.resize(bodies.size());
    std::vector<size_t> pending;
    for (size_t i = 0; i < bodies.size(); ++i) {
        if (expected[i] == 0) {
            if (lens[i] != 0) return false;
            continue;
        }
        if (expected[i] > 0xFFFFFFFFull || lens[i] > 0xFFFFFFFFull) return false;
        if (lens[i] && !bodies[i]) return false;
        pending.push_back(i);
    }
    if (pending.empty()) return true;
    const uint64_t LIMITE = 16ull << 20;  // 16 MiB por grupo (buffers de parent/tokens)
    size_t idx = 0;
    bool algum_gpu = false;
    while (idx < pending.size()) {
        std::vector<size_t> group;
        uint64_t group_out = 0, group_comp = 0;
        while (idx < pending.size()) {
            size_t j = pending[idx];
            uint64_t out_try = group_out + expected[j];
            uint64_t comp_try = group_comp + lens[j];
            if (!group.empty() && (group.size() >= 256 || out_try > LIMITE || comp_try > LIMITE))
                break;
            if (out_try > LIMITE || comp_try > LIMITE) break;
            group.push_back(j);
            group_out = out_try;
            group_comp = comp_try;
            ++idx;
        }
        if (group.empty()) return false;
        int n = (int)group.size();
        uint32_t go = (uint32_t)group_out;
        std::vector<uint32_t> h_coff((size_t)n), h_clen((size_t)n), h_ooff((size_t)n),
            h_ocap((size_t)n);
        std::vector<uint8_t> h_comp((size_t)group_comp);
        uint64_t coff = 0, ooff = 0;
        uint32_t max_cap = 0;
        for (int k = 0; k < n; ++k) {
            size_t j = group[(size_t)k];
            h_coff[(size_t)k] = (uint32_t)coff;
            h_clen[(size_t)k] = (uint32_t)lens[j];
            if (lens[j] && bodies[j]) std::memcpy(h_comp.data() + coff, bodies[j], lens[j]);
            coff += lens[j];
            h_ooff[(size_t)k] = (uint32_t)ooff;
            h_ocap[(size_t)k] = (uint32_t)expected[j];
            if (h_ocap[(size_t)k] > max_cap) max_cap = h_ocap[(size_t)k];
            ooff += expected[j];
        }
        std::unique_ptr<uint8_t[]> h_out(new uint8_t[(size_t)group_out ? (size_t)group_out : 1]);
        bool direct_out = (n <= 16);
        std::vector<int32_t> h_tok_n((size_t)n, -1);
        bool ok = true;
        size_t comp_alloc = group_comp ? (size_t)group_comp : 1;
        size_t out_alloc = group_out ? (size_t)group_out : 1;
        size_t n32 = (size_t)go;
        // Buffers persistentes entre grupos/chamadas: evita dezenas de
        // cudaMalloc/cudaFree por lote (so cresce quando necessario).
        if (!dd_alloc(reinterpret_cast<void**>(&g_dd.comp), g_dd.cap_comp, comp_alloc))
            ok = false;
        if (ok && !dd_alloc(reinterpret_cast<void**>(&g_dd.out), g_dd.cap_out, out_alloc))
            ok = false;
        if (ok && !dd_alloc(reinterpret_cast<void**>(&g_dd.init), g_dd.cap_init, out_alloc))
            ok = false;
        size_t nbuckets = (n32 + 63u) / 64u + 1u;
        size_t need_pool =
            (5 * n32 + 5 * (size_t)n + nbuckets + (size_t)(n + 1)) * sizeof(uint32_t);
        if (ok && !dd_alloc(reinterpret_cast<void**>(&g_dd.pool), g_dd.cap_pool, need_pool))
            ok = false;
        if (ok && !g_dd.flag) {
            if (cudaMalloc(reinterpret_cast<void**>(&g_dd.flag), sizeof(int)) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
            }
        }
        uint8_t* d_comp = g_dd.comp;
        uint8_t* d_out = g_dd.out;
        uint8_t* d_init = g_dd.init;
        uint32_t* pool = g_dd.pool;
        uint32_t* d_parentA = pool;
        uint32_t* d_parentB = pool + n32;
        uint32_t* d_tok_desc = pool + 2 * n32;
        uint32_t* d_tok_val = pool + 3 * n32;
        uint32_t* d_tok_start = pool + 4 * n32;
        uint32_t* base = pool + 5 * n32;
        uint32_t* d_coff = base;
        uint32_t* d_clen = base + (size_t)n;
        uint32_t* d_ooff = base + 2 * (size_t)n;
        uint32_t* d_ocap = base + 3 * (size_t)n;
        int32_t* d_tok_n = reinterpret_cast<int32_t*>(base + 4 * (size_t)n);
        uint32_t* d_buckets = pool + 5 * n32 + 5 * (size_t)n;
        uint32_t* d_bpref = d_buckets + nbuckets;
        int* d_jump_flag = g_dd.flag;
        if (ok && cudaMemcpy(d_comp, h_comp.data(), comp_alloc,
                             cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        if (ok && cudaMemcpy(d_coff, h_coff.data(), sizeof(uint32_t) * (size_t)n,
                             cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        if (ok && cudaMemcpy(d_clen, h_clen.data(), sizeof(uint32_t) * (size_t)n,
                             cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        if (ok && cudaMemcpy(d_ooff, h_ooff.data(), sizeof(uint32_t) * (size_t)n,
                             cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        if (ok && cudaMemcpy(d_ocap, h_ocap.data(), sizeof(uint32_t) * (size_t)n,
                             cudaMemcpyHostToDevice) != cudaSuccess)
            ok = false;
        std::vector<std::vector<uint32_t>> tok_desc_h, tok_val_h, tok_start_h;
        bool parse_cpu = (n <= 32);
        if (ok && parse_cpu) {
            tok_desc_h.resize((size_t)n);
            tok_val_h.resize((size_t)n);
            tok_start_h.resize((size_t)n);
            std::vector<uint8_t> errs((size_t)n, 0);
            auto trabalho = [&](int k) {
                size_t j = group[(size_t)k];
                uint32_t nt = 0;
                if (!host_parse_lz_tokens(alg, h_comp.data() + h_coff[(size_t)k],
                                          h_clen[(size_t)k], h_ocap[(size_t)k],
                                          tok_desc_h[(size_t)k], tok_val_h[(size_t)k],
                                          tok_start_h[(size_t)k], nt)) {
                    errs[(size_t)k] = 1;
                    return;
                }
                if (nt > (uint32_t)0x7FFFFFFF) { errs[(size_t)k] = 1; return; }
                h_tok_n[(size_t)k] = (int32_t)nt;
                (void)j;
            };
            int nthr = n < 8 ? n : 8;
            if (nthr <= 1) {
                trabalho(0);
            } else {
                std::vector<std::thread> th;
                th.reserve((size_t)nthr);
                for (int tt = 0; tt < nthr; ++tt)
                    th.emplace_back([&, tt] {
                        for (int k = tt; k < n; k += nthr) trabalho(k);
                    });
                for (auto& x : th) x.join();
            }
            for (int k = 0; k < n; ++k)
                if (errs[(size_t)k]) { ok = false; break; }
            if (ok) {
                for (int k = 0; k < n && ok; ++k) {
                    uint32_t base = h_ooff[(size_t)k];
                    size_t ntok = (size_t)h_tok_n[(size_t)k];
                    if (ntok == 0) continue;
                    size_t bytes = ntok * sizeof(uint32_t);
                    if (cudaMemcpyAsync(d_tok_desc + base, tok_desc_h[(size_t)k].data(), bytes,
                                        cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpyAsync(d_tok_val + base, tok_val_h[(size_t)k].data(), bytes,
                                        cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpyAsync(d_tok_start + base, tok_start_h[(size_t)k].data(), bytes,
                                        cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaGetLastError();
                        ok = false;
                    }
                }
                if (ok && cudaMemcpyAsync(d_tok_n, h_tok_n.data(),
                                          sizeof(int32_t) * (size_t)n,
                                          cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
        } else if (ok) {
            int tp = 64;
            int bp = (n + tp - 1) / tp;
            k_parse_lz_jobs<<<bp, tp>>>(d_comp, d_coff, d_clen, d_ooff, d_ocap, alg, n,
                                        d_tok_desc, d_tok_val, d_tok_start, d_tok_n);
            if (cudaGetLastError() != cudaSuccess) ok = false;
        }
        if (ok && !parse_cpu &&
            cudaMemcpy(h_tok_n.data(), d_tok_n, sizeof(int32_t) * (size_t)n,
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            ok = false;
        if (ok) {
            for (int k = 0; k < n; ++k)
                if (h_tok_n[(size_t)k] < 0) ok = false;
        }
        uint8_t* d_res = d_out;
        if (ok) {
            uint32_t bblocks = (uint32_t)((nbuckets + 255u) / 256u);
            k_build_lz_buckets<<<bblocks, 256>>>(d_ooff, d_ocap, d_tok_n, d_tok_start,
                                                 n, (uint32_t)nbuckets, d_buckets);
            if (cudaGetLastError() != cudaSuccess) ok = false;
        }
        if (ok) {
            int t = 256;
            int blocks = (int)((go + (uint32_t)t - 1) / (uint32_t)t);
            k_fill_lz_parents<<<blocks, t>>>(d_comp, d_coff, d_ooff, d_ocap, d_tok_n,
                                             d_tok_desc, d_tok_val, d_tok_start, d_buckets,
                                             n, go, d_parentA, d_init);
            if (cudaGetLastError() != cudaSuccess) ok = false;
            int rounds = 0;
            uint64_t pw = 1;
            while (pw < (uint64_t)max_cap) {
                pw <<= 1;
                ++rounds;
            }
            uint32_t* cur = d_parentA;
            uint32_t* nxt = d_parentB;
            // Parada adaptativa: flag=0 quando todos os parents ja sao raizes
            // (cur[p] fixo), economizando rodadas em streams com cadeias curtas.
            for (int r = 0; ok && r < rounds; ++r) {
                if (cudaMemset(d_jump_flag, 0, sizeof(int)) != cudaSuccess) {
                    ok = false;
                    break;
                }
                k_jump_lz<<<blocks, t>>>(cur, nxt, go, d_jump_flag);
                if (cudaGetLastError() != cudaSuccess) {
                    ok = false;
                    break;
                }
                int flag = 1;
                if (cudaMemcpy(&flag, d_jump_flag, sizeof(int),
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    ok = false;
                    break;
                }
                uint32_t* sw = cur;
                cur = nxt;
                nxt = sw;
                if (flag == 0) break;
            }
            if (ok) {
                k_gather_lz<<<blocks, t>>>(cur, d_init, d_out, go);
                if (cudaGetLastError() != cudaSuccess) ok = false;
            }
            // Filtro reverso no dispositivo (d_init vira o buffer de saida final
            // quando ha algum job filtrado; evita H2D/D2H extra do filtro).
            if (ok) {
                int f_uni = filtros[group[0]];
                bool uniforme = true;
                for (int k = 1; k < n; ++k)
                    if (filtros[group[(size_t)k]] != f_uni) { uniforme = false; break; }
                if (uniforme && f_uni == 1) {
                    if (!delta_revert_jobs_dev(d_out, d_init, go, d_ooff, d_ocap, n))
                        ok = false;
                    else
                        d_res = d_init;
                } else if (uniforme && f_uni == 2) {
                    std::vector<uint32_t> h_off((size_t)n), h_cap((size_t)n);
                    for (int k = 0; k < n; ++k) {
                        h_off[(size_t)k] = (uint32_t)h_ooff[(size_t)k];
                        h_cap[(size_t)k] = h_ocap[(size_t)k];
                    }
                    if (!bcj_gpu_jobs_dev(true, d_out, d_init, go, d_ooff, d_ocap, n,
                                          h_off, h_cap))
                        ok = false;
                    else
                        d_res = d_init;
                } else if (uniforme && f_uni == 3) {
                    std::vector<uint32_t> h_bpref((size_t)n + 1, 0);
                    for (int k = 0; k < n; ++k) {
                        uint32_t qj = h_ocap[(size_t)k] >> 2;
                        uint32_t bc = (qj + 255u) / 256u;
                        if (bc == 0u) bc = 1u;
                        h_bpref[(size_t)k + 1] = h_bpref[(size_t)k] + bc;
                    }
                    if (cudaMemcpy(d_bpref, h_bpref.data(), sizeof(uint32_t) * ((size_t)n + 1),
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        ok = false;
                    } else {
                        k_filtro_shuffle4_dec_jobs<<<h_bpref[(size_t)n], 256>>>(
                            d_out, d_init, d_ooff, d_ocap, d_bpref, n);
                        if (cudaGetLastError() != cudaSuccess) ok = false;
                        else d_res = d_init;
                    }
                } else {
                    bool algum_f = false;
                    for (int k = 0; k < n; ++k)
                        if (filtros[group[(size_t)k]] != 0) { algum_f = true; break; }
                    if (algum_f) {
                        for (int k = 0; k < n && ok; ++k) {
                            size_t j = group[(size_t)k];
                            int f = filtros[j];
                            size_t off = (size_t)h_ooff[(size_t)k];
                            uint32_t len = h_ocap[(size_t)k];
                            if (len == 0) continue;
                            if (f == 0) {
                                if (cudaMemcpyAsync(d_init + off, d_out + off, len,
                                                    cudaMemcpyDeviceToDevice) != cudaSuccess) {
                                    cudaGetLastError();
                                    ok = false;
                                }
                            } else {
                                if (f != 1 && f != 2 && f != 3) { ok = false; break; }
                                if (!filtro_dev(f, true, d_out + off, d_init + off, len)) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        d_res = d_init;
                    }
                }
            }
        }
        if (ok && direct_out) {
            for (int k = 0; k < n && ok; ++k) {
                size_t j = group[(size_t)k];
                uint32_t len = h_ocap[(size_t)k];
                outs[j].resize((size_t)len);
                if (len && cudaMemcpy(outs[j].data(), d_res + h_ooff[(size_t)k], (size_t)len,
                                      cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaGetLastError();
                    ok = false;
                }
            }
        } else if (ok && cudaMemcpy(h_out.get(), d_res, (size_t)group_out,
                                    cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
        }
        if (!ok) return false;
        if (!direct_out) {
            for (int k = 0; k < n; ++k) {
                size_t j = group[(size_t)k];
                outs[j].assign(h_out.get() + h_ooff[(size_t)k],
                               h_out.get() + h_ooff[(size_t)k] + (size_t)h_ocap[(size_t)k]);
            }
        }
        algum_gpu = true;
    }
    g_ultimo_gpu = algum_gpu;
    return true;
}
// ---------------------------------------------------------------------------
// Filtros reversiveis e checksums em CUDA (delta/BCJ/shuffle4, CRC32/CRC64)
// ---------------------------------------------------------------------------
__global__ void k_filtro_delta_enc(const uint8_t* __restrict__ in,
                                   uint8_t* __restrict__ out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (i == 0) ? in[0] : (uint8_t)(in[i] - in[i - 1]);
}

__global__ void k_filtro_delta_enc_chunks(const uint8_t* __restrict__ in,
                                          uint8_t* __restrict__ out, uint32_t n,
                                          uint32_t chunk_size) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t base = (i / chunk_size) * chunk_size;
    out[i] = (i == base) ? in[i] : (uint8_t)(in[i] - in[i - 1]);
}

__global__ void k_filtro_shuffle4_enc(const uint8_t* __restrict__ in,
                                      uint8_t* __restrict__ out, uint32_t q) {
    __shared__ uint8_t sm[256 * 5];
    uint32_t g0 = blockIdx.x * 256u;
    if (g0 >= q) return;
    uint32_t rem = q - g0;
    if (rem > 256u) rem = 256u;
    for (uint32_t k = threadIdx.x; k < rem * 4u; k += blockDim.x) {
        uint32_t g = k >> 2, lane = k & 3u;
        sm[g * 5u + lane] = in[(size_t)(g0 + g) * 4u + lane];
    }
    __syncthreads();
    uint32_t tid = threadIdx.x;
    if (tid < rem) {
        for (uint32_t lane = 0; lane < 4u; ++lane)
            out[(size_t)lane * q + g0 + tid] = sm[tid * 5u + lane];
    }
}

__global__ void k_filtro_shuffle4_dec(const uint8_t* __restrict__ in,
                                      uint8_t* __restrict__ out, uint32_t q) {
    __shared__ uint8_t sm[4 * 256];
    uint32_t g0 = blockIdx.x * 256u;
    if (g0 >= q) return;
    uint32_t rem = q - g0;
    if (rem > 256u) rem = 256u;
    for (uint32_t lane = 0; lane < 4u; ++lane)
        for (uint32_t t = threadIdx.x; t < rem; t += blockDim.x)
            sm[lane * 256u + t] = in[(size_t)lane * q + g0 + t];
    __syncthreads();
    uint32_t total = rem * 4u;
    for (uint32_t o = threadIdx.x; o < total; o += blockDim.x) {
        uint32_t g = o >> 2, lane = o & 3u;
        out[(size_t)(g0 + g) * 4u + lane] = sm[lane * 256u + g];
    }
}

__device__ __forceinline__ bool dev_bcj_cand(const uint8_t* in, uint32_t n,
                                             uint32_t chunk_size, uint32_t i) {
    if ((uint64_t)i + 5ull > (uint64_t)n) return false;
    uint64_t chunk_end = (uint64_t)n;
    if (chunk_size > 0u && (uint64_t)chunk_size < (uint64_t)n) {
        uint32_t ci = i / chunk_size;
        uint64_t ce = (uint64_t)(ci + 1u) * (uint64_t)chunk_size;
        if (ce < chunk_end) chunk_end = ce;
    }
    if ((uint64_t)i + 5ull > chunk_end) return false;
    return in[i] == 0xE8u || in[i] == 0xE9u;
}

__global__ void k_bcj_count(const uint8_t* __restrict__ in, uint32_t n,
                            uint32_t chunk_size, uint32_t* __restrict__ counts) {
    uint32_t tid = threadIdx.x;
    uint32_t b = blockIdx.x;
    uint32_t i = b * 256u + tid;
    bool cand = dev_bcj_cand(in, n, chunk_size, i);
    unsigned mask = __ballot_sync(0xFFFFFFFFu, cand);
    __shared__ uint32_t wc[8];
    if ((tid & 31u) == 0) wc[tid >> 5] = (uint32_t)__popc(mask);
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int k = 0; k < 8; ++k) s += wc[k];
        counts[b] = s;
    }
}

__global__ void k_bcj_scatter(const uint8_t* __restrict__ in, uint32_t n,
                              uint32_t chunk_size,
                              const uint32_t* __restrict__ incl_offsets,
                              uint32_t* __restrict__ cand_pos) {
    uint32_t tid = threadIdx.x;
    uint32_t b = blockIdx.x;
    uint32_t i = b * 256u + tid;
    bool cand = dev_bcj_cand(in, n, chunk_size, i);
    unsigned mask = __ballot_sync(0xFFFFFFFFu, cand);
    uint32_t lane = tid & 31u, warp = tid >> 5;
    __shared__ uint32_t wc[8], wp[8];
    if (lane == 0) wc[warp] = (uint32_t)__popc(mask);
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int k = 0; k < 8; ++k) { wp[k] = s; s += wc[k]; }
    }
    __syncthreads();
    if (cand) {
        uint32_t base = (b == 0) ? 0u : incl_offsets[b - 1];
        uint32_t rank = wp[warp] + (uint32_t)__popc(mask & ((1u << lane) - 1u));
        cand_pos[base + rank] = i;
    }
}

__global__ void k_bcj_apply(const uint8_t* __restrict__ in, uint8_t* __restrict__ out,
                            const uint32_t* __restrict__ pos, uint32_t cnt, int reverter,
                            uint32_t n, uint32_t chunk_size) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt) return;
    uint32_t i = pos[idx];
    uint32_t chunk_start = 0u;
    if (chunk_size > 0u && chunk_size < n)
        chunk_start = (i / chunk_size) * chunk_size;
    uint32_t li = i - chunk_start;
    uint32_t rel = (uint32_t)in[i + 1] | ((uint32_t)in[i + 2] << 8) |
                   ((uint32_t)in[i + 3] << 16) | ((uint32_t)in[i + 4] << 24);
    uint32_t val = reverter ? (rel - (li + 5u)) : (rel + (li + 5u));
    out[i + 1] = (uint8_t)val;
    out[i + 2] = (uint8_t)(val >> 8);
    out[i + 3] = (uint8_t)(val >> 16);
    out[i + 4] = (uint8_t)(val >> 24);
}

__global__ void k_crc32_segments(const uint8_t* __restrict__ data, uint32_t nseg,
                                 uint32_t* __restrict__ crcs) {
    __shared__ uint32_t tab[256];
    uint32_t tid = threadIdx.x;
    if (tid < 256u) {
        uint32_t c = tid;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        tab[tid] = c;
    }
    __syncthreads();
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    if (idx >= nseg) return;
    uint64_t start = (uint64_t)idx * 512ull;
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < 512u; ++i)
        c = tab[(c ^ data[start + i]) & 0xFFu] ^ (c >> 8);
    crcs[idx] = c ^ 0xFFFFFFFFu;
}

__device__ __forceinline__ void dev_job_span(const uint32_t* __restrict__ off,
                                             const uint32_t* __restrict__ cap, int njobs,
                                             uint32_t i, uint32_t& st, uint32_t& en) {
    int lo = 0, hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= i) lo = mid;
        else hi = mid - 1;
    }
    st = off[lo];
    en = st + cap[lo];
}

__global__ void k_bcj_count_layout(const uint8_t* __restrict__ in, uint32_t n,
                                   const uint32_t* __restrict__ off,
                                   const uint32_t* __restrict__ cap, int njobs,
                                   uint32_t* __restrict__ counts) {
    uint32_t tid = threadIdx.x;
    uint32_t b = blockIdx.x;
    uint32_t i = b * 256u + tid;
    bool cand = false;
    if (i < n) {
        uint32_t st, en;
        dev_job_span(off, cap, njobs, i, st, en);
        if ((uint64_t)i + 5ull <= (uint64_t)en &&
            (in[i] == 0xE8u || in[i] == 0xE9u))
            cand = true;
    }
    unsigned mask = __ballot_sync(0xFFFFFFFFu, cand);
    __shared__ uint32_t wc[8];
    if ((tid & 31u) == 0) wc[tid >> 5] = (uint32_t)__popc(mask);
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int k = 0; k < 8; ++k) s += wc[k];
        counts[b] = s;
    }
}

__global__ void k_bcj_scatter_layout(const uint8_t* __restrict__ in, uint32_t n,
                                     const uint32_t* __restrict__ off,
                                     const uint32_t* __restrict__ cap, int njobs,
                                     const uint32_t* __restrict__ incl_offsets,
                                     uint32_t* __restrict__ cand_pos) {
    uint32_t tid = threadIdx.x;
    uint32_t b = blockIdx.x;
    uint32_t i = b * 256u + tid;
    bool cand = false;
    if (i < n) {
        uint32_t st, en;
        dev_job_span(off, cap, njobs, i, st, en);
        if ((uint64_t)i + 5ull <= (uint64_t)en &&
            (in[i] == 0xE8u || in[i] == 0xE9u))
            cand = true;
    }
    unsigned mask = __ballot_sync(0xFFFFFFFFu, cand);
    uint32_t lane = tid & 31u, warp = tid >> 5;
    __shared__ uint32_t wc[8], wp[8];
    if (lane == 0) wc[warp] = (uint32_t)__popc(mask);
    __syncthreads();
    if (tid == 0) {
        uint32_t s = 0;
        for (int k = 0; k < 8; ++k) { wp[k] = s; s += wc[k]; }
    }
    __syncthreads();
    if (cand) {
        uint32_t base = (b == 0) ? 0u : incl_offsets[b - 1];
        uint32_t rank = wp[warp] + (uint32_t)__popc(mask & ((1u << lane) - 1u));
        cand_pos[base + rank] = i;
    }
}

__global__ void k_bcj_apply_layout(const uint8_t* __restrict__ in,
                                   uint8_t* __restrict__ out,
                                   const uint32_t* __restrict__ pos, uint32_t cnt,
                                   int reverter, const uint32_t* __restrict__ off,
                                   const uint32_t* __restrict__ cap, int njobs) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt) return;
    uint32_t i = pos[idx];
    uint32_t st, en;
    dev_job_span(off, cap, njobs, i, st, en);
    uint32_t li = i - st;
    uint32_t rel = (uint32_t)in[i + 1] | ((uint32_t)in[i + 2] << 8) |
                   ((uint32_t)in[i + 3] << 16) | ((uint32_t)in[i + 4] << 24);
    uint32_t val = reverter ? (rel - (li + 5u)) : (rel + (li + 5u));
    out[i + 1] = (uint8_t)val;
    out[i + 2] = (uint8_t)(val >> 8);
    out[i + 3] = (uint8_t)(val >> 16);
    out[i + 4] = (uint8_t)(val >> 24);
}

__global__ void k_job_bases(const uint8_t* __restrict__ scan,
                            const uint32_t* __restrict__ off, int njobs,
                            uint8_t* __restrict__ base) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= njobs) return;
    base[j] = (off[j] == 0u) ? (uint8_t)0 : scan[off[j] - 1u];
}

__global__ void k_delta_fix(uint8_t* __restrict__ buf, const uint8_t* __restrict__ base,
                            const uint32_t* __restrict__ off,
                            const uint32_t* __restrict__ cap, int njobs, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    (void)cap;
    int lo = 0, hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= i) lo = mid;
        else hi = mid - 1;
    }
    buf[i] = (uint8_t)(buf[i] - base[lo]);
}

__global__ void k_crc32_segs_desc(const uint8_t* __restrict__ data,
                                  const uint32_t* __restrict__ seg_off,
                                  const uint16_t* __restrict__ seg_len,
                                  uint32_t nseg, uint32_t* __restrict__ out) {
    __shared__ uint32_t tab[256];
    uint32_t tid = threadIdx.x;
    if (tid < 256u) {
        uint32_t c = tid;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        tab[tid] = c;
    }
    __syncthreads();
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    if (idx >= nseg) return;
    uint32_t off = seg_off[idx];
    uint32_t len = (uint32_t)seg_len[idx];
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < len; ++i)
        c = tab[(c ^ data[off + i]) & 0xFFu] ^ (c >> 8);
    out[idx] = c ^ 0xFFFFFFFFu;
}

__global__ void k_crc64_segments(const uint8_t* __restrict__ data, uint32_t nseg,
                                 uint64_t* __restrict__ crcs) {
    __shared__ uint64_t tab[256];
    uint32_t tid = threadIdx.x;
    if (tid < 256u) {
        uint64_t c = tid;
        for (int k = 0; k < 8; ++k)
            c = (c & 1ull) ? (0xC96C5795D7870F42ull ^ (c >> 1)) : (c >> 1);
        tab[tid] = c;
    }
    __syncthreads();
    uint32_t idx = blockIdx.x * blockDim.x + tid;
    if (idx >= nseg) return;
    uint64_t start = (uint64_t)idx * 512ull;
    uint64_t c = ~0ull;
    for (uint32_t i = 0; i < 512u; ++i)
        c = tab[(c ^ data[start + i]) & 0xFFull] ^ (c >> 8);
    crcs[idx] = c ^ ~0ull;
}

struct Crc32TabLocal {
    uint32_t t[256];
    Crc32TabLocal() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};
struct Crc64TabLocal {
    uint64_t t[256];
    Crc64TabLocal() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint64_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1ull) ? (0xC96C5795D7870F42ull ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};

static uint32_t crc32_cpu_bytes(const uint8_t* d, size_t n) {
    static const Crc32TabLocal tab;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = tab.t[(c ^ d[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
static uint64_t crc64_cpu_bytes(const uint8_t* d, size_t n) {
    static const Crc64TabLocal tab;
    uint64_t c = ~0ull;
    for (size_t i = 0; i < n; ++i) c = tab.t[(c ^ d[i]) & 0xFFull] ^ (c >> 8);
    return c ^ ~0ull;
}

template <int W>
static inline uint64_t gf2_times_w(const uint64_t* mat, uint64_t vec) {
    uint64_t sum = 0;
    int i = 0;
    while (vec && i < W) {
        if (vec & 1ull) sum ^= mat[i];
        vec >>= 1;
        ++i;
    }
    return sum;
}
static void gf2_square32(uint32_t* sq, const uint32_t* m) {
    for (int i = 0; i < 32; ++i) {
        uint32_t v = m[i], sum = 0;
        int k = 0;
        while (v && k < 32) {
            if (v & 1u) sum ^= m[k];
            v >>= 1;
            ++k;
        }
        sq[i] = sum;
    }
}
static void gf2_square64(uint64_t* sq, const uint64_t* m) {
    for (int i = 0; i < 64; ++i) sq[i] = gf2_times_w<64>(m, m[i]);
}
static uint32_t gf2_times32(const uint32_t* m, uint32_t v) {
    uint32_t sum = 0;
    int i = 0;
    while (v && i < 32) {
        if (v & 1u) sum ^= m[i];
        v >>= 1;
        ++i;
    }
    return sum;
}

struct Crc32Mat512 {
    uint32_t m[32];
    Crc32Mat512() {
        uint32_t cur[32], nxt[32];
        cur[0] = 0xEDB88320u;
        uint32_t row = 1;
        for (int i = 1; i < 32; ++i) { cur[i] = row; row <<= 1; }
        for (int k = 0; k < 12; ++k) { gf2_square32(nxt, cur); std::memcpy(cur, nxt, sizeof(cur)); }
        std::memcpy(m, cur, sizeof(m));
    }
};
struct Crc64Mat512 {
    uint64_t m[64];
    Crc64Mat512() {
        uint64_t cur[64], nxt[64];
        cur[0] = 0xC96C5795D7870F42ull;
        uint64_t row = 1;
        for (int i = 1; i < 64; ++i) { cur[i] = row; row <<= 1; }
        for (int k = 0; k < 12; ++k) { gf2_square64(nxt, cur); std::memcpy(cur, nxt, sizeof(cur)); }
        std::memcpy(m, cur, sizeof(m));
    }
};

static uint32_t crc32_combine_generic(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (len2 == 0) return crc1;
    uint32_t odd[32], even[32];
    odd[0] = 0xEDB88320u;
    uint32_t row = 1;
    for (int i = 1; i < 32; ++i) { odd[i] = row; row <<= 1; }
    gf2_square32(even, odd);
    gf2_square32(odd, even);
    do {
        gf2_square32(even, odd);
        if (len2 & 1ull) crc1 = gf2_times32(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_square32(odd, even);
        if (len2 & 1ull) crc1 = gf2_times32(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}

static uint64_t crc64_combine_generic(uint64_t crc1, uint64_t crc2, uint64_t len2) {
    if (len2 == 0) return crc1;
    uint64_t odd[64], even[64];
    odd[0] = 0xC96C5795D7870F42ull;
    uint64_t row = 1;
    for (int i = 1; i < 64; ++i) { odd[i] = row; row <<= 1; }
    gf2_square64(even, odd);
    gf2_square64(odd, even);
    do {
        gf2_square64(even, odd);
        if (len2 & 1ull) crc1 = gf2_times_w<64>(even, crc1);
        len2 >>= 1;
        if (len2 == 0) break;
        gf2_square64(odd, even);
        if (len2 & 1ull) crc1 = gf2_times_w<64>(odd, crc1);
        len2 >>= 1;
    } while (len2 != 0);
    return crc1 ^ crc2;
}

struct FiltroDev {
    uint8_t *in = nullptr, *out = nullptr;
    size_t cap_in = 0, cap_out = 0;
    void* tmp = nullptr;
    size_t cap_tmp = 0;
    uint32_t *counts = nullptr, *offsets = nullptr, *cand = nullptr, *sel = nullptr;
    size_t cap_counts = 0, cap_offsets = 0, cap_cand = 0, cap_sel = 0;
    uint8_t* crc_in = nullptr;
    size_t cap_crc_in = 0;
    uint32_t* crc32r = nullptr;
    size_t cap_crc32r = 0;
    uint64_t* crc64r = nullptr;
    size_t cap_crc64r = 0;
    uint32_t* seg_off = nullptr;
    uint16_t* seg_len = nullptr;
    size_t cap_seg_off = 0, cap_seg_len = 0;
    uint8_t* job_base = nullptr;
    size_t cap_job_base = 0;
};
static FiltroDev g_fd;

static bool grow_dev(void** p, size_t& cap, size_t need) {
    if (need == 0) need = 1;
    if (*p && need <= cap) return true;
    if (*p) {
        cudaFree(*p);
        *p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(p, need) != cudaSuccess) {
        cudaGetLastError();
        *p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
}

static bool bcj_gpu_dev(bool reverter, const uint8_t* d_in, uint8_t* d_out, uint32_t n,
                        uint32_t chunk_size) {
    if (n < 5u) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    if (n > 0xFFFFFFFFu - 256u) return false;
    uint32_t nblocks = (n + 255u) / 256u;
    if (nblocks > 0x7FFFFFFFu) return false;
    if (!grow_dev((void**)&g_fd.counts, g_fd.cap_counts, (size_t)nblocks * sizeof(uint32_t)))
        return false;
    if (!grow_dev((void**)&g_fd.offsets, g_fd.cap_offsets, (size_t)nblocks * sizeof(uint32_t)))
        return false;
    k_bcj_count<<<nblocks, 256>>>(d_in, n, chunk_size, g_fd.counts);
    if (cudaGetLastError() != cudaSuccess) return false;
    size_t tmp_bytes = 0;
    if (cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, g_fd.counts, g_fd.offsets,
                                      (int)nblocks, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!grow_dev(&g_fd.tmp, g_fd.cap_tmp, tmp_bytes ? tmp_bytes : 1)) return false;
    if (cub::DeviceScan::InclusiveSum(g_fd.tmp, tmp_bytes, g_fd.counts, g_fd.offsets,
                                      (int)nblocks, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t total = 0;
    if (cudaMemcpy(&total, g_fd.offsets + (nblocks - 1u), sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (total == 0) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    if (total > n / 8u + 64u) return false;  // patologico: cai no CPU
    if (!grow_dev((void**)&g_fd.cand, g_fd.cap_cand, (size_t)total * sizeof(uint32_t)))
        return false;
    k_bcj_scatter<<<nblocks, 256>>>(d_in, n, chunk_size, g_fd.offsets, g_fd.cand);
    if (cudaGetLastError() != cudaSuccess) return false;
    std::vector<uint32_t> h_cand(total);
    if (cudaMemcpy(h_cand.data(), g_fd.cand, (size_t)total * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    std::vector<uint32_t> h_sel;
    h_sel.reserve(total / 2u + 1u);
    uint64_t next = 0;
    uint32_t cur_chunk = 0xFFFFFFFFu;
    bool multi = chunk_size > 0u && (uint64_t)chunk_size < (uint64_t)n;
    for (uint32_t k = 0; k < total; ++k) {
        uint32_t p = h_cand[k];
        uint32_t ci = multi ? (p / chunk_size) : 0u;
        if (ci != cur_chunk) {
            cur_chunk = ci;
            next = 0;
        }
        if ((uint64_t)p >= next) {
            h_sel.push_back(p);
            next = (uint64_t)p + 5ull;
        }
    }
    if (h_sel.empty()) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    uint32_t nsel = (uint32_t)h_sel.size();
    if (!grow_dev((void**)&g_fd.sel, g_fd.cap_sel, (size_t)nsel * sizeof(uint32_t)))
        return false;
    if (cudaMemcpy(g_fd.sel, h_sel.data(), (size_t)nsel * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t blocks = (nsel + 255u) / 256u;
    k_bcj_apply<<<blocks, 256>>>(d_in, d_out, g_fd.sel, nsel, reverter ? 1 : 0, n, chunk_size);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool filtro_dev(int filtro, bool reverter, const uint8_t* d_in, uint8_t* d_out, uint32_t n) {
    if (!d_in || !d_out || n == 0 || n > 0x7FFFFFFFu) return false;
    if (filtro < 1 || filtro > 3) return false;
    bool ok = false;
    if (filtro == 1) {
        if (!reverter) {
            uint32_t blocks = (n + 255u) / 256u;
            k_filtro_delta_enc<<<blocks, 256>>>(d_in, d_out, n);
            ok = cudaGetLastError() == cudaSuccess;
        } else {
            size_t bytes = 0;
            cudaError_t e = cub::DeviceScan::InclusiveSum(nullptr, bytes, d_in, d_out, (int)n, 0);
            if (e == cudaSuccess && grow_dev(&g_fd.tmp, g_fd.cap_tmp, bytes ? bytes : 1)) {
                e = cub::DeviceScan::InclusiveSum(g_fd.tmp, bytes, d_in, d_out, (int)n, 0);
                ok = e == cudaSuccess;
            }
            if (!ok) cudaGetLastError();
        }
    } else if (filtro == 2) {
        ok = bcj_gpu_dev(reverter, d_in, d_out, n, 0u);
    } else {
        uint32_t q = n / 4u, r = n % 4u;
        if (q > 0) {
            uint32_t blocks = (q + 255u) / 256u;
            if (!reverter)
                k_filtro_shuffle4_enc<<<blocks, 256>>>(d_in, d_out, q);
            else
                k_filtro_shuffle4_dec<<<blocks, 256>>>(d_in, d_out, q);
            ok = cudaGetLastError() == cudaSuccess;
            if (ok && r > 0 &&
                cudaMemcpyAsync(d_out + (size_t)4u * q, d_in + (size_t)4u * q, r,
                                cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
            }
        } else {
            ok = cudaMemcpyAsync(d_out, d_in, r, cudaMemcpyDeviceToDevice) == cudaSuccess;
            if (!ok) cudaGetLastError();
        }
    }
    return ok;
}

static bool bcj_gpu_jobs_dev(bool reverter, const uint8_t* d_in, uint8_t* d_out,
                             uint32_t n, const uint32_t* d_off, const uint32_t* d_cap,
                             int njobs, const std::vector<uint32_t>& h_off,
                             const std::vector<uint32_t>& h_cap) {
    if (njobs <= 0) return false;
    if (n < 5u) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    if (n > 0xFFFFFFFFu - 256u) return false;
    uint32_t nblocks = (n + 255u) / 256u;
    if (nblocks > 0x7FFFFFFFu) return false;
    if (!grow_dev((void**)&g_fd.counts, g_fd.cap_counts, (size_t)nblocks * sizeof(uint32_t)))
        return false;
    if (!grow_dev((void**)&g_fd.offsets, g_fd.cap_offsets, (size_t)nblocks * sizeof(uint32_t)))
        return false;
    k_bcj_count_layout<<<nblocks, 256>>>(d_in, n, d_off, d_cap, njobs, g_fd.counts);
    if (cudaGetLastError() != cudaSuccess) return false;
    size_t tmp_bytes = 0;
    if (cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes, g_fd.counts, g_fd.offsets,
                                      (int)nblocks, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!grow_dev(&g_fd.tmp, g_fd.cap_tmp, tmp_bytes ? tmp_bytes : 1)) return false;
    if (cub::DeviceScan::InclusiveSum(g_fd.tmp, tmp_bytes, g_fd.counts, g_fd.offsets,
                                      (int)nblocks, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t total = 0;
    if (cudaMemcpy(&total, g_fd.offsets + (nblocks - 1u), sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (total == 0) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    if (total > n / 8u + 64u) return false;
    if (!grow_dev((void**)&g_fd.cand, g_fd.cap_cand, (size_t)total * sizeof(uint32_t)))
        return false;
    k_bcj_scatter_layout<<<nblocks, 256>>>(d_in, n, d_off, d_cap, njobs, g_fd.offsets,
                                           g_fd.cand);
    if (cudaGetLastError() != cudaSuccess) return false;
    std::vector<uint32_t> h_cand(total);
    if (cudaMemcpy(h_cand.data(), g_fd.cand, (size_t)total * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    std::vector<uint32_t> h_sel;
    h_sel.reserve(total / 2u + 1u);
    size_t job = 0;
    uint64_t next = 0;
    for (uint32_t k = 0; k < total; ++k) {
        uint32_t p = h_cand[k];
        while (job < h_off.size() &&
               (uint64_t)p >= (uint64_t)h_off[job] + (uint64_t)h_cap[job]) {
            ++job;
            next = 0;
        }
        if (job >= h_off.size()) break;
        if ((uint64_t)p < (uint64_t)h_off[job]) continue;
        if ((uint64_t)p >= next) {
            h_sel.push_back(p);
            next = (uint64_t)p + 5ull;
        }
    }
    if (h_sel.empty()) {
        if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        return true;
    }
    uint32_t nsel = (uint32_t)h_sel.size();
    if (!grow_dev((void**)&g_fd.sel, g_fd.cap_sel, (size_t)nsel * sizeof(uint32_t)))
        return false;
    if (cudaMemcpy(g_fd.sel, h_sel.data(), (size_t)nsel * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (cudaMemcpyAsync(d_out, d_in, n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t blocks = (nsel + 255u) / 256u;
    k_bcj_apply_layout<<<blocks, 256>>>(d_in, d_out, g_fd.sel, nsel, reverter ? 1 : 0,
                                        d_off, d_cap, njobs);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

static bool delta_revert_jobs_dev(const uint8_t* d_in, uint8_t* d_out, uint32_t n,
                                  const uint32_t* d_off, const uint32_t* d_cap,
                                  int njobs) {
    if (n == 0) return true;
    if (n > 0x7FFFFFFFu) return false;
    size_t bytes = 0;
    cudaError_t e = cub::DeviceScan::InclusiveSum(nullptr, bytes, d_in, d_out, (int)n, 0);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!grow_dev(&g_fd.tmp, g_fd.cap_tmp, bytes ? bytes : 1)) return false;
    e = cub::DeviceScan::InclusiveSum(g_fd.tmp, bytes, d_in, d_out, (int)n, 0);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!grow_dev((void**)&g_fd.job_base, g_fd.cap_job_base, (size_t)njobs))
        return false;
    uint32_t jb = (uint32_t)((njobs + 255) / 256);
    k_job_bases<<<jb, 256>>>(d_out, d_off, njobs, g_fd.job_base);
    if (cudaGetLastError() != cudaSuccess) return false;
    uint32_t blocks = (n + 255u) / 256u;
    k_delta_fix<<<blocks, 256>>>(d_out, g_fd.job_base, d_off, d_cap, njobs, n);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool filtro_aplicar_chunks_dev(int filtro, const uint8_t* d_in, uint8_t* d_out, size_t n,
                               size_t chunk_size) {
    if (!d_in || !d_out || n == 0 || n > 0x7FFFFFFFull || chunk_size == 0 ||
        chunk_size > 0xFFFFFFFFull)
        return false;
    uint32_t nn = (uint32_t)n;
    uint32_t cs = (uint32_t)chunk_size;
    if (filtro == 1) {
        uint32_t blocks = (nn + 255u) / 256u;
        k_filtro_delta_enc_chunks<<<blocks, 256>>>(d_in, d_out, nn, cs);
        return cudaGetLastError() == cudaSuccess;
    }
    if (filtro == 2) return bcj_gpu_dev(false, d_in, d_out, nn, cs);
    if (filtro == 3) {
        for (size_t off = 0; off < n; off += chunk_size) {
            size_t clen = n - off;
            if (clen > chunk_size) clen = chunk_size;
            if (!filtro_dev(3, false, d_in + off, d_out + off, (uint32_t)clen)) return false;
        }
        return true;
    }
    return false;
}

bool filtro_gpu_host(int filtro, bool reverter, const uint8_t* in, uint8_t* out, size_t n) {
    if (!in || !out || n == 0 || n > 0x7FFFFFFFull) return false;
    if (filtro < 1 || filtro > 3) return false;
    if (!grow_dev((void**)&g_fd.in, g_fd.cap_in, n)) return false;
    if (!grow_dev((void**)&g_fd.out, g_fd.cap_out, n)) return false;
    if (cudaMemcpy(g_fd.in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!filtro_dev(filtro, reverter, g_fd.in, g_fd.out, (uint32_t)n)) return false;
    if (cudaMemcpy(out, g_fd.out, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

bool crc32_gpu_host(const uint8_t* in, size_t n, uint32_t& out) {
    if (!in || n < 512 || n > 0xFFFFFFFFull) return false;
    uint32_t nseg = (uint32_t)(n / 512u);
    if (nseg == 0 || nseg > 0x7FFFFFFFu) return false;
    if (!grow_dev((void**)&g_fd.crc_in, g_fd.cap_crc_in, n)) return false;
    if (!grow_dev((void**)&g_fd.crc32r, g_fd.cap_crc32r, (size_t)nseg * sizeof(uint32_t)))
        return false;
    if (cudaMemcpy(g_fd.crc_in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t blocks = (nseg + 255u) / 256u;
    k_crc32_segments<<<blocks, 256>>>(g_fd.crc_in, nseg, g_fd.crc32r);
    if (cudaGetLastError() != cudaSuccess) return false;
    std::vector<uint32_t> segs(nseg);
    if (cudaMemcpy(segs.data(), g_fd.crc32r, (size_t)nseg * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    static const Crc32Mat512 mat;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < nseg; ++i) acc = gf2_times32(mat.m, acc) ^ segs[i];
    size_t tail = n - (size_t)nseg * 512u;
    if (tail) {
        uint32_t tc = crc32_cpu_bytes(in + (size_t)nseg * 512u, tail);
        acc = crc32_combine_generic(acc, tc, tail);
    }
    out = acc;
    return true;
}

bool crc32_chunks_gpu_host(const uint8_t* in, size_t n,
                           const std::vector<uint64_t>& chunk_lens,
                           std::vector<uint32_t>& crcs) {
    crcs.clear();
    if (n > 0x7FFFFFFFull || (n > 0 && !in)) return false;
    uint64_t soma = 0;
    for (uint64_t cl : chunk_lens) {
        if (cl > (uint64_t)n - soma) return false;
        soma += cl;
    }
    if (soma != (uint64_t)n) return false;
    if (n == 0) {
        crcs.assign(chunk_lens.size(), 0);
        return true;
    }
    size_t total_segs = 0;
    for (uint64_t cl : chunk_lens) total_segs += (size_t)((cl + 511ull) / 512ull);
    if (total_segs == 0 || total_segs > (1u << 22)) return false;
    std::vector<uint32_t> h_off;
    std::vector<uint16_t> h_len;
    h_off.reserve(total_segs);
    h_len.reserve(total_segs);
    std::vector<uint32_t> bases(chunk_lens.size()), fulls(chunk_lens.size()),
        tails(chunk_lens.size());
    uint64_t pos = 0;
    for (size_t ci = 0; ci < chunk_lens.size(); ++ci) {
        uint64_t cl = chunk_lens[ci];
        uint64_t full = cl / 512ull, tail = cl % 512ull;
        bases[ci] = (uint32_t)h_off.size();
        fulls[ci] = (uint32_t)full;
        tails[ci] = (uint32_t)tail;
        for (uint64_t j = 0; j < full; ++j) {
            h_off.push_back((uint32_t)(pos + j * 512ull));
            h_len.push_back(512u);
        }
        if (tail) {
            h_off.push_back((uint32_t)(pos + full * 512ull));
            h_len.push_back((uint16_t)tail);
        }
        pos += cl;
    }
    size_t nseg = h_off.size();
    if (!grow_dev((void**)&g_fd.crc_in, g_fd.cap_crc_in, n)) return false;
    if (!grow_dev((void**)&g_fd.seg_off, g_fd.cap_seg_off, nseg * sizeof(uint32_t)))
        return false;
    if (!grow_dev((void**)&g_fd.seg_len, g_fd.cap_seg_len, nseg * sizeof(uint16_t)))
        return false;
    if (!grow_dev((void**)&g_fd.crc32r, g_fd.cap_crc32r, nseg * sizeof(uint32_t)))
        return false;
    if (cudaMemcpy(g_fd.crc_in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (cudaMemcpy(g_fd.seg_off, h_off.data(), nseg * sizeof(uint32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_fd.seg_len, h_len.data(), nseg * sizeof(uint16_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t blocks = (uint32_t)((nseg + 255u) / 256u);
    k_crc32_segs_desc<<<blocks, 256>>>(g_fd.crc_in, g_fd.seg_off, g_fd.seg_len,
                                       (uint32_t)nseg, g_fd.crc32r);
    if (cudaGetLastError() != cudaSuccess) return false;
    std::vector<uint32_t> h_seg(nseg);
    if (cudaMemcpy(h_seg.data(), g_fd.crc32r, nseg * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    static const Crc32Mat512 mat;
    crcs.resize(chunk_lens.size());
    for (size_t ci = 0; ci < chunk_lens.size(); ++ci) {
        uint32_t acc = 0;
        uint32_t base = bases[ci], full = fulls[ci], tail = tails[ci];
        for (uint32_t j = 0; j < full; ++j)
            acc = gf2_times32(mat.m, acc) ^ h_seg[base + j];
        if (tail) acc = crc32_combine_generic(acc, h_seg[base + full], tail);
        crcs[ci] = acc;
    }
    return true;
}

bool crc64_gpu_host(const uint8_t* in, size_t n, uint64_t& out) {
    if (!in || n < 512 || n > 0xFFFFFFFFull) return false;
    uint32_t nseg = (uint32_t)(n / 512u);
    if (nseg == 0 || nseg > 0x7FFFFFFFu) return false;
    if (!grow_dev((void**)&g_fd.crc_in, g_fd.cap_crc_in, n)) return false;
    if (!grow_dev((void**)&g_fd.crc64r, g_fd.cap_crc64r, (size_t)nseg * sizeof(uint64_t)))
        return false;
    if (cudaMemcpy(g_fd.crc_in, in, n, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint32_t blocks = (nseg + 255u) / 256u;
    k_crc64_segments<<<blocks, 256>>>(g_fd.crc_in, nseg, g_fd.crc64r);
    if (cudaGetLastError() != cudaSuccess) return false;
    std::vector<uint64_t> segs(nseg);
    if (cudaMemcpy(segs.data(), g_fd.crc64r, (size_t)nseg * sizeof(uint64_t),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    static const Crc64Mat512 mat;
    uint64_t acc = 0;
    for (uint32_t i = 0; i < nseg; ++i) acc = gf2_times_w<64>(mat.m, acc) ^ segs[i];
    size_t tail = n - (size_t)nseg * 512u;
    if (tail) {
        uint64_t tc = crc64_cpu_bytes(in + (size_t)nseg * 512u, tail);
        acc = crc64_combine_generic(acc, tc, tail);
    }
    out = acc;
    return true;
}

}  // namespace gpurar_gpu

// ---------------------------------------------------------------------------
// Deflate/ZIP nativo: host C++ sobre os kernels CUDA de LZ77/pack/inflate
// (mesmo pipeline do caminho CUDA do Python, sem torch/numpy no processo)
// ---------------------------------------------------------------------------
namespace {

struct DeflateBufs {
    std::vector<int32_t> starts, lens, dists, off;
    std::vector<uint32_t> pairs;
    std::vector<int32_t> hdr_vals, hdr_bits;
    std::vector<uint32_t> words;
};
thread_local DeflateBufs g_db;

struct BlockWords {
    bool ok = false;
    uint64_t bits = 0;
    std::vector<uint32_t> words;
};

struct WordBits {
    std::vector<uint32_t> w;
    uint64_t nbits = 0;
    void put(uint32_t val, int n) {
        for (int k = 0; k < n; ++k) {
            uint64_t pos = nbits;
            if ((pos & 31) == 0) w.push_back(0);
            if ((val >> k) & 1u) w.back() |= (1u << (pos & 31));
            ++nbits;
        }
    }
    void put_byte(uint8_t b) {
        uint64_t pos = nbits;
        size_t need = (size_t)((pos + 8 + 31) / 32);
        if (w.size() < need) w.resize(need, 0);
        size_t idx = (size_t)(pos >> 5);
        unsigned sh = (unsigned)(pos & 31);
        uint64_t v = (uint64_t)b << sh;
        w[idx] |= (uint32_t)v;
        if ((v >> 32) != 0) w[idx + 1] |= (uint32_t)(v >> 32);
        nbits += 8;
    }
};

void build_fixed_tables(uint16_t ll_len[288], uint16_t ll_rev[288],
                        uint16_t d_len[32], uint16_t d_rev[32]) {
    static bool feito = false;
    static uint16_t s_ll_len[288], s_ll_rev[288], s_d_len[32], s_d_rev[32];
    if (!feito) {
        std::vector<int> a, b;
        std::vector<uint32_t> ac, bc;
        fixed_huffman_tables(a, ac, b, bc);
        for (int i = 0; i < 288; ++i) {
            s_ll_len[i] = (uint16_t)a[(size_t)i];
            s_ll_rev[i] = (uint16_t)rev_bits(ac[(size_t)i], a[(size_t)i]);
        }
        for (int i = 0; i < 32; ++i) {
            s_d_len[i] = (uint16_t)b[(size_t)i];
            s_d_rev[i] = (uint16_t)rev_bits(bc[(size_t)i], b[(size_t)i]);
        }
        feito = true;
    }
    std::memcpy(ll_len, s_ll_len, sizeof(s_ll_len));
    std::memcpy(ll_rev, s_ll_rev, sizeof(s_ll_rev));
    std::memcpy(d_len, s_d_len, sizeof(s_d_len));
    std::memcpy(d_rev, s_d_rev, sizeof(s_d_rev));
}

std::vector<std::pair<int, int>> rle_comprimentos(const std::vector<int>& lengths) {
    std::vector<std::pair<int, int>> out;
    size_t i = 0, n = lengths.size();
    while (i < n) {
        int v = lengths[i];
        size_t j = i;
        while (j < n && lengths[j] == v) ++j;
        size_t run = j - i;
        if (v == 0) {
            while (run > 0) {
                if (run >= 11) {
                    size_t c = std::min<size_t>(run, 138);
                    out.push_back({18, (int)c});
                    run -= c;
                } else if (run >= 3) {
                    size_t c = std::min<size_t>(run, 10);
                    out.push_back({17, (int)c});
                    run -= c;
                } else {
                    out.push_back({0, 0});
                    run -= 1;
                }
            }
        } else {
            out.push_back({v, 0});
            run -= 1;
            while (run > 0) {
                if (run >= 4) {
                    size_t c = std::min<size_t>(run, 6);
                    out.push_back({16, (int)c});
                    run -= c;
                } else if (run == 3) {
                    out.push_back({16, 3});
                    run -= 3;
                } else {
                    out.push_back({v, 0});
                    run -= 1;
                }
            }
        }
        i = j;
    }
    return out;
}

struct DynGpu {
    std::vector<int32_t> hdr_vals, hdr_bits;
    uint16_t ll_len[288], ll_rev[288], d_len[32], d_rev[32];
    uint64_t hdr_bits_total = 0;
};

void build_dynamic_gpu(const int32_t counts_ll[286], const int32_t counts_d[30], bool final,
                       DynGpu& out) {
    std::vector<uint64_t> cll(286, 0), cd(30, 0);
    bool tem_d = false;
    for (int i = 0; i < 286; ++i) cll[(size_t)i] = (uint64_t)(uint32_t)counts_ll[i];
    for (int i = 0; i < 30; ++i) {
        cd[(size_t)i] = (uint64_t)(uint32_t)counts_d[i];
        if (counts_d[i] > 0) tem_d = true;
    }
    std::vector<int> lens_ll, lens_d;
    huffman_lengths(cll, 286, 15, lens_ll);
    if (tem_d) huffman_lengths(cd, 30, 15, lens_d);
    else lens_d.assign(30, 0);
    int hlit = 257;
    for (int i = 285; i >= 257; --i)
        if (lens_ll[(size_t)i] > 0) {
            hlit = i + 1;
            break;
        }
    int hdist = 1;
    for (int i = 29; i >= 0; --i)
        if (lens_d[(size_t)i] > 0) {
            if (i + 1 > hdist) hdist = i + 1;
            break;
        }
    std::vector<int> comb;
    comb.reserve((size_t)hlit + (size_t)hdist);
    for (int i = 0; i < hlit; ++i) comb.push_back(lens_ll[(size_t)i]);
    for (int i = 0; i < hdist; ++i) comb.push_back(lens_d[(size_t)i]);
    auto rle = rle_comprimentos(comb);
    std::vector<uint64_t> ccl(19, 0);
    for (auto& rc : rle) ccl[(size_t)rc.first] += 1;
    std::vector<int> lens_cl;
    huffman_lengths(ccl, 19, 7, lens_cl);
    std::vector<uint32_t> codes_cl;
    canonical_codes(lens_cl, 19, codes_cl);
    int hclen = 19;
    while (hclen > 4 && lens_cl[(size_t)DL_CL_ORDER[hclen - 1]] == 0) --hclen;

    out.hdr_vals.clear();
    out.hdr_bits.clear();
    uint64_t hb = 0;
    auto add = [&](int32_t v, int b) {
        out.hdr_vals.push_back(v);
        out.hdr_bits.push_back(b);
        hb += (uint64_t)b;
    };
    add((final ? 1 : 0) | (2 << 1), 3);
    add(hlit - 257, 5);
    add(hdist - 1, 5);
    add(hclen - 4, 4);
    for (int i = 0; i < hclen; ++i) add(lens_cl[(size_t)DL_CL_ORDER[i]], 3);
    for (auto& rc : rle) {
        int sym = rc.first, cnt = rc.second;
        int l = lens_cl[(size_t)sym];
        add((int32_t)rev_bits(codes_cl[(size_t)sym], l), l);
        if (sym == 16) add(cnt - 3, 2);
        else if (sym == 17) add(cnt - 3, 3);
        else if (sym == 18) add(cnt - 11, 7);
    }
    out.hdr_bits_total = hb;

    std::memset(out.ll_len, 0, sizeof(out.ll_len));
    std::memset(out.ll_rev, 0, sizeof(out.ll_rev));
    std::vector<uint32_t> codes_ll;
    canonical_codes(lens_ll, 286, codes_ll);
    for (int s = 0; s < 286; ++s) {
        int l = lens_ll[(size_t)s];
        out.ll_len[s] = (uint16_t)l;
        if (l > 0) out.ll_rev[s] = (uint16_t)rev_bits(codes_ll[(size_t)s], l);
    }
    std::memset(out.d_len, 0, sizeof(out.d_len));
    std::memset(out.d_rev, 0, sizeof(out.d_rev));
    std::vector<uint32_t> codes_d;
    canonical_codes(lens_d, 30, codes_d);
    for (int s = 0; s < 30; ++s) {
        int l = lens_d[(size_t)s];
        out.d_len[s] = (uint16_t)l;
        if (l > 0) out.d_rev[s] = (uint16_t)rev_bits(codes_d[(size_t)s], l);
    }
}

uint64_t bits_dos_tokens_gpu(const int32_t counts_ll[286], const int32_t counts_d[30],
                             int64_t extra_len, int64_t extra_dist, const uint16_t* ll_len,
                             const uint16_t* d_len) {
    uint64_t total = (uint64_t)extra_len + (uint64_t)extra_dist;
    for (int i = 0; i < 286; ++i)
        if (counts_ll[i] > 0) total += (uint64_t)counts_ll[i] * (uint64_t)ll_len[i];
    for (int i = 0; i < 30; ++i)
        if (counts_d[i] > 0) total += (uint64_t)counts_d[i] * (uint64_t)d_len[i];
    return total;
}

uint64_t bits_stored_gpu(uint64_t n, int off_mod8) {
    uint64_t bits = 0;
    uint64_t off = (uint64_t)off_mod8;
    uint64_t rem = n;
    if (n == 0) {
        uint64_t pad = (8 - ((off + 3) % 8)) % 8;
        return 3 + pad + 32;
    }
    while (rem > 0) {
        uint64_t sub = std::min<uint64_t>(rem, 0xFFFF);
        uint64_t pad = (8 - ((off + 3) % 8)) % 8;
        uint64_t b = 3 + pad + 32 + 8 * sub;
        bits += b;
        off = (off + b) % 8;
        rem -= sub;
    }
    return bits;
}

BlockWords build_stored_block(const uint8_t* data, size_t n, bool final, int off_mod8) {
    WordBits wb;
    int off = off_mod8;
    if (n == 0) {
        int pad = (8 - ((off + 3) % 8)) % 8;
        wb.put(final ? 1u : 0u, 1);
        wb.put(0u, 2);
        if (pad) wb.put(0u, pad);
        wb.put(0u, 16);
        wb.put(0xFFFFu, 16);
        BlockWords r;
        r.ok = true;
        r.bits = wb.nbits;
        r.words = std::move(wb.w);
        return r;
    }
    size_t pos = 0;
    while (pos < n) {
        size_t sub = std::min<size_t>(n - pos, 0xFFFF);
        bool ultimo = pos + sub >= n;
        int pad = (8 - ((off + 3) % 8)) % 8;
        wb.put((final && ultimo) ? 1u : 0u, 1);
        wb.put(0u, 2);
        if (pad) wb.put(0u, pad);
        uint16_t len = (uint16_t)sub;
        uint16_t nlen = (uint16_t)(len ^ 0xFFFF);
        wb.put(len, 16);
        wb.put(nlen, 16);
        for (size_t i = 0; i < sub; ++i) wb.put_byte(data[pos + i]);
        uint64_t b = 3 + (uint64_t)pad + 32 + 8 * (uint64_t)sub;
        off = (int)((off + b) % 8);
        pos += sub;
    }
    BlockWords r;
    r.ok = true;
    r.bits = wb.nbits;
    r.words = std::move(wb.w);
    return r;
}

BlockWords pack_block_gpu(const std::vector<int32_t>& hv, const std::vector<int32_t>& hb,
                          const uint16_t ll_len[288], const uint16_t ll_rev[288],
                          const uint16_t d_len[32], const uint16_t d_rev[32],
                          uint64_t alvo_bits) {
    BlockWords r;
    uint64_t cap64 = (alvo_bits + 31) / 32 + 8;
    if (cap64 > 0x3FFFFFFFull) {
        g_erro = "pack_block CUDA: bloco grande demais";
        return r;
    }
    uint32_t cap = (uint32_t)std::max<uint64_t>(cap64, 8);
    for (int tent = 0; tent < 4; ++tent) {
        g_db.words.assign(cap, 0);
        int64_t total = 0;
        int32_t nw = 0;
        int rc = gpurar_pack_block(hv.data(), hb.data(), (int32_t)hv.size(), ll_len, ll_rev,
                                   d_len, d_rev, g_db.words.data(), cap, &total, &nw);
        if (rc == 0) {
            if (nw < 0) {
                g_erro = "pack_block CUDA: n_words invalido";
                return r;
            }
            r.ok = true;
            r.bits = (uint64_t)total;
            r.words.assign(g_db.words.begin(), g_db.words.begin() + (size_t)nw);
            return r;
        }
        if (rc == 2) {
            uint32_t novo = (uint32_t)std::max<int64_t>((int64_t)nw, (int64_t)cap + 1);
            if (novo <= cap) break;
            cap = novo;
            continue;
        }
        g_erro = "pack_block CUDA falhou (codigo " + std::to_string(rc) + ")";
        return r;
    }
    g_erro = "pack_block CUDA: buffer pequeno";
    return r;
}

void append_block_words(std::vector<uint32_t>& acc, uint64_t& off_bits, uint64_t bits,
                        const std::vector<uint32_t>& w) {
    size_t k = w.size();
    if (k) {
        size_t g = (size_t)(off_bits >> 5);
        unsigned sh = (unsigned)(off_bits & 31);
        size_t need = g + k + (sh ? 1 : 0);
        if (acc.size() < need) acc.resize(need, 0);
        for (size_t i = 0; i < k; ++i) {
            uint32_t wi = w[i];
            acc[g + i] += (uint32_t)(wi << sh);
            if (sh) acc[g + i + 1] += (uint32_t)(wi >> (32 - sh));
        }
    }
    off_bits += bits;
}

bool pareto_gpu_chunk(const uint8_t* ch, size_t len, std::vector<int32_t>& off,
                      std::vector<uint32_t>& pairs, int32_t& m_out) {
    int m = (int)len - 3 + 1;
    m_out = 0;
    if (m < 2) return true;
    size_t cap = std::max<size_t>(1024, (size_t)len * 4);
    for (int tent = 0; tent < 4; ++tent) {
        off.resize((size_t)m + 1);
        pairs.resize(cap);
        int64_t total = 0;
        int rc = gpurar_lz77_pareto(ch, (uint32_t)len, 3, 258, 32768, 128, 0, off.data(),
                                    pairs.data(), (uint32_t)cap, &total, &m_out);
        if (rc == 2) {
            if (total > (int64_t)cap) {
                cap = (size_t)total;
                continue;
            }
            g_erro = "lz77_pareto CUDA: buffer pequeno";
            return false;
        }
        if (rc != 0) {
            g_erro = "lz77_pareto CUDA falhou (codigo " + std::to_string(rc) + ")";
            return false;
        }
        return true;
    }
    g_erro = "lz77_pareto CUDA: tentativas demais";
    return false;
}

bool deflate_gpu_compress(const uint8_t* in, size_t n, size_t chunk_size, int parsing,
                          int podar, int iteracoes, int workers, std::vector<uint8_t>& out,
                          gpurar_cb_progresso cb = nullptr, void* user = nullptr) {
    if (parsing != 0 && parsing != 1) {
        g_erro = "parsing invalido (0=guloso, 1=otimo)";
        return false;
    }
    if (podar < 0 || iteracoes < 1 || workers < 0) {
        g_erro = "parametros do Deflate invalidos";
        return false;
    }
    if (chunk_size == 0) chunk_size = 1 << 20;
    if (chunk_size > (1u << 20)) chunk_size = 1u << 20;  // teto do caminho CUDA (como no Python)
    if (n == 0) {
        // bloco final fixo vazio: BFINAL=1, BTYPE=01 + EOB (codigo 0, 7 bits)
        out.assign(2, 0);
        out[0] = 0x03;
        out[1] = 0x00;
        if (cb) cb(0, 0, user);
        return true;
    }
    uint16_t fll[288], fllrev[288], fdl[32], fdlrev[32];
    build_fixed_tables(fll, fllrev, fdl, fdlrev);
    std::vector<uint32_t> acc;
    uint64_t off_bits = 0;
    size_t nchunks = (n + chunk_size - 1) / chunk_size;

    auto emitir_bloco = [&](size_t ci, const uint8_t* ch, size_t len, bool final,
                            const int32_t* starts, const int32_t* lens, const int32_t* dists,
                            int64_t n_matches) -> bool {
        int off_mod8 = (int)(off_bits & 7);
        int32_t counts_ll[286], counts_d[30];
        int64_t extra_len = 0, extra_dist = 0;
        int32_t T = 0;
        int rc = gpurar_tokens_begin(ch, (uint32_t)len, starts, lens, dists, (int32_t)n_matches,
                                     counts_ll, counts_d, &extra_len, &extra_dist, &T);
        if (rc != 0) {
            g_erro = "tokens_begin CUDA falhou (codigo " + std::to_string(rc) + ")";
            return false;
        }
        DynGpu dyn;
        build_dynamic_gpu(counts_ll, counts_d, final, dyn);
        uint64_t bits_d = dyn.hdr_bits_total +
            bits_dos_tokens_gpu(counts_ll, counts_d, extra_len, extra_dist, dyn.ll_len, dyn.d_len);
        uint64_t bits_f = 3 +
            bits_dos_tokens_gpu(counts_ll, counts_d, extra_len, extra_dist, fll, fdl);
        uint64_t bits_s = (len <= 0xFFFFFF) ? bits_stored_gpu((uint64_t)len, off_mod8)
                                            : (1ull << 62);
        BlockWords blk;
        if (bits_d <= bits_f && bits_d <= bits_s) {
            blk = pack_block_gpu(dyn.hdr_vals, dyn.hdr_bits, dyn.ll_len, dyn.ll_rev, dyn.d_len,
                                 dyn.d_rev, bits_d);
        } else if (bits_f <= bits_s) {
            g_db.hdr_vals.assign(1, (int32_t)((final ? 1 : 0) | (1 << 1)));
            g_db.hdr_bits.assign(1, 3);
            blk = pack_block_gpu(g_db.hdr_vals, g_db.hdr_bits, fll, fllrev, fdl, fdlrev, bits_f);
        } else {
            blk = build_stored_block(ch, len, final, off_mod8);
        }
        if (!blk.ok) return false;
        append_block_words(acc, off_bits, blk.bits, blk.words);
        if (cb) cb((uint64_t)(ci * chunk_size + len), (uint64_t)n, user);
        return true;
    };

    int hw = (int)std::thread::hardware_concurrency();
    if (hw < 1) hw = 1;
    int nt = workers > 0 ? workers : std::min(hw, 8);
    if (nt < 1) nt = 1;
    // Parsing ótimo com workers=0 (auto) ou >1: Pareto na GPU (sequencial,
    // buffers estáticos do kernel) por lote, DP de CPU em threads paralelas
    // por chunk; tokens/pack e emissão permanecem na thread principal.
    bool paralelo_dp = (parsing == 1) && (nchunks > 1) && (nt > 1);
    if (paralelo_dp) {
        size_t B = (size_t)nt;
        struct Slot {
            std::vector<int32_t> off, starts, lens, dists;
            std::vector<uint32_t> pairs;
            int32_t m_out = 0;
            int64_t count = 0;
            int rc = 0;
        };
        std::vector<Slot> slots(B);
        for (size_t base = 0; base < nchunks; base += B) {
            size_t q = std::min<size_t>(B, nchunks - base);
            // fase A (thread principal): fronteira de Pareto na GPU
            for (size_t k = 0; k < q; ++k) {
                size_t ci = base + k;
                size_t off = ci * chunk_size;
                size_t len = std::min(chunk_size, n - off);
                if (!pareto_gpu_chunk(in + off, len, slots[k].off, slots[k].pairs,
                                      slots[k].m_out))
                    return false;
                slots[k].starts.assign(len, 0);
                slots[k].lens.assign(len, 0);
                slots[k].dists.assign(len, 0);
                slots[k].count = 0;
                slots[k].rc = 0;
            }
            // fase B: DP de CPU em paralelo por chunk
            std::vector<std::thread> ths;
            ths.reserve(q);
            for (size_t k = 0; k < q; ++k) {
                ths.emplace_back([&, k, base]() {
                    size_t ci = base + k;
                    size_t off = ci * chunk_size;
                    size_t len = std::min(chunk_size, n - off);
                    const uint8_t* ch = in + off;
                    if (slots[k].m_out < 2) {
                        slots[k].count = 0;
                        return;
                    }
                    int64_t cnt = 0, bits_est = 0;
                    slots[k].rc = gpurar_dp_pareto_cpu(
                        ch, (uint32_t)len, slots[k].off.data(), slots[k].m_out,
                        slots[k].pairs.data(), 3, 258, iteracoes, podar,
                        slots[k].starts.data(), slots[k].lens.data(), slots[k].dists.data(),
                        &cnt, &bits_est);
                    slots[k].count = cnt;
                });
            }
            for (auto& t : ths) t.join();
            for (size_t k = 0; k < q; ++k) {
                if (slots[k].rc != 0) {
                    g_erro = "dp_pareto CPU falhou (codigo " + std::to_string(slots[k].rc) + ")";
                    return false;
                }
                int64_t n_matches = slots[k].count;
                size_t ci = base + k;
                size_t off = ci * chunk_size;
                size_t len = std::min(chunk_size, n - off);
                if (n_matches < 0 || (uint64_t)n_matches > (uint64_t)len) {
                    g_erro = "matches invalidos";
                    return false;
                }
                if (!emitir_bloco(ci, in + off, len, ci + 1 == nchunks, slots[k].starts.data(),
                                  slots[k].lens.data(), slots[k].dists.data(), n_matches))
                    return false;
            }
        }
    } else {
        for (size_t ci = 0; ci < nchunks; ++ci) {
            size_t off = ci * chunk_size;
            size_t len = std::min(chunk_size, n - off);
            const uint8_t* ch = in + off;
            bool final = ci + 1 == nchunks;
            g_db.starts.resize(len);
            g_db.lens.resize(len);
            g_db.dists.resize(len);
            int64_t n_matches = 0;
            if (parsing == 0) {
                int rc = gpurar_lz77_greedy(ch, (uint32_t)len, 3, 258, 32768, 128, 0, 0, 0,
                                            g_db.starts.data(), g_db.lens.data(),
                                            g_db.dists.data(), &n_matches);
                if (rc != 0) {
                    g_erro = "lz77 CUDA falhou (codigo " + std::to_string(rc) + ")";
                    return false;
                }
            } else {
                int32_t m_out = 0;
                if (!pareto_gpu_chunk(ch, len, g_db.off, g_db.pairs, m_out)) return false;
                if (m_out >= 2) {
                    int64_t cnt = 0, bits_est = 0;
                    int rc2 = gpurar_dp_pareto_cpu(ch, (uint32_t)len, g_db.off.data(), m_out,
                                                   g_db.pairs.data(), 3, 258, iteracoes, podar,
                                                   g_db.starts.data(), g_db.lens.data(),
                                                   g_db.dists.data(), &cnt, &bits_est);
                    if (rc2 != 0) {
                        g_erro = "dp_pareto CPU falhou (codigo " + std::to_string(rc2) + ")";
                        return false;
                    }
                    n_matches = cnt;
                }
            }
            if (n_matches < 0 || (uint64_t)n_matches > (uint64_t)len) {
                g_erro = "matches invalidos";
                return false;
            }
            if (!emitir_bloco(ci, ch, len, final, g_db.starts.data(), g_db.lens.data(),
                              g_db.dists.data(), n_matches))
                return false;
        }
    }
    uint64_t nb = (off_bits + 7) / 8;
    if (nb > (uint64_t)SIZE_MAX) {
        g_erro = "saida Deflate grande demais";
        return false;
    }
    out.assign((size_t)nb, 0);
    for (size_t i = 0; i < (size_t)nb; ++i) {
        uint32_t word = ((size_t)(i >> 2) < acc.size()) ? acc[i >> 2] : 0u;
        out[i] = (uint8_t)(word >> (8 * (i & 3)));
    }
    return true;
}

bool inflate_gpu_stream(const uint8_t* in, size_t n, uint64_t max_out, std::vector<uint8_t>& out) {
    if (n > 0xFFFFFFFFull) {
        g_erro = "stream Deflate grande demais para inflate CUDA";
        return false;
    }
    if (max_out > 0xFFFFFFFFull) max_out = 0xFFFFFFFFull;
    uint64_t cap = 0;
    if (max_out > 0) {
        uint64_t inicial = std::max<uint64_t>((uint64_t)1 << 20, (uint64_t)n * 4);
        cap = std::min(max_out, inicial);
    }
    std::vector<uint8_t> buf((size_t)(cap ? cap : 1), 0);
    uint32_t coff = 0;
    uint32_t clen = (uint32_t)n;
    uint32_t ooff = 0;
    int32_t written = 0;
    for (int tent = 0; tent < 40; ++tent) {
        uint32_t ocap = (uint32_t)cap;
        int rc = gpurar_inflate_batch(in, &coff, &clen, buf.data(), &ooff, &ocap, &written, 1);
        if (rc != 0) {
            g_erro = "inflate CUDA: erro de execucao (CUDA)";
            return false;
        }
        if (written >= 0) {
            if ((uint64_t)written > cap) {
                g_erro = "inflate CUDA: escrito maior que a capacidade";
                return false;
            }
            out.assign(buf.begin(), buf.begin() + written);
            return true;
        }
        if (written == -3) {
            if (cap >= max_out) {
                g_erro = "saida inflate excede o limite";
                return false;
            }
            uint64_t novo = (cap == 0) ? 1 : cap * 2;
            if (novo > max_out) novo = max_out;
            if (novo <= cap) {
                g_erro = "saida inflate excede o limite";
                return false;
            }
            cap = novo;
            buf.resize((size_t)cap);
            continue;
        }
        g_erro = "inflate CUDA falhou (codigo " + std::to_string(written) + ")";
        return false;
    }
    g_erro = "inflate CUDA: tentativas demais";
    return false;
}

}  // namespace

extern "C" {

GPURAR_EXPORT int gpurar_cuda_deflate_compress_gpu_progresso(
    const uint8_t* in, uint64_t n, uint64_t chunk_size, int32_t parsing, int32_t podar,
    int32_t iteracoes, int32_t workers, gpurar_cb_progresso cb, void* user, uint8_t** out,
    uint64_t* out_len);

GPURAR_EXPORT int gpurar_cuda_deflate_compress_gpu(const uint8_t* in, uint64_t n,
                                                   uint64_t chunk_size, int32_t parsing,
                                                   int32_t podar, int32_t iteracoes,
                                                   int32_t workers, uint8_t** out,
                                                   uint64_t* out_len) {
    return gpurar_cuda_deflate_compress_gpu_progresso(
        in, n, chunk_size, parsing, podar, iteracoes, workers, nullptr, nullptr, out, out_len);
}

GPURAR_EXPORT int gpurar_cuda_deflate_compress_gpu_progresso(
    const uint8_t* in, uint64_t n, uint64_t chunk_size, int32_t parsing, int32_t podar,
    int32_t iteracoes, int32_t workers, gpurar_cb_progresso cb, void* user, uint8_t** out,
    uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) {
            g_erro = "entrada nula";
            return 1;
        }
        g_erro.clear();
        std::vector<uint8_t> res;
        if (!deflate_gpu_compress(in, (size_t)n, (size_t)chunk_size, (int)parsing, (int)podar,
                                  (int)iteracoes, (int)workers, res, cb, user))
            return 1;
        if (!copiar_saida(res, out, out_len)) {
            g_erro = "falha de memoria";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int gpurar_cuda_inflate_gpu(const uint8_t* in, uint64_t n, uint64_t max_out,
                                          uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) {
            g_erro = "entrada nula";
            return 1;
        }
        g_erro.clear();
        std::vector<uint8_t> res;
        if (!inflate_gpu_stream(in, (size_t)n, max_out, res)) return 1;
        if (!copiar_saida(res, out, out_len)) {
            g_erro = "falha de memoria";
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int gpurar_cuda_disponivel() {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n > 0 ? 1 : 0;
}

GPURAR_EXPORT const char* gpurar_cuda_nome() {
    static thread_local std::string nome;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return "";
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        cudaGetLastError();
        return "";
    }
    nome = prop.name;
    return nome.c_str();
}

GPURAR_EXPORT const char* gpurar_cuda_ultimo_motor() { return g_ultimo_gpu ? "gpu" : "cpu"; }

GPURAR_EXPORT int gpurar_cuda_filtro_gpu(int32_t filtro, int32_t reverter, const uint8_t* in,
                                         uint64_t n, uint8_t** out, uint64_t* out_len) {
    if (out) *out = nullptr;
    if (out_len) *out_len = 0;
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (n > 0xFFFFFFFFull) throw std::runtime_error("entrada grande demais para filtro CUDA");
        static const uint8_t vazio = 0;
        const uint8_t* src = n ? in : &vazio;
        std::vector<uint8_t> res((size_t)n);
        if (n > 0) {
            bool ok = gpurar_gpu::filtro_gpu_host((int)filtro, reverter != 0, src, res.data(),
                                                  (size_t)n);
            if (!ok) {
                if (reverter)
                    codec_reverter_filtro((int)filtro, src, res.data(), (size_t)n);
                else
                    codec_aplicar_filtro((int)filtro, src, res.data(), (size_t)n);
            }
        }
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

GPURAR_EXPORT int gpurar_cuda_crc32_gpu(const uint8_t* in, uint64_t n, uint32_t* out_crc) {
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (!out_crc) throw std::runtime_error("saida nula");
        if (n > 0xFFFFFFFFull) throw std::runtime_error("entrada grande demais para CRC32 CUDA");
        uint32_t r = 0;
        if (n > 0 && !gpurar_gpu::crc32_gpu_host(in, (size_t)n, r))
            r = gpurar_gpu::crc32_cpu_bytes(in, (size_t)n);
        *out_crc = r;
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

GPURAR_EXPORT int gpurar_cuda_crc64_gpu(const uint8_t* in, uint64_t n, uint64_t* out_crc) {
    try {
        if (n > 0 && !in) throw std::runtime_error("entrada nula");
        if (!out_crc) throw std::runtime_error("saida nula");
        if (n > 0xFFFFFFFFull) throw std::runtime_error("entrada grande demais para CRC64 CUDA");
        uint64_t r = 0;
        if (n > 0 && !gpurar_gpu::crc64_gpu_host(in, (size_t)n, r))
            r = gpurar_gpu::crc64_cpu_bytes(in, (size_t)n);
        *out_crc = r;
        return 0;
    } catch (const std::exception& e) {
        g_erro = e.what();
        return 1;
    } catch (...) {
        g_erro = "erro desconhecido";
        return 1;
    }
}

}  // extern "C"
