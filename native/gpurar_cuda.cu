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

#define GPURAR_PREFIX gpurar_cuda_
#define GPURAR_CUDA_BUILD 1
#include "gpurar_core.cpp"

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

}  // namespace

namespace gpurar_gpu {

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

}  // namespace gpurar_gpu

extern "C" {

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

}  // extern "C"
