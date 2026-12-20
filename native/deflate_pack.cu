// Montagem de tokens e empacotamento de bits do Deflate em CUDA (com CUB).
//
// Fluxo por bloco:
//   gpurar_tokens_begin(in, n, starts, lens, dists, n_matches, ...)
//     1. k_put_matches: delta[starts]+=1, delta[ends]-=1, mlen/mdist por posicao
//     2. InclusiveSum(delta) -> cobertura; flag[p] = (cov==0 || mlen>0)
//     3. InclusiveSum(flag) -> indice do token por posicao (T no fim)
//     4. k_emit: por posicao-token -> tlcode/tleb/tlval/tdcode/tdeb/tdval,
//        histogramas (atomicAdd) de litlen (286, com EOB) e distancia (30) e
//        soma dos bits extras de comprimento/distancia
//   gpurar_pack_block(hdr vals/bits, tabelas ll/d, ...)
//     5. k_bits: nbits[i], vals[i] (64 bits) para header + tokens + EOB
//     6. ExclusiveSum(nbits) -> offsets
//     7. memset words; k_scatter: atomicOr dos bits nas palavras de 32 bits
//
// API (host pointers):
//   int gpurar_tokens_begin(const uint8_t* in, uint32_t n,
//        const int32_t* starts, const int32_t* lens, const int32_t* dists,
//        int32_t n_matches, int32_t* counts_ll, int32_t* counts_d,
//        int64_t* extra_len, int64_t* extra_dist, int32_t* n_tokens);
//   int gpurar_pack_block(const int32_t* hdr_vals, const int32_t* hdr_bits,
//        int32_t n_hdr, const uint16_t* ll_len, const uint16_t* ll_rev,
//        const uint16_t* d_len, const uint16_t* d_rev,
//        uint32_t* out_words, uint32_t cap_words,
//        int64_t* total_bits, int32_t* n_words);
//   Retorno: 0 ok; 1 erro CUDA; 2 buffer pequeno (out_words).

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>
#include <cstdio>

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

__constant__ int c_len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                   35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
__constant__ int c_len_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                                    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
__constant__ int c_dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                                    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                                    8193, 12289, 16385, 24577};
__constant__ int c_dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                     7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// ---------------------------------------------------------------------------
// Kernels: tokens
// ---------------------------------------------------------------------------
__global__ void k_zero_hist(int* hist_ll, int* hist_d, unsigned long long* extra) {
    if (threadIdx.x == 0) {
        for (int i = 0; i < 286; ++i) hist_ll[i] = 0;
        for (int i = 0; i < 30; ++i) hist_d[i] = 0;
        hist_ll[256] = 1;  // EOB
        extra[0] = 0ull;
        extra[1] = 0ull;
    }
}

__global__ void k_put_matches(const int32_t* __restrict__ starts,
                              const int32_t* __restrict__ lens,
                              const int32_t* __restrict__ dists, int nm,
                              int32_t* __restrict__ delta, int32_t* __restrict__ mlen,
                              int32_t* __restrict__ mdist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nm) return;
    int s = starts[i];
    int l = lens[i];
    atomicAdd(&delta[s], 1);
    atomicAdd(&delta[s + l], -1);
    mlen[s] = l;
    mdist[s] = dists[i];
}

__global__ void k_flag(const int32_t* __restrict__ cov, const int32_t* __restrict__ mlen,
                       int n, int32_t* __restrict__ flag) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    flag[p] = (cov[p] == 0 || mlen[p] > 0) ? 1 : 0;
}

__global__ void k_emit(const uint8_t* __restrict__ in, int n,
                       const int32_t* __restrict__ scan, const int32_t* __restrict__ mlen,
                       const int32_t* __restrict__ mdist,
                       int32_t* __restrict__ tlcode, int8_t* __restrict__ tleb,
                       int32_t* __restrict__ tlval, int8_t* __restrict__ tdcode,
                       int8_t* __restrict__ tdeb, int32_t* __restrict__ tdval,
                       int32_t* __restrict__ hist_ll, int32_t* __restrict__ hist_d,
                       unsigned long long* __restrict__ extra) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    int prev = (p > 0) ? scan[p - 1] : 0;
    if (scan[p] == prev) return;  // nao e inicio de token
    int t = scan[p] - 1;
    int L = mlen[p];
    if (L > 0) {
        int D = mdist[p];
        int li = 0;
        for (int i = 0; i < 29; ++i) {
            int hi = (i == 28) ? 259 : c_len_base[i + 1];
            if (L >= c_len_base[i] && L < hi) { li = i; break; }
        }
        int sym = 257 + li;
        int leb = c_len_extra[li];
        int di = 0;
        for (int i = 0; i < 30; ++i) {
            int hi = (i == 29) ? 32769 : c_dist_base[i + 1];
            if (D >= c_dist_base[i] && D < hi) { di = i; break; }
        }
        int deb = c_dist_extra[di];
        tlcode[t] = sym;
        tleb[t] = (int8_t)leb;
        tlval[t] = L - c_len_base[li];
        tdcode[t] = (int8_t)di;
        tdeb[t] = (int8_t)deb;
        tdval[t] = D - c_dist_base[di];
        atomicAdd(&hist_ll[sym], 1);
        atomicAdd(&hist_d[di], 1);
        if (leb) atomicAdd(&extra[0], (unsigned long long)leb);
        if (deb) atomicAdd(&extra[1], (unsigned long long)deb);
    } else {
        int s = in[p];
        tlcode[t] = s;
        tleb[t] = 0;
        tlval[t] = 0;
        tdcode[t] = -1;
        tdeb[t] = 0;
        tdval[t] = 0;
        atomicAdd(&hist_ll[s], 1);
    }
}

// ---------------------------------------------------------------------------
// Kernels: empacotamento de bits
// ---------------------------------------------------------------------------
__global__ void k_bits(int M, int n_hdr, int T,
                       const int32_t* __restrict__ hdr_vals,
                       const int32_t* __restrict__ hdr_bits,
                       const int32_t* __restrict__ tlcode, const int8_t* __restrict__ tleb,
                       const int32_t* __restrict__ tlval, const int8_t* __restrict__ tdcode,
                       const int8_t* __restrict__ tdeb, const int32_t* __restrict__ tdval,
                       const uint16_t* __restrict__ ll_len, const uint16_t* __restrict__ ll_rev,
                       const uint16_t* __restrict__ d_len, const uint16_t* __restrict__ d_rev,
                       int32_t* __restrict__ nbits, unsigned long long* __restrict__ vals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if (i < n_hdr) {
        nbits[i] = hdr_bits[i];
        vals[i] = (unsigned long long)(uint32_t)hdr_vals[i];
        return;
    }
    int t = i - n_hdr;
    if (t >= T) {  // EOB
        nbits[i] = (int32_t)ll_len[256];
        vals[i] = (unsigned long long)ll_rev[256];
        return;
    }
    int lc = tlcode[t];
    int lb = (int)ll_len[lc];
    unsigned long long v = (unsigned long long)ll_rev[lc];
    int nb = lb;
    int dc = (int)tdcode[t];
    if (dc >= 0) {
        int db = (int)d_len[dc];
        v |= ((unsigned long long)tlval[t]) << lb;
        v |= ((unsigned long long)d_rev[dc]) << (lb + (int)tleb[t]);
        v |= ((unsigned long long)tdval[t]) << (lb + (int)tleb[t] + db);
        nb = lb + (int)tleb[t] + db + (int)tdeb[t];
    }
    nbits[i] = nb;
    vals[i] = v;
}

__global__ void k_total(int M, const int32_t* __restrict__ offs,
                        const int32_t* __restrict__ nbits, int64_t* __restrict__ total) {
    if (threadIdx.x == 0) *total = (int64_t)offs[M - 1] + (int64_t)nbits[M - 1];
}

__global__ void k_scatter(int M, const int32_t* __restrict__ offs,
                          const unsigned long long* __restrict__ vals,
                          uint32_t* __restrict__ words) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    unsigned long long v = vals[i];
    if (v == 0ull) return;
    long long pos = (long long)offs[i];
    int w = (int)(pos >> 5);
    int sh = (int)(pos & 31);
    unsigned long long lo = v & 0xFFFFFFFFull;
    unsigned long long hi = v >> 32;
    unsigned long long a = lo << sh;
    uint32_t a0 = (uint32_t)(a & 0xFFFFFFFFull);
    uint32_t a1 = (uint32_t)(a >> 32);
    if (a0) atomicOr(&words[w], a0);
    if (a1) atomicOr(&words[w + 1], a1);
    if (hi) {
        unsigned long long b = hi << sh;
        uint32_t b0 = (uint32_t)(b & 0xFFFFFFFFull);
        uint32_t b1 = (uint32_t)(b >> 32);
        if (b0) atomicOr(&words[w + 1], b0);
        if (b1) atomicOr(&words[w + 2], b1);
    }
}

// ---------------------------------------------------------------------------
// Host: buffers persistentes (cada buffer com sua propria capacidade)
// ---------------------------------------------------------------------------
template <typename T>
struct Buf {
    T* p = nullptr;
    size_t cap = 0;
    int need(size_t n) {
        if (n == 0) return 0;
        if (n <= cap) return 0;
        if (p) cudaFree(p);
        p = nullptr;
        cap = 0;
        if (cudaMalloc((void**)&p, n * sizeof(T)) != cudaSuccess) return 1;
        cap = n;
        return 0;
    }
};

struct Scratch {
    Buf<uint8_t> in;
    Buf<int32_t> delta, cov, mlen, mdist, flag, scan;
    Buf<int32_t> starts, lens, dists;
    Buf<int32_t> tlcode, tlval, tdval;
    Buf<int8_t> tleb, tdcode, tdeb;
    Buf<int32_t> hist_ll, hist_d;
    Buf<unsigned long long> extra;
    Buf<int32_t> nbits, offs, hdr_vals, hdr_bits;
    Buf<unsigned long long> vals;
    Buf<uint32_t> words;
    Buf<uint16_t> ll_len, ll_rev, d_len, d_rev;
    Buf<int64_t> total;
    uint8_t* tmp = nullptr;
    size_t tmp_cap = 0;
};
static Scratch g;
static int g_T = 0;

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "[deflate_pack] CUDA erro %d (%s) em %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); cudaGetLastError(); return 1; } } while (0)

static int preparar_tmp(size_t precisa) {
    if (precisa <= g.tmp_cap) return 0;
    if (g.tmp) cudaFree(g.tmp);
    g.tmp = nullptr;
    g.tmp_cap = 0;
    if (cudaMalloc((void**)&g.tmp, precisa) != cudaSuccess) return 1;
    g.tmp_cap = precisa;
    return 0;
}

extern "C" {

GPURAR_EXPORT int gpurar_tokens_begin(const uint8_t* in, uint32_t n,
                                      const int32_t* starts, const int32_t* lens,
                                      const int32_t* dists, int32_t n_matches,
                                      int32_t* counts_ll, int32_t* counts_d,
                                      int64_t* extra_len, int64_t* extra_dist,
                                      int32_t* n_tokens) {
    if (!n_tokens) return 1;
    *n_tokens = 0;
    g_T = 0;
    if (counts_ll) for (int i = 0; i < 286; ++i) counts_ll[i] = 0;
    if (counts_d) for (int i = 0; i < 30; ++i) counts_d[i] = 0;
    if (extra_len) *extra_len = 0;
    if (extra_dist) *extra_dist = 0;
    if (!in || n == 0) return 0;

    int bloco = 256;
    int ni = (int)n;
    size_t np = (size_t)n + 1;
    if (g.in.need(n)) return 1;
    if (g.delta.need(np)) return 1;
    if (g.cov.need(np)) return 1;
    if (g.mlen.need(np)) return 1;
    if (g.mdist.need(np)) return 1;
    if (g.flag.need(np)) return 1;
    if (g.scan.need(np)) return 1;
    if (g.tlcode.need(np)) return 1;
    if (g.tlval.need(np)) return 1;
    if (g.tdval.need(np)) return 1;
    if (g.tleb.need(np)) return 1;
    if (g.tdcode.need(np)) return 1;
    if (g.tdeb.need(np)) return 1;
    if (g.hist_ll.need(286)) return 1;
    if (g.hist_d.need(30)) return 1;
    if (g.extra.need(2)) return 1;

    CUDA_OK(cudaMemcpy(g.in.p, in, n, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(g.delta.p, 0, np * sizeof(int32_t)));
    CUDA_OK(cudaMemset(g.mlen.p, 0, np * sizeof(int32_t)));
    k_zero_hist<<<1, 1>>>(g.hist_ll.p, g.hist_d.p, g.extra.p);
    CUDA_OK(cudaGetLastError());

    if (n_matches > 0 && starts && lens && dists) {
        size_t mn = (size_t)n_matches;
        if (g.starts.need(mn)) return 1;
        if (g.lens.need(mn)) return 1;
        if (g.dists.need(mn)) return 1;
        CUDA_OK(cudaMemcpy(g.starts.p, starts, mn * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.lens.p, lens, mn * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.dists.p, dists, mn * 4, cudaMemcpyHostToDevice));
        int gridm = (int)((mn + bloco - 1) / bloco);
        k_put_matches<<<gridm, bloco>>>(g.starts.p, g.lens.p, g.dists.p, (int)mn,
                                        g.delta.p, g.mlen.p, g.mdist.p);
        CUDA_OK(cudaGetLastError());
    }
    int gridn = (ni + bloco - 1) / bloco;
    // cobertura: soma inclusiva de delta (n+1)
    size_t b = 0;
    CUDA_OK(cub::DeviceScan::InclusiveSum(nullptr, b, g.delta.p, g.cov.p, ni + 1));
    if (preparar_tmp(b)) return 1;
    CUDA_OK(cub::DeviceScan::InclusiveSum(g.tmp, b, g.delta.p, g.cov.p, ni + 1));
    k_flag<<<gridn, bloco>>>(g.cov.p, g.mlen.p, ni, g.flag.p);
    CUDA_OK(cudaGetLastError());
    // indice do token por posicao
    b = 0;
    CUDA_OK(cub::DeviceScan::InclusiveSum(nullptr, b, g.flag.p, g.scan.p, ni));
    if (preparar_tmp(b)) return 1;
    CUDA_OK(cub::DeviceScan::InclusiveSum(g.tmp, b, g.flag.p, g.scan.p, ni));
    int T = 0;
    CUDA_OK(cudaMemcpy(&T, g.scan.p + (ni - 1), 4, cudaMemcpyDeviceToHost));
    k_emit<<<gridn, bloco>>>(g.in.p, ni, g.scan.p, g.mlen.p, g.mdist.p,
                             g.tlcode.p, g.tleb.p, g.tlval.p,
                             g.tdcode.p, g.tdeb.p, g.tdval.p,
                             g.hist_ll.p, g.hist_d.p, g.extra.p);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    if (counts_ll) CUDA_OK(cudaMemcpy(counts_ll, g.hist_ll.p, 286 * 4, cudaMemcpyDeviceToHost));
    if (counts_d) CUDA_OK(cudaMemcpy(counts_d, g.hist_d.p, 30 * 4, cudaMemcpyDeviceToHost));
    unsigned long long ex[2] = {0, 0};
    CUDA_OK(cudaMemcpy(ex, g.extra.p, 2 * 8, cudaMemcpyDeviceToHost));
    if (extra_len) *extra_len = (int64_t)ex[0];
    if (extra_dist) *extra_dist = (int64_t)ex[1];
    g_T = T;
    *n_tokens = T;
    return 0;
}

GPURAR_EXPORT int gpurar_pack_block(const int32_t* hdr_vals, const int32_t* hdr_bits,
                                    int32_t n_hdr, const uint16_t* ll_len,
                                    const uint16_t* ll_rev, const uint16_t* d_len,
                                    const uint16_t* d_rev, uint32_t* out_words,
                                    uint32_t cap_words, int64_t* total_bits,
                                    int32_t* n_words) {
    if (!total_bits || !n_words) return 1;
    *total_bits = 0;
    *n_words = 0;
    int T = g_T;
    int M = n_hdr + T + 1;
    int bloco = 256;
    if (M <= 1) return 1;  // sem tokens_begin valido
    if (!ll_len || !ll_rev || !d_len || !d_rev) return 1;
    if (g.nbits.need((size_t)M)) return 1;
    if (g.offs.need((size_t)M)) return 1;
    if (g.vals.need((size_t)M)) return 1;
    if (g.ll_len.need(288)) return 1;
    if (g.ll_rev.need(288)) return 1;
    if (g.d_len.need(32)) return 1;
    if (g.d_rev.need(32)) return 1;
    if (g.total.need(1)) return 1;
    if (n_hdr > 0) {
        if (!hdr_vals || !hdr_bits) return 1;
        if (g.hdr_vals.need((size_t)n_hdr)) return 1;
        if (g.hdr_bits.need((size_t)n_hdr)) return 1;
        CUDA_OK(cudaMemcpy(g.hdr_vals.p, hdr_vals, (size_t)n_hdr * 4, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(g.hdr_bits.p, hdr_bits, (size_t)n_hdr * 4, cudaMemcpyHostToDevice));
    }
    CUDA_OK(cudaMemcpy(g.ll_len.p, ll_len, 288 * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g.ll_rev.p, ll_rev, 288 * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g.d_len.p, d_len, 32 * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g.d_rev.p, d_rev, 32 * 2, cudaMemcpyHostToDevice));
    int gridM = (M + bloco - 1) / bloco;
    k_bits<<<gridM, bloco>>>(M, n_hdr, T, g.hdr_vals.p, g.hdr_bits.p,
                             g.tlcode.p, g.tleb.p, g.tlval.p,
                             g.tdcode.p, g.tdeb.p, g.tdval.p,
                             g.ll_len.p, g.ll_rev.p, g.d_len.p, g.d_rev.p,
                             g.nbits.p, g.vals.p);
    CUDA_OK(cudaGetLastError());
    size_t b = 0;
    CUDA_OK(cub::DeviceScan::ExclusiveSum(nullptr, b, g.nbits.p, g.offs.p, M));
    if (preparar_tmp(b)) return 1;
    CUDA_OK(cub::DeviceScan::ExclusiveSum(g.tmp, b, g.nbits.p, g.offs.p, M));
    k_total<<<1, 1>>>(M, g.offs.p, g.nbits.p, g.total.p);
    CUDA_OK(cudaGetLastError());
    int64_t total = 0;
    CUDA_OK(cudaMemcpy(&total, g.total.p, 8, cudaMemcpyDeviceToHost));
    int nw = (int)((total + 31) / 32);
    size_t nw_alloc = (size_t)nw + 4;
    if (g.words.need(nw_alloc)) return 1;
    CUDA_OK(cudaMemset(g.words.p, 0, nw_alloc * 4));
    k_scatter<<<gridM, bloco>>>(M, g.offs.p, g.vals.p, g.words.p);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    *total_bits = total;
    *n_words = nw;
    if ((size_t)nw > (size_t)cap_words) return 2;
    if (nw > 0 && out_words)
        CUDA_OK(cudaMemcpy(out_words, g.words.p, (size_t)nw * 4, cudaMemcpyDeviceToHost));
    return 0;
}

}  // extern "C"
