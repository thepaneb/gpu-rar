// Inflate (RFC 1951) nativo em CUDA: uma thread decodifica uma stream Deflate
// (entrada de ZIP / bloco independente). Robusto a stored, fixed e dynamic.
//
//   GPURAR_EXPORT int gpurar_inflate_batch(const uint8_t* comp_all,
//        const uint32_t* comp_off, const uint32_t* comp_len,
//        uint8_t* out_all, const uint32_t* out_off, const uint32_t* out_cap,
//        int32_t* written, int n_entries);
//
// Todas as arrays de entrada/saída são host. written[i] = bytes escritos ou
// código de erro negativo. Retorno 0 = ok; 1 = erro CUDA.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

#define MAXBITS 15
#define NLIT 9
#define NDIST 8

__constant__ uint16_t c_len_base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
__constant__ uint8_t c_len_extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                                        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
__constant__ uint16_t c_dist_base[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                                         257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                                         8193, 12289, 16385, 24577};
__constant__ uint8_t c_dist_extra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                                         7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
__constant__ uint8_t c_order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

struct BR {
    const uint8_t* p;
    const uint8_t* end;
    uint64_t buf;
    int cnt;
    int err;
};

// Reabastece ate ter >= 57 bits (ou acabar a stream); buffer de 64 bits.
__device__ __forceinline__ void br_fill(BR* br) {
    while (br->cnt <= 56 && br->p < br->end) {
        br->buf |= (uint64_t)(*br->p++) << br->cnt;
        br->cnt += 8;
    }
}

__device__ __forceinline__ uint32_t br_peek(BR* br, int n) {
    br_fill(br);
    return (uint32_t)(br->buf & ((1ULL << n) - 1ULL));
}

__device__ __forceinline__ void br_drop(BR* br, int n) {
    br->buf >>= n;
    br->cnt -= n;
}

__device__ __forceinline__ uint32_t br_bits(BR* br, int need) {
    if (need == 0) return 0;
    br_fill(br);
    if (br->cnt < need) {
        br->err = 1;
        return 0;
    }
    uint32_t v = (uint32_t)(br->buf & ((1ULL << need) - 1ULL));
    br->buf >>= need;
    br->cnt -= need;
    return v;
}

struct HB {
    int16_t count[MAXBITS + 1];
    int16_t symbol[288];
};

__device__ void hb_build(HB* h, const uint8_t* lengths, int n) {
    for (int i = 0; i <= MAXBITS; ++i) h->count[i] = 0;
    for (int i = 0; i < n; ++i) h->count[lengths[i]]++;
    h->count[0] = 0;
    int16_t offs[MAXBITS + 1];
    offs[1] = 0;
    for (int len = 1; len < MAXBITS; ++len) offs[len + 1] = (int16_t)(offs[len] + h->count[len]);
    for (int s = 0; s < n; ++s) {
        int l = lengths[s];
        if (l) h->symbol[offs[l]++] = (int16_t)s;
    }
}

__device__ int hb_decode(const HB* h, BR* br) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= MAXBITS; ++len) {
        code |= (int)br_bits(br, 1);
        if (br->err) return -1;
        int cnt = h->count[len];
        if (code < first + cnt) return h->symbol[index + (code - first)];
        index += cnt;
        first += cnt;
        first <<= 1;
        code <<= 1;
    }
    return -1;
}

// Tabela de lookahead de N bits: entrada = (len << 16) | simbolo (0 = codigo
// com mais de N bits -> fallback canonico hb_decode)
__device__ void build_lookup(const HB* h, uint32_t* tab, int N, int ntab) {
    for (int i = 0; i < ntab; ++i) tab[i] = 0;
    uint32_t code = 0;
    int idx = 0;
    for (int len = 1; len <= MAXBITS; ++len) {
        int cnt = h->count[len];
        for (int i = 0; i < cnt; ++i, ++idx) {
            int sym = h->symbol[idx];
            if (len <= N) {
                // peek: bit 0 = proximo bit da stream; o codigo Deflate e
                // MSB-first no stream -> indice = bits reversos + sufixo alto
                uint32_t rev = __brev(code) >> (32 - len);
                int rep = 1 << (N - len);
                uint32_t e = ((uint32_t)len << 16) | (uint32_t)sym;
                for (int j = 0; j < rep; ++j) tab[rev | ((uint32_t)j << len)] = e;
            }
            code++;
        }
        code <<= 1;
    }
}

__device__ __forceinline__ int fast_decode(const HB* h, const uint32_t* tab, int N, BR* br) {
    uint32_t e = tab[br_peek(br, N)];
    if (e) {
        br_drop(br, (int)(e >> 16));
        return (int)(e & 0xFFFFu);
    }
    return hb_decode(h, br);
}

__global__ void inflate_kernel(const uint8_t* __restrict__ comp_all,
                               const uint32_t* __restrict__ comp_off,
                               const uint32_t* __restrict__ comp_len,
                               uint8_t* __restrict__ out_all,
                               const uint32_t* __restrict__ out_off,
                               const uint32_t* __restrict__ out_cap,
                               int32_t* __restrict__ written, int n) {
    __shared__ HB s_fix_lit;
    __shared__ HB s_fix_dist;
    __shared__ uint32_t s_tab_lit[1 << NLIT];
    __shared__ uint32_t s_tab_dist[1 << NDIST];
    if (threadIdx.x == 0) {
        uint8_t tl[288];
        int i;
        for (i = 0; i < 144; ++i) tl[i] = 8;
        for (; i < 256; ++i) tl[i] = 9;
        for (; i < 280; ++i) tl[i] = 7;
        for (; i < 288; ++i) tl[i] = 8;
        hb_build(&s_fix_lit, tl, 288);
        for (i = 0; i < 30; ++i) tl[i] = 5;
        hb_build(&s_fix_dist, tl, 30);
        build_lookup(&s_fix_lit, s_tab_lit, NLIT, 1 << NLIT);
        build_lookup(&s_fix_dist, s_tab_dist, NDIST, 1 << NDIST);
    }
    __syncthreads();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    const uint8_t* src = comp_all + comp_off[tid];
    uint32_t clen = comp_len[tid];
    uint8_t* out = out_all + out_off[tid];
    uint32_t cap = out_cap[tid];
    BR br;
    br.p = src;
    br.end = src + clen;
    br.buf = 0;
    br.cnt = 0;
    br.err = 0;
    uint32_t opos = 0;
    int status = 0;
    HB lit, dist, hcl;
    uint8_t lengths[320];
    uint8_t cl[19];
    uint32_t tlit[1 << NLIT];
    uint32_t tdist[1 << NDIST];
    // ponteiros para as tabelas do bloco atual (fixed em shared; dynamic em local)
    const HB* hlit = &s_fix_lit;
    const HB* hdist = &s_fix_dist;
    const uint32_t* tabl = s_tab_lit;
    const uint32_t* tabd = s_tab_dist;

    for (;;) {
        int bfinal = (int)br_bits(&br, 1);
        int btype = (int)br_bits(&br, 2);
        if (br.err) { status = -1; break; }
        if (btype == 0) {
            int skip = br.cnt & 7;
            br.buf >>= skip;
            br.cnt -= skip;
            uint32_t len = br_bits(&br, 16);
            uint32_t nlen = br_bits(&br, 16);
            if (br.err) { status = -1; break; }
            if (((len ^ 0xFFFFu) & 0xFFFFu) != (nlen & 0xFFFFu)) { status = -2; break; }
            if (opos + len > cap) { status = -3; break; }
            for (uint32_t i = 0; i < len; ++i) out[opos++] = (uint8_t)br_bits(&br, 8);
            if (br.err) { status = -1; break; }
        } else if (btype == 1 || btype == 2) {
            if (btype == 1) {
                // tabelas fixas ja estao em shared (construidas 1x por bloco)
                hlit = &s_fix_lit;
                hdist = &s_fix_dist;
                tabl = s_tab_lit;
                tabd = s_tab_dist;
            } else {
                int hlit_dyn = (int)br_bits(&br, 5) + 257;
                int hdist_dyn = (int)br_bits(&br, 5) + 1;
                int hclen = (int)br_bits(&br, 4) + 4;
                if (br.err || hlit_dyn > 286 || hdist_dyn > 30) { status = -4; break; }
                for (int i = 0; i < 19; ++i) cl[i] = 0;
                for (int i = 0; i < hclen; ++i) cl[c_order[i]] = (uint8_t)br_bits(&br, 3);
                if (br.err) { status = -1; break; }
                hb_build(&hcl, cl, 19);
                int total = hlit_dyn + hdist_dyn;
                int idx = 0;
                while (idx < total) {
                    int s = hb_decode(&hcl, &br);
                    if (s < 0) { status = -5; break; }
                    if (s < 16) {
                        lengths[idx++] = (uint8_t)s;
                    } else {
                        uint8_t val = 0;
                        int rep;
                        if (s == 16) {
                            if (idx == 0) { status = -6; break; }
                            val = lengths[idx - 1];
                            rep = 3 + (int)br_bits(&br, 2);
                        } else if (s == 17) {
                            rep = 3 + (int)br_bits(&br, 3);
                        } else {
                            rep = 11 + (int)br_bits(&br, 7);
                        }
                        if (idx + rep > total) { status = -6; break; }
                        for (int j = 0; j < rep; ++j) lengths[idx++] = val;
                    }
                }
                if (status) break;
                hb_build(&lit, lengths, hlit_dyn);
                hb_build(&dist, lengths + hlit_dyn, hdist_dyn);
                build_lookup(&lit, tlit, NLIT, 1 << NLIT);
                build_lookup(&dist, tdist, NDIST, 1 << NDIST);
                hlit = &lit;
                hdist = &dist;
                tabl = tlit;
                tabd = tdist;
            }
            for (;;) {
                int sym = fast_decode(hlit, tabl, NLIT, &br);
                if (sym < 0) { status = -7; break; }
                if (sym < 256) {
                    if (opos >= cap) { status = -3; break; }
                    out[opos++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    if (sym > 285) { status = -8; break; }
                    int li = sym - 257;
                    int len = (int)c_len_base[li] + (int)br_bits(&br, c_len_extra[li]);
                    int ds = fast_decode(hdist, tabd, NDIST, &br);
                    if (ds < 0 || ds > 29) { status = -9; break; }
                    int d = (int)c_dist_base[ds] + (int)br_bits(&br, c_dist_extra[ds]);
                    if (br.err) { status = -1; break; }
                    if ((uint32_t)d > opos) { status = -10; break; }
                    if (opos + (uint32_t)len > cap) { status = -3; break; }
                    for (int k = 0; k < len; ++k) {
                        out[opos] = out[opos - d];
                        opos++;
                    }
                }
            }
            if (status) break;
        } else {
            status = -11;
            break;
        }
        if (bfinal) break;
    }
    written[tid] = status ? status : (int32_t)opos;
}

// ---------------------------------------------------------------------------
// Host wrapper com buffers persistentes
// ---------------------------------------------------------------------------
static uint8_t* g_comp = nullptr; size_t g_comp_cap = 0;
static uint8_t* g_out = nullptr; size_t g_out_cap = 0;
static uint32_t* g_coff = nullptr; size_t g_coff_cap = 0;
static uint32_t* g_clen = nullptr; size_t g_clen_cap = 0;
static uint32_t* g_ooff = nullptr; size_t g_ooff_cap = 0;
static uint32_t* g_ocap = nullptr; size_t g_ocap_cap = 0;
static int32_t* g_written = nullptr; size_t g_written_cap = 0;

static int crescer(void** p, size_t* cap, size_t precisa) {
    if (precisa <= *cap) return 0;
    if (*p) cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    if (cudaMalloc(p, precisa) != cudaSuccess) return 1;
    *cap = precisa;
    return 0;
}

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "[inflate_native] CUDA erro %d (%s) em %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); cudaGetLastError(); return 1; } } while (0)

extern "C" {

GPURAR_EXPORT int gpurar_inflate_batch(const uint8_t* comp_all,
                                       const uint32_t* comp_off, const uint32_t* comp_len,
                                       uint8_t* out_all, const uint32_t* out_off,
                                       const uint32_t* out_cap, int32_t* written, int n) {
    if (n <= 0) return 0;
    size_t comp_total = 0;
    for (int i = 0; i < n; ++i) {
        size_t fim = (size_t)comp_off[i] + comp_len[i];
        if (fim > comp_total) comp_total = fim;
    }
    size_t out_total = (size_t)out_off[n - 1] + out_cap[n - 1];
    if (crescer((void**)&g_comp, &g_comp_cap, comp_total ? comp_total : 1)) return 1;
    if (crescer((void**)&g_out, &g_out_cap, out_total ? out_total : 1)) return 1;
    if (crescer((void**)&g_coff, &g_coff_cap, (size_t)n * 4)) return 1;
    if (crescer((void**)&g_clen, &g_clen_cap, (size_t)n * 4)) return 1;
    if (crescer((void**)&g_ooff, &g_ooff_cap, (size_t)n * 4)) return 1;
    if (crescer((void**)&g_ocap, &g_ocap_cap, (size_t)n * 4)) return 1;
    if (crescer((void**)&g_written, &g_written_cap, (size_t)n * 4)) return 1;
    CUDA_OK(cudaMemcpy(g_comp, comp_all, comp_total, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_coff, comp_off, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_clen, comp_len, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_ooff, out_off, (size_t)n * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_ocap, out_cap, (size_t)n * 4, cudaMemcpyHostToDevice));
    int grid = (n + 63) / 64;
    inflate_kernel<<<grid, 64>>>(g_comp, g_coff, g_clen, g_out, g_ooff, g_ocap, g_written, n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(out_all, g_out, out_total, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(written, g_written, (size_t)n * 4, cudaMemcpyDeviceToHost));
    return 0;
}

}  // extern "C"
