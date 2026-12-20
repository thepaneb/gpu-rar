// rANS nativo em CUDA para o gpu-rar (kernel dedicado, v3).
//
// Modelo estatico de ordem 0 (alfabeto de bytes, M = 4096). Cada lane rANS
// e uma thread que processa um bloco contiguo de B bytes, do fim para o
// comeco, emitindo bytes de renormalizacao para o seu proprio buffer; o
// decoder le os bytes do fim para o comeco.
//
// v3 (decode/encode latency-bound):
//   - K estados rANS intercalados por lane/thread (ILP K): o simbolo na
//     posicao pos usa o estado k = pos % K; encoder percorre pos de cima
//     para baixo em grupos de K, decoder de baixo para cima em grupos de K
//     (k sempre compile-time) - K cadeias independentes em voo por thread
//   - decode: tabela de slots EMPACOTADA em 32 bits por entrada
//     (s | (f-1)<<8 | C<<20) -> um unico load em shared por simbolo
//   - renormalizacao DESENROLADA (2 passos predicados, sem laco)
//   - encode: fc = (f-1) | C<<12 e magic em arrays shared separados (dois
//     loads independentes); reciproco com __umulhi + correcao
//   - tabelas em shared memory; compactacao em kernel; buffers persistentes
//   - K escolhido na compressao (default 4) e gravado no blob
//
// Formato do blob:
//   n u64 | B u32 | T u32 | K u32 | f[256] u16 | offs[T+1] u32
//   | states[T*K] u32 | payload
//
// API C (ctypes):
//   int gpurar_rans_compress(const uint8_t* in, size_t n, uint8_t* out,
//                            size_t out_cap, size_t* out_len,
//                            uint32_t B_hint, uint32_t K_hint);
//   int gpurar_rans_decompress(const uint8_t* blob, size_t blob_len,
//                              uint8_t* out, size_t out_cap, size_t* n_out);
//   unsigned long long gpurar_rans_uncompressed_size(const uint8_t* blob, size_t blob_len);
//   void gpurar_rans_timings(double* comp_ms, double* decomp_ms);
// Retorno: 0 = ok; 1 = CUDA; 2 = buffer pequeno; 3 = formato invalido.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <vector>

#define K_BITS 12
#define M_SZ (1u << K_BITS)
#define RANS_L (1u << 23)
#define MAX_BYTES_PER_SYMBOL 2

#ifdef _WIN32
#define GPURAR_EXPORT __declspec(dllexport)
#else
#define GPURAR_EXPORT __attribute__((visibility("default")))
#endif

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
__global__ void hist_kernel(const uint8_t* __restrict__ in, size_t n,
                            uint32_t* __restrict__ counts) {
    __shared__ uint32_t sm[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sm[i] = 0;
    __syncthreads();
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) atomicAdd(&sm[in[i]], 1u);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        if (sm[i]) atomicAdd(&counts[i], sm[i]);
}

// Corpo do encode para uma posicao (usado no laco principal sem guarda)
#define ENC_STEP(POS, XV)                                                       \
    do {                                                                        \
        uint32_t s_ = inb[POS];                                                 \
        uint32_t e_ = s_fc[s_];                                                 \
        uint32_t fs_ = (e_ & 0xFFFu) + 1u;                                      \
        uint32_t Cs_ = e_ >> 12;                                                \
        uint32_t m_ = s_m[s_];                                                  \
        uint32_t xv_ = (XV);                                                    \
        uint32_t xmax_ = xmax_factor * fs_;                                     \
        if (xv_ >= xmax_) {                                                     \
            dstb[c] = (uint8_t)xv_;                                             \
            c++;                                                                \
            xv_ >>= 8;                                                          \
            if (xv_ >= xmax_) {                                                 \
                dstb[c] = (uint8_t)xv_;                                         \
                c++;                                                            \
                xv_ >>= 8;                                                      \
            }                                                                   \
        }                                                                       \
        uint32_t q_ = __umulhi(xv_, m_);                                        \
        int32_t rem_ = (int32_t)(xv_ - q_ * fs_);                               \
        if (rem_ < 0) {                                                         \
            q_--;                                                               \
            rem_ += (int32_t)fs_;                                               \
        } else if ((uint32_t)rem_ >= fs_) {                                     \
            q_++;                                                               \
            rem_ -= (int32_t)fs_;                                               \
        }                                                                       \
        (XV) = (q_ << K_BITS) + (uint32_t)rem_ + Cs_;                           \
    } while (0)

template <int K>
__global__ void rans_encode_kernel(
    const uint8_t* __restrict__ in, size_t n, uint32_t B,
    const uint32_t* __restrict__ fc, const uint32_t* __restrict__ magic,
    uint8_t* __restrict__ lane_buf, uint32_t lane_stride,
    uint32_t* __restrict__ cnt, uint32_t* __restrict__ states) {
    __shared__ uint32_t s_fc[256];
    __shared__ uint32_t s_m[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        s_fc[i] = fc[i];
        s_m[i] = magic[i];
    }
    __syncthreads();
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = (size_t)tid * B;
    if (base >= n) {
        cnt[tid] = 0;
#pragma unroll
        for (int k = 0; k < K; ++k) states[(size_t)tid * K + k] = RANS_L;
        return;
    }
    uint32_t len = (uint32_t)((n - base < (size_t)B) ? (n - base) : (size_t)B);
    uint32_t x[K];
#pragma unroll
    for (int k = 0; k < K; ++k) x[k] = RANS_L;
    uint8_t* dstb = lane_buf + (size_t)tid * lane_stride;
    uint32_t c = 0;
    const uint32_t xmax_factor = (RANS_L >> K_BITS) << 8;
    const uint8_t* inb = in + base;
    const uint32_t full = len / K;
    // grupo parcial no topo (posicoes len-1 .. full*K), de cima para baixo
#pragma unroll
    for (int k = K - 1; k >= 0; --k) {
        uint32_t pos = full * K + k;
        if (pos < len) ENC_STEP(pos, x[k]);
    }
    // grupos completos de K, de cima para baixo; k = pos % K
    for (int64_t g = (int64_t)full - 1; g >= 0; --g) {
#pragma unroll
        for (int k = K - 1; k >= 0; --k) {
            uint32_t pos = (uint32_t)g * K + k;
            ENC_STEP(pos, x[k]);
        }
    }
    cnt[tid] = c;
#pragma unroll
    for (int k = 0; k < K; ++k) states[(size_t)tid * K + k] = x[k];
}

// Corpo do decode para uma posicao (estado k) - renormalizacao sem branch:
// carrega o byte candidato (indice limitado) e usa select; p so avanca se preciso.
#define DEC_STEP(KPOS, RPOS, XV)                                                \
    do {                                                                        \
        uint32_t xv_ = (XV);                                                    \
        uint32_t slotv_ = xv_ & (M_SZ - 1);                                     \
        uint32_t e_ = s_tab[slotv_];  /* s | (f-1)<<8 | C<<20 */                \
        uint32_t s_ = e_ & 0xFFu;                                               \
        uint32_t fs_ = ((e_ >> 8) & 0xFFFu) + 1u;                               \
        uint32_t Cs_ = e_ >> 20;                                                \
        xv_ = fs_ * (xv_ >> K_BITS) + slotv_ - Cs_;                             \
        int n1_ = xv_ < RANS_L;                                                 \
        int i1_ = p > 0 ? p - 1 : 0;                                            \
        xv_ = n1_ ? ((xv_ << 8) | (uint32_t)src[i1_]) : xv_;                    \
        p -= n1_;                                                               \
        int n2_ = xv_ < RANS_L;                                                 \
        int i2_ = p > 0 ? p - 1 : 0;                                            \
        xv_ = n2_ ? ((xv_ << 8) | (uint32_t)src[i2_]) : xv_;                    \
        p -= n2_;                                                               \
        (XV) = xv_;                                                             \
        dst[(RPOS)] = (uint8_t)s_;                                              \
    } while (0)

template <int K>
__global__ void rans_decode_kernel(
    const uint8_t* __restrict__ payload, const uint32_t* __restrict__ offs,
    const uint32_t* __restrict__ states, const uint32_t* __restrict__ tab,
    uint32_t B, size_t n, uint8_t* __restrict__ out) {
    __shared__ uint32_t s_tab[M_SZ];
    for (int i = threadIdx.x; i < (int)M_SZ; i += blockDim.x) s_tab[i] = tab[i];
    __syncthreads();
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = (size_t)tid * B;
    if (base >= n) return;
    uint32_t len = (uint32_t)((n - base < (size_t)B) ? (n - base) : (size_t)B);
    uint32_t x[K];
#pragma unroll
    for (int k = 0; k < K; ++k) x[k] = states[(size_t)tid * K + k];
    const uint8_t* src = payload + offs[tid];
    int p = (int)(offs[tid + 1] - offs[tid]);
    uint8_t* dst = out + base;
    const uint32_t full = len / K;
    for (uint32_t g = 0; g < full; ++g) {
        uint32_t rbase = g * K;
#pragma unroll
        for (int k = 0; k < K; ++k) DEC_STEP(k, rbase + (uint32_t)k, x[k]);
    }
    // cauda (posicoes full*K .. len-1)
#pragma unroll
    for (int k = 0; k < K; ++k) {
        uint32_t r = full * K + (uint32_t)k;
        if (r < len) DEC_STEP(k, r, x[k]);
    }
}

__global__ void compact_kernel(const uint8_t* __restrict__ lane_buf, uint32_t stride,
                               const uint32_t* __restrict__ cnt,
                               const uint32_t* __restrict__ offs,
                               uint8_t* __restrict__ out, uint32_t T) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    uint32_t c = cnt[t];
    const uint8_t* src = lane_buf + (size_t)t * stride;
    uint8_t* dst = out + offs[t];
    uint32_t i = 0;
    for (; i + 4 <= c; i += 4) {
        dst[i] = src[i];
        dst[i + 1] = src[i + 1];
        dst[i + 2] = src[i + 2];
        dst[i + 3] = src[i + 3];
    }
    for (; i < c; ++i) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// Modelo (host)
// ---------------------------------------------------------------------------
struct Modelo {
    uint16_t f16[256];
    uint32_t fc[256];      // (f-1) | (C << 12)   [encode]
    uint32_t magic[256];   // ceil(2^32 / f)      [encode]
    uint32_t tab[M_SZ];    // s | (f-1)<<8 | C<<20 [decode]
};

static void montar_modelo(const uint32_t counts[256], uint64_t n, Modelo& m) {
    uint32_t f[256] = {0};
    double resto[256] = {0};
    for (int s = 0; s < 256; ++s) {
        if (counts[s] == 0) continue;
        double ex = (double)counts[s] * (double)M_SZ / (double)n;
        uint32_t v = (uint32_t)ex;
        if (v < 1) v = 1;
        f[s] = v;
        resto[s] = ex - (double)v;
    }
    uint32_t soma = 0;
    for (int s = 0; s < 256; ++s) soma += f[s];
    while (soma < M_SZ) {  // sobra: maiores restos primeiro
        int melhor = -1;
        for (int s = 0; s < 256; ++s)
            if (counts[s] && (melhor < 0 || resto[s] > resto[melhor])) melhor = s;
        if (melhor < 0) break;
        f[melhor]++;
        resto[melhor] = -1.0 - resto[melhor];
        soma++;
    }
    while (soma > M_SZ) {  // excesso: tira de quem tem f > 1
        int melhor = -1;
        for (int s = 0; s < 256; ++s)
            if (f[s] > 1 && (melhor < 0 || f[s] > f[melhor])) melhor = s;
        if (melhor < 0) break;
        f[melhor]--;
        soma--;
    }
    uint32_t c = 0;
    for (int s = 0; s < 256; ++s) {
        uint32_t fs = f[s];
        m.f16[s] = (uint16_t)fs;
        if (fs == 0) {
            m.fc[s] = 0;
            m.magic[s] = 0;
            continue;
        }
        m.fc[s] = (fs - 1u) | (c << 12);
        m.magic[s] = (fs == 1u) ? 0xFFFFFFFFu
                                : (uint32_t)(((1ULL << 32) + fs - 1) / fs);
        uint32_t packed = (uint32_t)s | ((fs - 1u) << 8) | (c << 20);
        for (uint32_t k = 0; k < fs; ++k) m.tab[c + k] = packed;
        c += fs;
    }
}

static inline uint32_t escolher_B(size_t n, uint32_t hint) {
    if (hint) return hint;
    // alvo ~8192 lanes (64 blocos de 128 threads): ocupacao boa; minimo de
    // 512 bytes/lane limita o overhead do cabecalho (2+4K bytes/lane) em
    // dados pequenos.
    uint64_t b = ((uint64_t)n + 8191) / 8192;
    if (b < 512) b = 512;
    return (uint32_t)b;
}

static inline int normalizar_K(uint32_t k_hint) {
    if (k_hint == 0) return 2;  // default: K=2 (ILP quase maximo, cabecalho menor)
    if (k_hint <= 1) return 1;
    if (k_hint == 2) return 2;
    if (k_hint <= 4) return 4;
    return 8;
}

// ---------------------------------------------------------------------------
// Buffers persistentes + timers
// ---------------------------------------------------------------------------
struct Scratch {
    uint8_t* in = nullptr; size_t in_cap = 0;
    uint8_t* lane = nullptr; size_t lane_cap = 0;
    uint8_t* compact = nullptr; size_t compact_cap = 0;
    uint8_t* out = nullptr; size_t out_cap = 0;
    uint8_t* pay = nullptr; size_t pay_cap = 0;
    uint32_t* counts = nullptr;
    uint32_t* fc = nullptr;
    uint32_t* magic = nullptr;
    uint32_t* tab = nullptr;
    uint32_t* cnt = nullptr; size_t cnt_cap = 0;
    uint32_t* states = nullptr; size_t st_cap = 0;
    uint32_t* offs = nullptr; size_t off_cap = 0;
};
static Scratch g_s;
static std::vector<uint32_t> g_h_cnt, g_h_states, g_h_offs;
static double g_t_comp[6] = {0}, g_t_dec[6] = {0};

#define CUDA_OK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "[rans_native] CUDA erro %d (%s) em %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); cudaGetLastError(); return 1; } } while (0)

static int crescer(void** p, size_t* cap, size_t precisa) {
    if (precisa <= *cap) return 0;
    if (*p) cudaFree(*p);
    *p = nullptr;
    *cap = 0;
    if (cudaMalloc(p, precisa) != cudaSuccess) return 1;
    *cap = precisa;
    return 0;
}

static int scratch_init() {
    if (g_s.counts) return 0;
    if (cudaMalloc(&g_s.counts, 256 * 4) != cudaSuccess) return 1;
    if (cudaMalloc(&g_s.fc, 256 * 4) != cudaSuccess) return 1;
    if (cudaMalloc(&g_s.magic, 256 * 4) != cudaSuccess) return 1;
    if (cudaMalloc(&g_s.tab, M_SZ * 4) != cudaSuccess) return 1;
    return 0;
}

static inline double agora_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

static Modelo g_modelo;  // escalar estatico (host), evita 20KB na pilha

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------
extern "C" {

GPURAR_EXPORT unsigned long long gpurar_rans_uncompressed_size(const uint8_t* blob, size_t blob_len) {
    if (!blob || blob_len < 20) return 0ULL;
    uint64_t n = 0;
    std::memcpy(&n, blob, 8);
    return (unsigned long long)n;
}

GPURAR_EXPORT void gpurar_rans_timings(double* comp_ms, double* decomp_ms) {
    for (int i = 0; i < 6; ++i) {
        if (comp_ms) comp_ms[i] = g_t_comp[i];
        if (decomp_ms) decomp_ms[i] = g_t_dec[i];
    }
}

// fases comp: 0 h2d+hist+modelo, 1 encode kernel, 2 compactacao, 3 d2h+host, 4 total
// fases dec:  0 h2d+tabelas, 1 decode kernel, 2 d2h, 3 total
GPURAR_EXPORT int gpurar_rans_compress(const uint8_t* in, size_t n, uint8_t* out,
                                       size_t out_cap, size_t* out_len,
                                       uint32_t B_hint, uint32_t K_hint) {
    if (!out_len) return 3;
    *out_len = 0;
    if (n == 0) {
        if (out_cap < 20) return 2;
        uint64_t z = 0; uint32_t bz = 0, tz = 0, kz = 0;
        std::memcpy(out, &z, 8); std::memcpy(out + 8, &bz, 4);
        std::memcpy(out + 12, &tz, 4); std::memcpy(out + 16, &kz, 4);
        *out_len = 20;
        return 0;
    }
    if (n > 0xFFFFFFFFull) return 3;
    if (scratch_init()) return 1;
    const uint32_t B = escolher_B(n, B_hint);
    const uint32_t T = (uint32_t)((n + B - 1) / B);
    const int K = normalizar_K(K_hint);
    const uint32_t lane_stride = B * MAX_BYTES_PER_SYMBOL + 8;
    double t0 = agora_ms();

    if (crescer((void**)&g_s.in, &g_s.in_cap, n)) return 1;
    if (crescer((void**)&g_s.lane, &g_s.lane_cap, (size_t)T * lane_stride)) return 1;
    if (crescer((void**)&g_s.cnt, &g_s.cnt_cap, (size_t)T * 4)) return 1;
    if (crescer((void**)&g_s.states, &g_s.st_cap, (size_t)T * K * 4)) return 1;
    if (crescer((void**)&g_s.offs, &g_s.off_cap, (size_t)(T + 1) * 4)) return 1;

    CUDA_OK(cudaMemcpy(g_s.in, in, n, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(g_s.counts, 0, 256 * 4));
    int hb = (int)((n + 8191) / 8192);
    if (hb > 1024) hb = 1024;
    if (hb < 1) hb = 1;
    hist_kernel<<<hb, 256>>>(g_s.in, n, g_s.counts);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());

    uint32_t counts[256];
    CUDA_OK(cudaMemcpy(counts, g_s.counts, 256 * 4, cudaMemcpyDeviceToHost));
    montar_modelo(counts, (uint64_t)n, g_modelo);
    CUDA_OK(cudaMemcpy(g_s.fc, g_modelo.fc, 256 * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_s.magic, g_modelo.magic, 256 * 4, cudaMemcpyHostToDevice));
    double t1 = agora_ms();

    uint32_t threads = T, bloco = 128;
    uint32_t grid = (threads + bloco - 1) / bloco;
    switch (K) {
        case 1: rans_encode_kernel<1><<<grid, bloco>>>(g_s.in, n, B, g_s.fc, g_s.magic, g_s.lane, lane_stride, g_s.cnt, g_s.states); break;
        case 2: rans_encode_kernel<2><<<grid, bloco>>>(g_s.in, n, B, g_s.fc, g_s.magic, g_s.lane, lane_stride, g_s.cnt, g_s.states); break;
        case 4: rans_encode_kernel<4><<<grid, bloco>>>(g_s.in, n, B, g_s.fc, g_s.magic, g_s.lane, lane_stride, g_s.cnt, g_s.states); break;
        default: rans_encode_kernel<8><<<grid, bloco>>>(g_s.in, n, B, g_s.fc, g_s.magic, g_s.lane, lane_stride, g_s.cnt, g_s.states); break;
    }
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    double t2 = agora_ms();

    g_h_cnt.resize(T);
    CUDA_OK(cudaMemcpy(g_h_cnt.data(), g_s.cnt, (size_t)T * 4, cudaMemcpyDeviceToHost));
    g_h_offs.resize(T + 1);
    uint32_t acc = 0;
    for (uint32_t t = 0; t < T; ++t) { g_h_offs[t] = acc; acc += g_h_cnt[t]; }
    g_h_offs[T] = acc;
    CUDA_OK(cudaMemcpy(g_s.offs, g_h_offs.data(), (size_t)(T + 1) * 4, cudaMemcpyHostToDevice));
    if (crescer((void**)&g_s.compact, &g_s.compact_cap, acc ? acc : 1)) return 1;
    compact_kernel<<<(T + 127) / 128, 128>>>(g_s.lane, lane_stride, g_s.cnt, g_s.offs, g_s.compact, T);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    double t3 = agora_ms();

    size_t off_bytes = (size_t)(T + 1) * 4, st_bytes = (size_t)T * K * 4;
    size_t header = 20 + 256 * 2 + off_bytes + st_bytes;
    size_t total = header + (size_t)acc;
    if (total > out_cap) { *out_len = total; return 2; }
    uint64_t nn = n; uint32_t BB = B, TT = T, KK = (uint32_t)K;
    std::memcpy(out, &nn, 8);
    std::memcpy(out + 8, &BB, 4);
    std::memcpy(out + 12, &TT, 4);
    std::memcpy(out + 16, &KK, 4);
    std::memcpy(out + 20, g_modelo.f16, 256 * 2);
    std::memcpy(out + 20 + 512, g_h_offs.data(), off_bytes);
    CUDA_OK(cudaMemcpy(out + 20 + 512 + off_bytes, g_s.states, st_bytes, cudaMemcpyDeviceToHost));
    if (acc) CUDA_OK(cudaMemcpy(out + header, g_s.compact, acc, cudaMemcpyDeviceToHost));
    double t4 = agora_ms();
    *out_len = total;

    g_t_comp[0] = t1 - t0;  // h2d + histograma + modelo
    g_t_comp[1] = t2 - t1;  // encode kernel + sync
    g_t_comp[2] = t3 - t2;  // cnt d2h + offs + compactacao kernel
    g_t_comp[3] = t4 - t3;  // d2h (states + payload) + montagem do blob
    g_t_comp[4] = t4 - t0;  // total interno
    return 0;
}

GPURAR_EXPORT int gpurar_rans_decompress(const uint8_t* blob, size_t blob_len, uint8_t* out,
                                         size_t out_cap, size_t* n_out) {
    if (!n_out) return 3;
    *n_out = 0;
    if (!blob || blob_len < 20) return 3;
    uint64_t n = 0; uint32_t B = 0, T = 0, Kk = 0;
    std::memcpy(&n, blob, 8);
    std::memcpy(&B, blob + 8, 4);
    std::memcpy(&T, blob + 12, 4);
    std::memcpy(&Kk, blob + 16, 4);
    if (n == 0) { *n_out = 0; return 0; }
    if (n > out_cap) return 2;
    const int K = normalizar_K(Kk);
    size_t need = 20 + 256 * 2 + (size_t)(T + 1) * 4 + (size_t)T * K * 4;
    if (blob_len < need) return 3;
    if (scratch_init()) return 1;
    const uint8_t* p = blob + 20;
    std::memcpy(g_modelo.f16, p, 256 * 2);
    p += 256 * 2;
    const uint8_t* p_offs = p;
    p += (size_t)(T + 1) * 4;
    const uint8_t* p_states = p;
    p += (size_t)T * K * 4;
    const uint8_t* p_pay = p;
    size_t pay_len = blob_len - need;

    for (int s = 0; s < 256; ++s) {
        uint32_t fs = g_modelo.f16[s];
        g_modelo.magic[s] = (fs == 0) ? 0
            : (fs == 1u ? 0xFFFFFFFFu : (uint32_t)(((1ULL << 32) + fs - 1) / fs));
    }
    double t0 = agora_ms();
    if (crescer((void**)&g_s.pay, &g_s.pay_cap, pay_len ? pay_len : 1)) return 1;
    if (crescer((void**)&g_s.out, &g_s.out_cap, n)) return 1;
    if (crescer((void**)&g_s.offs, &g_s.off_cap, (size_t)(T + 1) * 4)) return 1;
    if (crescer((void**)&g_s.states, &g_s.st_cap, (size_t)T * K * 4)) return 1;
    // reconstruir a tabela de slots empacotada a partir de f (no host)
    {
        uint32_t c = 0;
        for (int s = 0; s < 256; ++s) {
            uint32_t fs = g_modelo.f16[s];
            if (!fs) continue;
            uint32_t packed = (uint32_t)s | ((fs - 1u) << 8) | (c << 20);
            for (uint32_t k = 0; k < fs; ++k) g_modelo.tab[c + k] = packed;
            c += fs;
        }
    }
    CUDA_OK(cudaMemcpy(g_s.pay, p_pay, pay_len, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_s.offs, p_offs, (size_t)(T + 1) * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_s.states, p_states, (size_t)T * K * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(g_s.tab, g_modelo.tab, M_SZ * 4, cudaMemcpyHostToDevice));
    double t1 = agora_ms();

    uint32_t bloco = 128;
    uint32_t grid = (T + bloco - 1) / bloco;
    switch (K) {
        case 1: rans_decode_kernel<1><<<grid, bloco>>>(g_s.pay, g_s.offs, g_s.states, g_s.tab, B, (size_t)n, g_s.out); break;
        case 2: rans_decode_kernel<2><<<grid, bloco>>>(g_s.pay, g_s.offs, g_s.states, g_s.tab, B, (size_t)n, g_s.out); break;
        case 4: rans_decode_kernel<4><<<grid, bloco>>>(g_s.pay, g_s.offs, g_s.states, g_s.tab, B, (size_t)n, g_s.out); break;
        default: rans_decode_kernel<8><<<grid, bloco>>>(g_s.pay, g_s.offs, g_s.states, g_s.tab, B, (size_t)n, g_s.out); break;
    }
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    double t2 = agora_ms();
    CUDA_OK(cudaMemcpy(out, g_s.out, n, cudaMemcpyDeviceToHost));
    double t3 = agora_ms();
    *n_out = (size_t)n;

    g_t_dec[0] = t1 - t0;  // h2d + tabelas
    g_t_dec[1] = t2 - t1;  // decode kernel + sync
    g_t_dec[2] = t3 - t2;  // d2h
    g_t_dec[3] = t3 - t0;  // total
    return 0;
}

}  // extern "C"
