// Implementacao dos codecs livres da Fase 6 (Onda 0) + registro/capacidades.
// Incluido dentro do namespace anonimo de gpurar_core.cpp (que tambem e
// incluido por gpurar_cuda.cu), reaproveitando Vec/Reader/GPURAR_MAX_CHUNK.
//
// Codecs implementados nesta onda:
//   12 RLE      PackBits (compativel com PackBits classico)
//   13 LZSS     janela 4 KiB, match 3..18, flag MSB (formato proprio)
//   14 LZW      9..16 bits MSB-first, clear=256/end=257 (formato proprio;
//               o container Unix .Z fica para a Onda 4)
//   15 LZRW     LZRW1-like: janela 4 KiB, controle 16 bits (formato proprio)
//   16 LZP      contexto de 4 bytes, hash FNV 64K, min match 8 (proprio)
//   29 Huffman  canonico estatico por bytes (frequencias u32 no payload)
//   30 Deflate  RFC 1951 (reaproveita deflate_compress_cpp/decompress_cpp)
// Filtros reversiveis: delta, bcj_x86 (variante propria com skip de 5 bytes),
// shuffle4 (byte-transpose de grupos de 4). Filtros sao aplicados antes do
// codec e revertidos depois; o mini-header registra o filtro usado.
//
// Todos os formatos "proprios" sao documentados no proprio codigo e validados
// por encoders/decoders de referencia em tests/test_codecs.py.

// Definicoes de deflate_compress_cpp/deflate_decompress_cpp (mais abaixo).
std::vector<uint8_t> deflate_compress_cpp(const uint8_t* in, size_t n, size_t chunk_size,
                                          int parsing, int podar, int iteracoes, int workers,
                                          gpurar_cb_progresso cb, void* user);
std::vector<uint8_t> deflate_decompress_cpp(const uint8_t* in, size_t n, uint64_t max_out,
                                            gpurar_cb_progresso cb, void* user,
                                            size_t* consumido);

// ---------------------------------------------------------------------------
// Utilitarios de bits (MSB-first) e leitura LE
// ---------------------------------------------------------------------------
struct CodecBitWriterMSB {
    std::vector<uint8_t> out;
    uint64_t nbits = 0;
    void put(uint64_t v, int n) {
        for (int k = n - 1; k >= 0; --k) {
            if ((nbits & 7u) == 0) out.push_back(0);
            if ((v >> k) & 1ull) out.back() |= (uint8_t)(0x80u >> (nbits & 7u));
            ++nbits;
        }
    }
    void flush() { nbits = (nbits + 7ull) & ~7ull; }
};

struct CodecBitReaderMSB {
    const uint8_t* p;
    size_t len;
    uint64_t pos = 0;
    uint64_t rest() const { return (uint64_t)len * 8ull - pos; }
    uint64_t get(int n) {
        if (n < 0 || n > 64 || (uint64_t)n > rest()) throw std::runtime_error("stream de bits truncado");
        uint64_t v = 0;
        for (int k = 0; k < n; ++k) {
            uint8_t b = p[pos >> 3];
            int bit = 7 - (int)(pos & 7u);
            v = (v << 1) | (uint64_t)((b >> bit) & 1u);
            ++pos;
        }
        return v;
    }
    uint8_t get8() { return (uint8_t)get(8); }
};

inline uint32_t codec_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
inline void codec_put_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

// Codecs LZ rapidos da Onda 1 + frames LZ4/Snappy.
#include "gpurar_codecs_lz_impl.h"

// Codecs modernos/entropia da Onda 2 (Zstd, LZFSE, LZVN, Density).
#include "gpurar_codecs_modern_impl.h"

// Codecs de alto razao da Onda 3 (Brotli, LZMA, LZMA2/xz, bzip2, PPMd, ZPAQ).
#include "gpurar_codecs_alto_impl.h"

// Formatos legados e conteineres standalone da Onda 4 (LZH, .Z, gzip etc.).
#include "gpurar_codecs_onda4_impl.h"
// Neural experimental (sem perda)
#include "gpurar_codecs_neural_impl.h"

// ---------------------------------------------------------------------------
// Mini-header do payload (16 bytes) - layout em gpurar_codec_api.h
// ---------------------------------------------------------------------------
struct CodecMini {
    int codec = 0;
    int nivel = 0;
    int filtro = 0;
    uint64_t orig = 0;
};

void codec_escrever_mini(Vec& out, int codec, int nivel, int filtro, uint64_t orig) {
    out.u8((uint8_t)GPURAR_CODEC_PAYLOAD_VERSAO);
    out.u8((uint8_t)codec);
    out.u8((uint8_t)nivel);
    out.u8((uint8_t)filtro);
    out.u8(0);
    out.u8(0);
    out.u8(0);
    out.u8(0);
    out.u64(orig);
}

CodecMini codec_ler_mini(const uint8_t* p, size_t len, int codec_esperado,
                         uint64_t expected_len, uint64_t max_out) {
    if (len < (size_t)GPURAR_CODEC_MINI_BYTES)
        throw std::runtime_error("payload de codec truncado (mini-header ausente)");
    Reader r{p, len, 0};
    uint8_t versao = r.u8();
    if (versao != (uint8_t)GPURAR_CODEC_PAYLOAD_VERSAO)
        throw std::runtime_error("versao de payload de codec nao suportada");
    CodecMini m;
    int codec = r.u8();
    m.nivel = r.u8();
    m.filtro = r.u8();
    uint8_t flags = r.u8();
    uint8_t r1 = r.u8();
    uint8_t r2 = r.u8();
    uint8_t r3 = r.u8();
    m.orig = r.u64();
    if (flags != 0 || r1 != 0 || r2 != 0 || r3 != 0)
        throw std::runtime_error("mini-header de codec com flags/reservado invalido");
    if (codec_esperado >= 0 && codec != codec_esperado)
        throw std::runtime_error("codec_id do payload nao confere com o algoritmo");
    if (m.filtro < GPURAR_FILTRO_NENHUM || m.filtro > GPURAR_FILTRO_MAX)
        throw std::runtime_error("filtro invalido no mini-header");
    if (m.orig > GPURAR_MAX_CHUNK)
        throw std::runtime_error("chunk grande demais (limite 16 MiB)");
    if (expected_len != UINT64_MAX && m.orig != expected_len)
        throw std::runtime_error("tamanho original do chunk nao confere");
    if (m.orig > max_out)
        throw std::runtime_error("saida do codec excede o limite (zip bomb?)");
    m.codec = codec;
    return m;
}

// ---------------------------------------------------------------------------
// Filtros reversiveis
// ---------------------------------------------------------------------------
void codec_aplicar_filtro(int filtro, const uint8_t* in, uint8_t* out, size_t n) {
    if (n == 0) return;
    switch (filtro) {
        case GPURAR_FILTRO_NENHUM:
            std::memcpy(out, in, n);
            return;
        case GPURAR_FILTRO_DELTA:
            out[0] = in[0];
            for (size_t i = 1; i < n; ++i) out[i] = (uint8_t)(in[i] - in[i - 1]);
            return;
        case GPURAR_FILTRO_BCJ_X86: {
            std::memcpy(out, in, n);
            size_t i = 0;
            while (i + 5 <= n) {
                if (in[i] == 0xE8 || in[i] == 0xE9) {
                    uint32_t rel = codec_le32(in + i + 1);
                    uint32_t abs = rel + (uint32_t)(i + 5);
                    codec_put_le32(out + i + 1, abs);
                    i += 5;
                } else {
                    ++i;
                }
            }
            return;
        }
        case GPURAR_FILTRO_SHUFFLE4: {
            size_t q = n / 4;
            size_t r = n % 4;
            for (size_t lane = 0; lane < 4; ++lane)
                for (size_t g = 0; g < q; ++g) out[lane * q + g] = in[4 * g + lane];
            if (r) std::memcpy(out + 4 * q, in + 4 * q, r);
            return;
        }
        default:
            throw std::runtime_error("filtro invalido");
    }
}

void codec_reverter_filtro(int filtro, const uint8_t* in, uint8_t* out, size_t n) {
    if (n == 0) return;
    switch (filtro) {
        case GPURAR_FILTRO_NENHUM:
            std::memcpy(out, in, n);
            return;
        case GPURAR_FILTRO_DELTA: {
            uint8_t acc = 0;
            for (size_t i = 0; i < n; ++i) {
                acc = (uint8_t)(acc + in[i]);
                out[i] = acc;
            }
            return;
        }
        case GPURAR_FILTRO_BCJ_X86: {
            std::memcpy(out, in, n);
            size_t i = 0;
            while (i + 5 <= n) {
                if (in[i] == 0xE8 || in[i] == 0xE9) {
                    uint32_t abs = codec_le32(in + i + 1);
                    uint32_t rel = abs - (uint32_t)(i + 5);
                    codec_put_le32(out + i + 1, rel);
                    i += 5;
                } else {
                    ++i;
                }
            }
            return;
        }
        case GPURAR_FILTRO_SHUFFLE4: {
            size_t q = n / 4;
            size_t r = n % 4;
            for (size_t g = 0; g < q; ++g)
                for (size_t lane = 0; lane < 4; ++lane) out[4 * g + lane] = in[lane * q + g];
            if (r) std::memcpy(out + 4 * q, in + 4 * q, r);
            return;
        }
        default:
            throw std::runtime_error("filtro invalido");
    }
}

// Versoes usadas pelo payload generico (codecs modernos): em builds CUDA,
// filtros de buffers grandes rodam nos kernels da GPU quando disponiveis.
void codec_aplicar_filtro_otimizado(int filtro, const uint8_t* in, uint8_t* out, size_t n) {
#ifdef GPURAR_CUDA_BUILD
    if (n >= (256u << 10) && filtro >= 1 && filtro <= 3 &&
        gpurar_gpu::filtro_gpu_host(filtro, false, in, out, n))
        return;
#endif
    codec_aplicar_filtro(filtro, in, out, n);
}

void codec_reverter_filtro_otimizado(int filtro, const uint8_t* in, uint8_t* out, size_t n) {
#ifdef GPURAR_CUDA_BUILD
    if (n >= (256u << 10) && filtro >= 1 && filtro <= 3 &&
        gpurar_gpu::filtro_gpu_host(filtro, true, in, out, n))
        return;
#endif
    codec_reverter_filtro(filtro, in, out, n);
}

// ---------------------------------------------------------------------------
// 12 - RLE (PackBits): h 0..127 = h+1 literais; h 129..255 = (257-h) copias
// do proximo byte (2..128); h=128 = no-op.
// ---------------------------------------------------------------------------
std::vector<uint8_t> codec_rle_enc(const uint8_t* in, size_t n) {
    std::vector<uint8_t> out;
    out.reserve(n);
    size_t i = 0;
    while (i < n) {
        size_t run = 1;
        while (i + run < n && run < 128 && in[i + run] == in[i]) ++run;
        if (run >= 3) {
            out.push_back((uint8_t)(257 - run));
            out.push_back(in[i]);
            i += run;
            continue;
        }
        size_t start = i;
        while (i < n && (i - start) < 128) {
            if (i + 2 < n && in[i] == in[i + 1] && in[i + 1] == in[i + 2]) break;
            ++i;
        }
        size_t lit = i - start;
        out.push_back((uint8_t)(lit - 1));
        out.insert(out.end(), in + start, in + i);
    }
    return out;
}

std::vector<uint8_t> codec_rle_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    size_t i = 0;
    while (out.size() < expected) {
        if (i >= len) throw std::runtime_error("RLE truncado");
        uint8_t h = p[i++];
        if (h <= 127) {
            size_t cnt = (size_t)h + 1;
            if (cnt > len - i) throw std::runtime_error("RLE truncado (literal)");
            if ((uint64_t)cnt > expected - out.size())
                throw std::runtime_error("RLE saida maior que o esperado");
            out.insert(out.end(), p + i, p + i + cnt);
            i += cnt;
        } else if (h >= 129) {
            size_t cnt = (size_t)(257 - h);
            if (i >= len) throw std::runtime_error("RLE truncado (run)");
            uint8_t b = p[i++];
            if ((uint64_t)cnt > expected - out.size())
                throw std::runtime_error("RLE saida maior que o esperado");
            out.insert(out.end(), cnt, b);
        }
        // h == 128: no-op
    }
    if (i != len) throw std::runtime_error("RLE com dados extras");
    return out;
}

// ---------------------------------------------------------------------------
// 13 - LZSS: janela 4096, min 3, max 18. Flag byte MSB-first (1=match,
// 0=literal); match = 2 bytes big-endian: (dist-1)<<4 | (len-3).
// ---------------------------------------------------------------------------
std::vector<uint8_t> codec_lzss_enc(const uint8_t* in, size_t n) {
    if (n == 0) return {};
    const int WIN = 4096, MINM = 3, MAXM = 18, HB = 16, HSIZE = 1 << HB, MAXCHAIN = 32;
    std::vector<int32_t> head(HSIZE, -1);
    std::vector<int32_t> prev(WIN, -1);
    auto hash3 = [&](size_t p) -> uint32_t {
        uint32_t h = (uint32_t)in[p];
        h = h * 257u + in[p + 1];
        h = h * 257u + in[p + 2];
        return h & (uint32_t)(HSIZE - 1);
    };
    auto inserir = [&](size_t p) {
        if (p + 2 >= n) return;
        uint32_t h = hash3(p);
        prev[p & (WIN - 1)] = head[h];
        head[h] = (int32_t)p;
    };
    std::vector<uint8_t> out;
    out.reserve(n);
    size_t flag_pos = out.size();
    out.push_back(0);
    uint8_t flag = 0;
    int bit = 0;
    auto novo_token = [&]() {
        if (bit == 8) {
            out[flag_pos] = flag;
            flag = 0;
            bit = 0;
            flag_pos = out.size();
            out.push_back(0);
        }
    };
    auto emitir_lit = [&](uint8_t b) {
        novo_token();
        out.push_back(b);
        ++bit;
    };
    auto emitir_match = [&](int dist, int len) {
        novo_token();
        flag |= (uint8_t)(0x80u >> bit);
        uint16_t v = (uint16_t)(((dist - 1) << 4) | (len - 3));
        out.push_back((uint8_t)(v >> 8));
        out.push_back((uint8_t)(v & 0xFF));
        ++bit;
    };
    size_t i = 0;
    while (i < n) {
        int best_len = 0, best_dist = 0;
        if (i + 2 < n) {
            uint32_t h = hash3(i);
            int32_t cur = head[h];
            int chain = 0;
            size_t maxl = std::min<size_t>((size_t)MAXM, n - i);
            while (cur >= 0 && (size_t)cur < i &&
                   i - (size_t)cur <= (size_t)WIN && chain < MAXCHAIN) {
                size_t l = 0;
                while (l < maxl && in[(size_t)cur + l] == in[i + l]) ++l;
                if (l >= (size_t)MINM && (int)l > best_len) {
                    best_len = (int)l;
                    best_dist = (int)(i - (size_t)cur);
                    if (l == maxl) break;
                }
                int32_t prox = prev[(size_t)cur & (WIN - 1)];
                if (prox >= cur) break;
                cur = prox;
                ++chain;
            }
        }
        if (best_len >= MINM) {
            emitir_match(best_dist, best_len);
            for (int k = 0; k < best_len; ++k) inserir(i + (size_t)k);
            i += (size_t)best_len;
        } else {
            emitir_lit(in[i]);
            inserir(i);
            ++i;
        }
    }
    out[flag_pos] = flag;
    return out;
}

std::vector<uint8_t> codec_lzss_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    CodecBitReaderMSB br{p, len, 0};
    while (out.size() < expected) {
        uint8_t flag = br.get8();
        for (int t = 0; t < 8 && out.size() < expected; ++t) {
            if ((flag & (uint8_t)(0x80u >> t)) == 0) {
                out.push_back(br.get8());
            } else {
                uint16_t v = (uint16_t)(((uint16_t)br.get8() << 8) | br.get8());
                int dist = (int)(v >> 4) + 1;
                int l = (int)(v & 15u) + 3;
                if (dist > 4096 || (size_t)dist > out.size())
                    throw std::runtime_error("LZSS distancia invalida");
                if ((uint64_t)l > expected - out.size())
                    throw std::runtime_error("LZSS saida maior que o esperado");
                for (int k = 0; k < l; ++k) out.push_back(out[out.size() - (size_t)dist]);
            }
        }
    }
    uint64_t rest = br.rest();
    if (rest >= 8) throw std::runtime_error("LZSS com dados extras");
    if (rest > 0 && br.get((int)rest) != 0) throw std::runtime_error("LZSS padding invalido");
    return out;
}

// ---------------------------------------------------------------------------
// 14 - LZW: dicionario 9..16 bits, MSB-first, clear=256, end=257, next=258.
// Largura cresce: encoder quando next==(1<<w) apos inserir; decoder quando
// next==(1<<w)-1 apos inserir (compensa a defasagem de 1 entrada).
// ---------------------------------------------------------------------------
struct CodecLzwDict {
    static const uint32_t VAZIO = 0xFFFFFFFFu;
    std::vector<uint32_t> chaves;
    std::vector<uint16_t> vals;
    uint32_t mask;
    CodecLzwDict() : chaves(1u << 17, VAZIO), vals(1u << 17, 0), mask((1u << 17) - 1) {}
    void limpar() { std::fill(chaves.begin(), chaves.end(), VAZIO); }
    bool buscar(uint32_t k, uint16_t& v) const {
        uint32_t i = (k * 2654435761u) & mask;
        while (true) {
            uint32_t kk = chaves[i];
            if (kk == VAZIO) return false;
            if (kk == k) {
                v = vals[i];
                return true;
            }
            i = (i + 1) & mask;
        }
    }
    void inserir(uint32_t k, uint16_t v) {
        uint32_t i = (k * 2654435761u) & mask;
        while (chaves[i] != VAZIO && chaves[i] != k) i = (i + 1) & mask;
        if (chaves[i] == VAZIO) chaves[i] = k;
        vals[i] = v;
    }
};

std::vector<uint8_t> codec_lzw_enc(const uint8_t* in, size_t n) {
    CodecBitWriterMSB bw;
    CodecLzwDict dict;
    int width = 9;
    uint32_t next = 258;
    if (n == 0) {
        bw.put(257u, width);
        bw.flush();
        return bw.out;
    }
    int prefix = in[0];
    for (size_t i = 1; i < n; ++i) {
        uint8_t c = in[i];
        uint32_t key = ((uint32_t)prefix << 8) | (uint32_t)c;
        uint16_t code = 0;
        if (dict.buscar(key, code)) {
            prefix = (int)code;
        } else {
            bw.put((uint32_t)prefix, width);
            if (next < 65536u) {
                dict.inserir(key, (uint16_t)next);
                ++next;
                if (next == (1u << width) && width < 16) ++width;
            }
            prefix = (int)c;
        }
    }
    bw.put((uint32_t)prefix, width);
    bw.put(257u, width);
    bw.flush();
    return bw.out;
}

std::vector<uint8_t> codec_lzw_dec(const uint8_t* p, size_t len, uint64_t expected) {
    CodecBitReaderMSB br{p, len, 0};
    std::vector<int32_t> prefixo(65536, -1);
    std::vector<uint8_t> sufixo(65536, 0);
    for (int i = 0; i < 256; ++i) sufixo[i] = (uint8_t)i;
    int width = 9;
    uint32_t next = 258;
    int prev = -1;
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    std::vector<uint8_t> pilha;
    while (true) {
        if (br.rest() < (uint64_t)width) throw std::runtime_error("LZW truncado");
        int code = (int)br.get(width);
        if (code == 257) break;
        if (code == 256) {
            width = 9;
            next = 258;
            prev = -1;
            continue;
        }
        if (prev == -1) {
            if (code < 0 || code > 255) throw std::runtime_error("LZW primeiro codigo invalido");
            if (expected - out.size() < 1) throw std::runtime_error("LZW saida maior que o esperado");
            out.push_back((uint8_t)code);
            prev = code;
            continue;
        }
        pilha.clear();
        int first_byte = -1;
        bool kwkwk = false;
        if (code < 256) {
            pilha.push_back((uint8_t)code);
            first_byte = code;
        } else if ((uint32_t)code < next) {
            int c = code;
            size_t guard = 0;
            while (c >= 256) {
                if (c >= 65536 || prefixo[c] < 0) throw std::runtime_error("LZW codigo invalido");
                pilha.push_back(sufixo[c]);
                c = prefixo[c];
                if (++guard > 65536) throw std::runtime_error("LZW cadeia invalida");
            }
            pilha.push_back((uint8_t)c);
            first_byte = c;
        } else if ((uint32_t)code == next) {
            kwkwk = true;
            int c = prev;
            size_t guard = 0;
            while (c >= 256) {
                if (c >= 65536 || prefixo[c] < 0) throw std::runtime_error("LZW codigo invalido");
                pilha.push_back(sufixo[c]);
                c = prefixo[c];
                if (++guard > 65536) throw std::runtime_error("LZW cadeia invalida");
            }
            pilha.push_back((uint8_t)c);
            first_byte = c;
        } else {
            throw std::runtime_error("LZW codigo invalido");
        }
        uint64_t total = (uint64_t)pilha.size() + (kwkwk ? 1ull : 0ull);
        if (total > expected - out.size()) throw std::runtime_error("LZW saida maior que o esperado");
        for (auto it = pilha.rbegin(); it != pilha.rend(); ++it) out.push_back(*it);
        if (kwkwk) out.push_back((uint8_t)first_byte);
        if (next < 65536u) {
            prefixo[next] = prev;
            sufixo[next] = (uint8_t)first_byte;
            ++next;
            if (next == ((1u << width) - 1u) && width < 16) ++width;
        }
        prev = code;
    }
    if (out.size() != expected) throw std::runtime_error("LZW tamanho nao confere");
    uint64_t rest = br.rest();
    if (rest >= 8) throw std::runtime_error("LZW com dados extras");
    if (rest > 0 && br.get((int)rest) != 0) throw std::runtime_error("LZW padding invalido");
    return out;
}

// ---------------------------------------------------------------------------
// 15 - LZRW1-like: janela 4096, min 3, max 18, hash 12 bits (entrada unica).
// Grupos de 2 bytes big-endian com 16 bits de controle (bit15 = 1o token;
// 1=match, 0=literal); literais 1 byte; match 2 bytes: (dist-1)<<4 | (len-3).
// ---------------------------------------------------------------------------
std::vector<uint8_t> codec_lzrw_enc(const uint8_t* in, size_t n) {
    if (n == 0) return {};
    const int WIN = 4096, MINM = 3, MAXM = 18, HSIZE = 4096;
    std::vector<int32_t> head(HSIZE, -1);
    auto hash3 = [&](size_t p) -> uint32_t {
        uint32_t h = (uint32_t)in[p];
        h = h * 257u + in[p + 1];
        h = h * 257u + in[p + 2];
        return (h ^ (h >> 12)) & (uint32_t)(HSIZE - 1);
    };
    std::vector<uint8_t> out;
    out.reserve(n);
    size_t ctrl_pos = 0;
    uint16_t ctrl = 0;
    int count = 0;
    auto abrir = [&]() {
        ctrl_pos = out.size();
        out.push_back(0);
        out.push_back(0);
        ctrl = 0;
        count = 0;
    };
    auto fechar = [&]() {
        out[ctrl_pos] = (uint8_t)(ctrl >> 8);
        out[ctrl_pos + 1] = (uint8_t)(ctrl & 0xFF);
    };
    auto token_lit = [&](uint8_t b) {
        if (count == 16) {
            fechar();
            abrir();
        }
        out.push_back(b);
        ++count;
    };
    auto token_match = [&](int dist, int len) {
        if (count == 16) {
            fechar();
            abrir();
        }
        ctrl |= (uint16_t)(1u << (15 - count));
        uint16_t v = (uint16_t)(((dist - 1) << 4) | (len - 3));
        out.push_back((uint8_t)(v >> 8));
        out.push_back((uint8_t)(v & 0xFF));
        ++count;
    };
    abrir();
    size_t i = 0;
    while (i < n) {
        int best_len = 0, best_dist = 0;
        if (i + 2 < n) {
            int32_t cur = head[hash3(i)];
            if (cur >= 0 && (size_t)cur < i && i - (size_t)cur <= (size_t)WIN) {
                size_t maxl = std::min<size_t>((size_t)MAXM, n - i);
                size_t l = 0;
                while (l < maxl && in[(size_t)cur + l] == in[i + l]) ++l;
                if (l >= (size_t)MINM) {
                    best_len = (int)l;
                    best_dist = (int)(i - (size_t)cur);
                }
            }
        }
        if (best_len >= MINM) {
            token_match(best_dist, best_len);
            for (int k = 0; k < best_len; ++k) {
                size_t p = i + (size_t)k;
                if (p + 2 < n) head[hash3(p)] = (int32_t)p;
            }
            i += (size_t)best_len;
        } else {
            token_lit(in[i]);
            if (i + 2 < n) head[hash3(i)] = (int32_t)i;
            ++i;
        }
    }
    fechar();
    return out;
}

std::vector<uint8_t> codec_lzrw_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    size_t i = 0;
    while (out.size() < expected) {
        if (i + 2 > len) throw std::runtime_error("LZRW truncado");
        uint16_t ctrl = (uint16_t)(((uint16_t)p[i] << 8) | p[i + 1]);
        i += 2;
        for (int t = 0; t < 16 && out.size() < expected; ++t) {
            if ((ctrl & (uint16_t)(1u << (15 - t))) == 0) {
                if (i >= len) throw std::runtime_error("LZRW truncado");
                out.push_back(p[i++]);
            } else {
                if (i + 2 > len) throw std::runtime_error("LZRW truncado");
                uint16_t v = (uint16_t)(((uint16_t)p[i] << 8) | p[i + 1]);
                i += 2;
                int dist = (int)(v >> 4) + 1;
                int l = (int)(v & 15u) + 3;
                if (dist > 4096 || (size_t)dist > out.size())
                    throw std::runtime_error("LZRW distancia invalida");
                if ((uint64_t)l > expected - out.size())
                    throw std::runtime_error("LZRW saida maior que o esperado");
                for (int k = 0; k < l; ++k) out.push_back(out[out.size() - (size_t)dist]);
            }
        }
    }
    if (i != len) throw std::runtime_error("LZRW com dados extras");
    return out;
}

// ---------------------------------------------------------------------------
// 16 - LZP: tabela hash 64K (FNV-1a de 4 bytes) -> ultima posicao. A cada
// posicao >=4, pred=tab[h]; tab[h]=pos. Flag byte MSB-first (1=match,
// 0=literal); match = varint LEB128 do comprimento (>=8) + copia de pred
// (offset implicito); literal = 1 byte. Posicoes internas do match atualizam
// a tabela nos dois lados.
// ---------------------------------------------------------------------------
inline uint32_t codec_lzp_hash(const uint8_t* q) {
    uint32_t h = 2166136261u;
    for (int k = 0; k < 4; ++k) {
        h ^= q[k];
        h *= 16777619u;
    }
    return (h ^ (h >> 16)) & 0xFFFFu;
}

std::vector<uint8_t> codec_lzp_enc(const uint8_t* in, size_t n) {
    if (n == 0) return {};
    const size_t MINM = 8;
    const uint32_t NONE = 0xFFFFFFFFu;
    std::vector<uint32_t> tab(65536, NONE);
    std::vector<uint8_t> out;
    out.reserve(n);
    size_t flag_pos = out.size();
    out.push_back(0);
    uint8_t flag = 0;
    int bit = 0;
    auto novo_token = [&]() {
        if (bit == 8) {
            out[flag_pos] = flag;
            flag = 0;
            bit = 0;
            flag_pos = out.size();
            out.push_back(0);
        }
    };
    auto put_lit = [&](uint8_t b) {
        novo_token();
        out.push_back(b);
        ++bit;
    };
    auto put_match = [&](uint64_t L) {
        novo_token();
        flag |= (uint8_t)(0x80u >> bit);
        uint64_t v = L;
        do {
            uint8_t byte = (uint8_t)(v & 0x7F);
            v >>= 7;
            if (v) byte |= 0x80;
            out.push_back(byte);
        } while (v);
        ++bit;
    };
    size_t pos = 0;
    while (pos < n) {
        uint32_t pred = NONE;
        if (pos >= 4) {
            uint32_t h = codec_lzp_hash(in + pos - 4);
            pred = tab[h];
            tab[h] = (uint32_t)pos;
        }
        size_t len = 0;
        if (pred != NONE && (size_t)pred < pos) {
            size_t maxl = n - pos;
            while (len < maxl && in[(size_t)pred + len] == in[pos + len]) ++len;
        }
        if (len >= MINM) {
            put_match((uint64_t)len);
            for (size_t q = pos + 1; q < pos + len; ++q) {
                if (q >= 4) {
                    uint32_t h = codec_lzp_hash(in + q - 4);
                    tab[h] = (uint32_t)q;
                }
            }
            pos += len;
        } else {
            put_lit(in[pos]);
            ++pos;
        }
    }
    out[flag_pos] = flag;
    return out;
}

std::vector<uint8_t> codec_lzp_dec(const uint8_t* p, size_t len, uint64_t expected) {
    const size_t MINM = 8;
    const uint32_t NONE = 0xFFFFFFFFu;
    std::vector<uint32_t> tab(65536, NONE);
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    size_t ip = 0;
    uint8_t flag = 0;
    int bits_left = 0;
    auto next_bit = [&]() -> int {
        if (bits_left == 0) {
            if (ip >= len) throw std::runtime_error("LZP truncado");
            flag = p[ip++];
            bits_left = 8;
        }
        int b = (flag >> 7) & 1;
        flag = (uint8_t)(flag << 1);
        --bits_left;
        return b;
    };
    while (out.size() < expected) {
        size_t pos = out.size();
        uint32_t pred = NONE;
        if (pos >= 4) {
            uint32_t h = codec_lzp_hash(out.data() + pos - 4);
            pred = tab[h];
            tab[h] = (uint32_t)pos;
        }
        int b = next_bit();
        if (b == 1) {
            uint64_t L = 0;
            int shift = 0;
            while (true) {
                if (ip >= len) throw std::runtime_error("LZP truncado (varint)");
                uint8_t c = p[ip++];
                L |= (uint64_t)(c & 0x7Fu) << shift;
                if (!(c & 0x80u)) break;
                shift += 7;
                if (shift > 28) throw std::runtime_error("LZP varint invalido");
            }
            if (L < (uint64_t)MINM) throw std::runtime_error("LZP match curto invalido");
            if (pred == NONE || (size_t)pred >= pos) throw std::runtime_error("LZP previsao invalida");
            if (L > expected - out.size()) throw std::runtime_error("LZP saida maior que o esperado");
            size_t start = out.size();
            for (uint64_t k = 0; k < L; ++k)
                out.push_back(out[(size_t)pred + (size_t)k]);
            for (size_t q = start + 1; q < start + (size_t)L; ++q) {
                if (q >= 4) {
                    uint32_t h = codec_lzp_hash(out.data() + q - 4);
                    tab[h] = (uint32_t)q;
                }
            }
        } else {
            if (ip >= len) throw std::runtime_error("LZP truncado (literal)");
            out.push_back(p[ip++]);
        }
    }
    if (bits_left > 0) {
        uint8_t mascara = (uint8_t)(0xFFu << (8 - bits_left));
        if ((flag & mascara) != 0) throw std::runtime_error("LZP padding invalido");
    }
    if (ip != len) throw std::runtime_error("LZP com dados extras");
    return out;
}

// ---------------------------------------------------------------------------
// 29 - Huffman canonico estatico por bytes. Corpo: 256 frequencias u32 LE
// (1024 bytes) + bitstream MSB-first com codigos canonicos; a soma das
// frequencias deve ser igual ao tamanho original. Arvore deterministica
// (freq, ordem) - folhas ord=symbol; internos ord crescente.
// ---------------------------------------------------------------------------
struct CodecHuffNo {
    uint64_t freq;
    int ord;
    int left;  // indice em nos (ou -1)
    int right;
    int sym;   // >=0 folha
};

void codec_huff_tabela(const uint32_t freq[256], uint8_t lens[256], uint64_t codes[256],
                       int& maxlen, uint64_t& total) {
    total = 0;
    int nz = 0, unico = -1;
    for (int i = 0; i < 256; ++i) {
        lens[i] = 0;
        codes[i] = 0;
        total += freq[i];
        if (freq[i]) {
            ++nz;
            unico = i;
        }
    }
    maxlen = 0;
    if (nz == 0) return;
    if (nz == 1) {
        lens[unico] = 1;
        codes[unico] = 0;
        maxlen = 1;
        return;
    }
    std::vector<CodecHuffNo> nos;
    nos.reserve(512);
    typedef std::pair<std::pair<uint64_t, int>, int> Chave;
    std::priority_queue<Chave, std::vector<Chave>, std::greater<Chave>> pq;
    for (int i = 0; i < 256; ++i) {
        if (!freq[i]) continue;
        int idx = (int)nos.size();
        nos.push_back(CodecHuffNo{freq[i], i, -1, -1, i});
        pq.push(Chave(std::make_pair((uint64_t)freq[i], i), idx));
    }
    int next_ord = 256;
    while (pq.size() > 1) {
        Chave a = pq.top();
        pq.pop();
        Chave b = pq.top();
        pq.pop();
        int idx = (int)nos.size();
        nos.push_back(CodecHuffNo{a.first.first + b.first.first, next_ord++, a.second, b.second, -1});
        pq.push(Chave(std::make_pair(nos[(size_t)idx].freq, nos[(size_t)idx].ord), idx));
    }
    int raiz = pq.top().second;
    std::vector<std::pair<int, int>> pilha;
    pilha.push_back(std::make_pair(raiz, 0));
    while (!pilha.empty()) {
        std::pair<int, int> it = pilha.back();
        pilha.pop_back();
        const CodecHuffNo& n = nos[(size_t)it.first];
        if (n.sym >= 0) {
            if (it.second < 1 || it.second > 60) throw std::runtime_error("Huffman profundidade invalida");
            lens[n.sym] = (uint8_t)it.second;
            if (it.second > maxlen) maxlen = it.second;
        } else {
            if (it.second + 1 > 60) throw std::runtime_error("Huffman profundo demais");
            pilha.push_back(std::make_pair(n.left, it.second + 1));
            pilha.push_back(std::make_pair(n.right, it.second + 1));
        }
    }
    int bl_count[64] = {0};
    for (int i = 0; i < 256; ++i)
        if (lens[i]) ++bl_count[lens[i]];
    uint64_t next_code[64] = {0};
    uint64_t code = 0;
    for (int bits = 1; bits <= maxlen; ++bits) {
        code = (code + (uint64_t)bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (int i = 0; i < 256; ++i) {
        if (lens[i]) codes[i] = next_code[lens[i]]++;
    }
}

std::vector<uint8_t> codec_huff_enc(const uint8_t* in, size_t n) {
    uint32_t freq[256] = {0};
    for (size_t i = 0; i < n; ++i) ++freq[in[i]];
    uint8_t lens[256];
    uint64_t codes[256];
    int maxlen = 0;
    uint64_t total = 0;
    codec_huff_tabela(freq, lens, codes, maxlen, total);
    std::vector<uint8_t> out(1024, 0);
    for (int i = 0; i < 256; ++i) codec_put_le32(out.data() + 4 * i, freq[i]);
    CodecBitWriterMSB bw;
    for (size_t i = 0; i < n; ++i) bw.put(codes[in[i]], lens[in[i]]);
    bw.flush();
    out.insert(out.end(), bw.out.begin(), bw.out.end());
    return out;
}

std::vector<uint8_t> codec_huff_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (len < 1024) throw std::runtime_error("Huffman truncado (frequencias)");
    uint32_t freq[256];
    uint64_t soma = 0;
    for (int i = 0; i < 256; ++i) {
        freq[i] = codec_le32(p + 4 * i);
        soma += freq[i];
        if (soma > GPURAR_MAX_CHUNK) throw std::runtime_error("Huffman frequencias invalidas");
    }
    if (soma != expected)
        throw std::runtime_error("Huffman frequencias nao conferem com o tamanho original");
    uint8_t lens[256];
    uint64_t codes[256];
    int maxlen = 0;
    uint64_t total = 0;
    codec_huff_tabela(freq, lens, codes, maxlen, total);
    if (expected == 0) {
        if (len != 1024) throw std::runtime_error("Huffman com dados extras");
        return {};
    }
    int count[64] = {0};
    for (int i = 0; i < 256; ++i)
        if (lens[i]) ++count[lens[i]];
    uint64_t first[64] = {0};
    uint64_t code = 0;
    for (int bits = 1; bits <= maxlen; ++bits) {
        code = (code + (uint64_t)count[bits - 1]) << 1;
        first[bits] = code;
    }
    std::vector<std::vector<uint8_t>> syms((size_t)maxlen + 1);
    for (int i = 0; i < 256; ++i)
        if (lens[i]) syms[lens[i]].push_back((uint8_t)i);
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    CodecBitReaderMSB br{p + 1024, len - 1024, 0};
    while (out.size() < expected) {
        uint64_t c = 0;
        int sym = -1;
        for (int l = 1; l <= maxlen; ++l) {
            c = (c << 1) | br.get(1);
            if (l < (int)syms.size() && !syms[(size_t)l].empty() && c >= first[l] &&
                (c - first[l]) < (uint64_t)syms[(size_t)l].size()) {
                sym = (int)syms[(size_t)l][(size_t)(c - first[l])];
                break;
            }
        }
        if (sym < 0) throw std::runtime_error("Huffman codigo invalido");
        out.push_back((uint8_t)sym);
    }
    uint64_t rest = br.rest();
    if (rest >= 8) throw std::runtime_error("Huffman com dados extras");
    if (rest > 0 && br.get((int)rest) != 0) throw std::runtime_error("Huffman padding invalido");
    return out;
}

// ---------------------------------------------------------------------------
// Registro de codecs (catalogo completo da Fase 6; implementado=1 so nos
// entregues nesta build). Strings ASCII.
// ---------------------------------------------------------------------------
struct CodecDef {
    int id;
    const char* nome;
    const char* descricao;
    const char* licenca;
    int faixa;
    int implementado;
    int gpu;
    int nivel_min;
    int nivel_max;
    int filtros;
};

#define CODEC_FILTROS_TODOS ((1 << GPURAR_FILTRO_NENHUM) | (1 << GPURAR_FILTRO_DELTA) | \
                             (1 << GPURAR_FILTRO_BCJ_X86) | (1 << GPURAR_FILTRO_SHUFFLE4))

const CodecDef kCodecs[] = {
    {0, "stored", "armazenamento sem compressao (fallback automatico de chunks incompressiveis)", "proprio", 'A', 0, 0, 0, 0, 0},
    {1, "alg1", "BWT + RLE + Huffman (formato .gpurar original, byte-identico ao Python)", "proprio", 'A', 1, 1, 0, 0, 0},
    {2, "alg2", "BWT + MTF + RLE + Huffman (padrao .gpurar, byte-identico ao Python)", "proprio", 'A', 1, 1, 0, 0, 0},
    {3, "lz4", "LZ4 block/frame/HC (formato LZ4 padrao; niveis 0..12=HC; GPU em lote no .gpurar) - Onda 1", "BSD-2-Clause (formato livre)", 'A', 1, 1, 0, 12, CODEC_FILTROS_TODOS},
    {4, "snappy", "Snappy raw block/framing (formato padrao; GPU em lote no .gpurar) - Onda 1", "BSD-3-Clause (formato livre)", 'A', 1, 1, 0, 0, CODEC_FILTROS_TODOS},
    {5, "lzf", "LZF (stream liblzf padrao; GPU em lote no .gpurar) - Onda 1", "BSD-style (formato livre)", 'A', 1, 1, 0, 0, CODEC_FILTROS_TODOS},
    {6, "fastlz", "FastLZ niveis 1/2 (stream FastLZ padrao) - Onda 1", "MIT (formato livre)", 'A', 1, 0, 1, 2, CODEC_FILTROS_TODOS},
    {7, "lzav", "LZAV v7.2 (lzav.h vendorizado MIT, formato 4) - Onda 1", "MIT (lzav.h vendorizado)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {8, "lzjb", "LZJB (mapa 8 tokens, janela 1023, proprio) - Onda 1", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {9, "lzfx", "LZFX (alias compativel LZF; streams 100% LZF; GPU em lote no .gpurar) - Onda 1", "BSD (formato LZF)", 'A', 1, 1, 0, 0, CODEC_FILTROS_TODOS},
    {10, "lizard", "Lizard/LZ5 v2.2.0 (10..19 proprios/LZ4; 20..49 LIZv1/Huffman vendorizados; 0=17) - Onda 1/2", "BSD-2-Clause (vendorizado 20..49)", 'A', 1, 0, 10, 49, CODEC_FILTROS_TODOS},
    {11, "lzo", "LZO (clean-room; referencia GPL) - Faixa B fora do escopo atual", "algoritmo livre / ref GPL", 'B', 0, 0, 0, 0, 0},
    {12, "rle", "RLE PackBits (literais 1..128, runs 2..128) - Onda 0", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {13, "lzss", "LZSS janela 4 KiB, match 3..18, flags MSB (formato proprio) - Onda 0", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {14, "lzw", "LZW 9..16 bits MSB-first, clear=256/end=257 (formato proprio; .Z na Onda 4) - Onda 0", "proprio (patente expirada)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {15, "lzrw", "LZRW1-like janela 4 KiB, controle 16 bits (formato proprio) - Onda 0", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {16, "lzp", "LZP contexto 4 bytes, hash 64K, min match 8 (formato proprio) - Onda 0", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {17, "zstd", "Zstandard v1.5.7 (frame padrao; niveis 1..19, 0=3) - Onda 2", "BSD-3-Clause + PATENTS (vendorizado)", 'A', 1, 0, 1, 19, CODEC_FILTROS_TODOS},
    {18, "brotli", "Brotli 1.1.0 (RFC 7932, vendorizado; niveis 1..11, 0=6) - Onda 3", "MIT (vendorizado)", 'A', 1, 0, 1, 11, CODEC_FILTROS_TODOS},
    {19, "lzma", "LZMA SDK 24.09 (LZMA-alone .lzma; niveis 1..9, 0=6) - Onda 3", "dominio publico (LZMA SDK vendorizado)", 'A', 1, 0, 1, 9, CODEC_FILTROS_TODOS},
    {20, "lzma2", "LZMA2 SDK 24.09 + container .xz proprio (1 bloco, CRC64; niveis 1..9, 0=6) - Onda 3", "dominio publico SDK + xz livre", 'A', 1, 0, 1, 9, CODEC_FILTROS_TODOS},
    {21, "bzip2", "bzip2 1.0.8 (BWT+MTF+RLE+Huffman vendorizado; niveis 1..9, 0=9; BWT CUDA) - Onda 3", "BSD-like (vendorizado)", 'A', 1, 1, 1, 9, CODEC_FILTROS_TODOS},
    {22, "ppmd", "PPMd var.I/Ppmd8 (7-Zip SDK vendorizado; niveis 1..5, 0=3) - Onda 3", "dominio publico (vendorizado)", 'A', 1, 0, 1, 5, CODEC_FILTROS_TODOS},
    {23, "zpaq", "ZPAQ nivel 2 / libzpaq 7.15 (context mixing, vendorizado; niveis 1..5, 0=3) - Onda 3", "Unlicense/dominio publico (vendorizado)", 'A', 1, 0, 1, 5, CODEC_FILTROS_TODOS},
    {24, "lzfse", "LZFSE (Apple, vendorizado; formato padrao) - Onda 2", "BSD-3-Clause (vendorizado)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {25, "lzvn", "LZVN (Apple, vendorizado; stream raw padrao; GPU em lote no .gpurar) - Onda 2", "BSD-3-Clause (vendorizado)", 'A', 1, 1, 0, 0, CODEC_FILTROS_TODOS},
    {26, "lzham", "LZHAM v1.0.1 (dominio publico, vendorizado; niveis 1..5, 0=3) - Onda 2", "dominio publico (vendorizado)", 'A', 1, 0, 1, 5, CODEC_FILTROS_TODOS},
    {27, "density", "Density 0.14.2 (Chameleon/Cheetah/Lion; niveis 1..3, 0=Cheetah) - Onda 2", "BSD-3-Clause (vendorizado)", 'A', 1, 0, 1, 3, CODEC_FILTROS_TODOS},
    {28, "lzh", "LZH/LHA (lhasa ISC: lh0..lh7/lhx/lk7/lz5/lzs/pm1/pm2; encoder LH5/LH0) - Onda 4", "formato livre (lhasa ISC)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {29, "huffman", "Huffman canonico estatico por bytes - Onda 0", "proprio (algoritmo livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {30, "deflate", "Deflate RFC 1951 (dinamico/fixo/stored, inflate proprio) - Onda 0", "proprio (RFC livre)", 'A', 1, 0, 0, 0, CODEC_FILTROS_TODOS},
    {31, "neural1c", "NEUR1C neural adaptativo + range coder (ponto fixo, experimental) - Fase 7", "proprio (experimental)", 'A', 1, 0, 0, 29, CODEC_FILTROS_TODOS},
};
#undef CODEC_FILTROS_TODOS

const size_t kCodecsTotal = sizeof(kCodecs) / sizeof(kCodecs[0]);

const CodecDef* codec_por_id(int id) {
    for (size_t i = 0; i < kCodecsTotal; ++i)
        if (kCodecs[i].id == id) return &kCodecs[i];
    return nullptr;
}

const CodecDef* codec_por_nome(const char* nome) {
    if (!nome) return nullptr;
    for (size_t i = 0; i < kCodecsTotal; ++i)
        if (std::strcmp(kCodecs[i].nome, nome) == 0) return &kCodecs[i];
    return nullptr;
}

bool codec_existe_implementado(int id) {
    const CodecDef* d = codec_por_id(id);
    return d != nullptr && d->implementado != 0;
}

std::vector<uint8_t> codec_encode_body(int id, const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    switch (id) {
        case GPURAR_CODEC_LZ4:
            return codec_lz4_block_enc(in, n, nivel);
        case GPURAR_CODEC_SNAPPY:
            return codec_snappy_block_enc(in, n, nivel);
        case GPURAR_CODEC_LZF:
        case GPURAR_CODEC_LZFX:
            return codec_lzf_enc(in, n);
        case GPURAR_CODEC_FASTLZ:
            return codec_fastlz_enc(in, n, nivel);
        case GPURAR_CODEC_LZAV:
            return codec_lzav_enc(in, n, nivel);
        case GPURAR_CODEC_LZJB:
            return codec_lzjb_enc(in, n, nivel);
        case GPURAR_CODEC_LIZARD:
            return codec_lizard_enc(in, n, nivel);
        case GPURAR_CODEC_ZSTD:
            return codec_zstd_enc(in, n, nivel);
        case GPURAR_CODEC_LZFSE:
            return codec_lzfse_enc(in, n, nivel);
        case GPURAR_CODEC_LZVN:
            return codec_lzvn_enc(in, n, nivel);
        case GPURAR_CODEC_DENSITY:
            return codec_density_enc(in, n, nivel);
        case GPURAR_CODEC_LZHAM:
            return codec_lzham_enc(in, n, nivel);
        case GPURAR_CODEC_BROTLI:
            return codec_brotli_enc(in, n, nivel);
        case GPURAR_CODEC_LZMA:
            return codec_lzma_enc(in, n, nivel);
        case GPURAR_CODEC_LZMA2:
            return codec_lzma2_enc(in, n, nivel);
        case GPURAR_CODEC_BZIP2:
            return codec_bzip2_enc(in, n, nivel);
        case GPURAR_CODEC_PPMD:
            return codec_ppmd_enc(in, n, nivel);
        case GPURAR_CODEC_ZPAQ:
            return codec_zpaq_enc(in, n, nivel);
        case GPURAR_CODEC_LZH:
            return codec_lzh_enc(in, n, nivel);
        case GPURAR_CODEC_RLE:
            return codec_rle_enc(in, n);
        case GPURAR_CODEC_LZSS:
            return codec_lzss_enc(in, n);
        case GPURAR_CODEC_LZW:
            return codec_lzw_enc(in, n);
        case GPURAR_CODEC_LZRW:
            return codec_lzrw_enc(in, n);
        case GPURAR_CODEC_LZP:
            return codec_lzp_enc(in, n);
        case GPURAR_CODEC_HUFFMAN:
            return codec_huff_enc(in, n);
        case GPURAR_CODEC_DEFLATE: {
            size_t cs = n ? n : (size_t)1;
            return deflate_compress_cpp(in, n, cs, 0, 3, 3, 1, nullptr, nullptr);
        }
        case GPURAR_CODEC_NEURAL1C:
            return codec_neural1c_enc(in, n, nivel);
        default:
            throw std::runtime_error("codec nao implementado");
    }
}

std::vector<uint8_t> codec_decode_body(int id, const uint8_t* p, size_t len, uint64_t expected) {
    switch (id) {
        case GPURAR_CODEC_LZ4:
            return codec_lz4_block_dec(p, len, expected);
        case GPURAR_CODEC_SNAPPY:
            return codec_snappy_block_dec(p, len, expected);
        case GPURAR_CODEC_LZF:
        case GPURAR_CODEC_LZFX:
            return codec_lzf_dec(p, len, expected);
        case GPURAR_CODEC_FASTLZ:
            return codec_fastlz_dec(p, len, expected);
        case GPURAR_CODEC_LZAV:
            return codec_lzav_dec(p, len, expected);
        case GPURAR_CODEC_LZJB:
            return codec_lzjb_dec(p, len, expected);
        case GPURAR_CODEC_LIZARD:
            return codec_lizard_dec(p, len, expected);
        case GPURAR_CODEC_ZSTD:
            return codec_zstd_dec(p, len, expected);
        case GPURAR_CODEC_LZFSE:
            return codec_lzfse_dec(p, len, expected);
        case GPURAR_CODEC_LZVN:
            return codec_lzvn_dec(p, len, expected);
        case GPURAR_CODEC_DENSITY:
            return codec_density_dec(p, len, expected);
        case GPURAR_CODEC_LZHAM:
            return codec_lzham_dec(p, len, expected);
        case GPURAR_CODEC_BROTLI:
            return codec_brotli_dec(p, len, expected);
        case GPURAR_CODEC_LZMA:
            return codec_lzma_dec(p, len, expected);
        case GPURAR_CODEC_LZMA2:
            return codec_lzma2_dec(p, len, expected);
        case GPURAR_CODEC_BZIP2:
            return codec_bzip2_dec(p, len, expected);
        case GPURAR_CODEC_PPMD:
            return codec_ppmd_dec(p, len, expected);
        case GPURAR_CODEC_ZPAQ:
            return codec_zpaq_dec(p, len, expected);
        case GPURAR_CODEC_LZH:
            return codec_lzh_dec(p, len, expected);
        case GPURAR_CODEC_RLE:
            return codec_rle_dec(p, len, expected);
        case GPURAR_CODEC_LZSS:
            return codec_lzss_dec(p, len, expected);
        case GPURAR_CODEC_LZW:
            return codec_lzw_dec(p, len, expected);
        case GPURAR_CODEC_LZRW:
            return codec_lzrw_dec(p, len, expected);
        case GPURAR_CODEC_LZP:
            return codec_lzp_dec(p, len, expected);
        case GPURAR_CODEC_HUFFMAN:
            return codec_huff_dec(p, len, expected);
        case GPURAR_CODEC_DEFLATE: {
            std::vector<uint8_t> r = deflate_decompress_cpp(p, len, expected, nullptr, nullptr, nullptr);
            if (r.size() != (size_t)expected)
                throw std::runtime_error("Deflate tamanho nao confere");
            return r;
        }
        case GPURAR_CODEC_NEURAL1C:
            return codec_neural1c_dec(p, len, expected);
        default:
            throw std::runtime_error("codec nao implementado");
    }
}

void codec_validar_opcoes(const CodecDef& d, int nivel, int filtro) {
    if (d.nivel_min == 0 && d.nivel_max == 0) {
        if (nivel != 0)
            throw std::runtime_error(std::string("codec ") + d.nome + " nao aceita nivel (use 0)");
    } else if (nivel != 0 && (nivel < d.nivel_min || nivel > d.nivel_max)) {
        throw std::runtime_error(std::string("nivel invalido para o codec ") + d.nome +
                                 " (0=default; niveis " + std::to_string(d.nivel_min) + ".." +
                                 std::to_string(d.nivel_max) + ")");
    }
    if (filtro < GPURAR_FILTRO_NENHUM || filtro > GPURAR_FILTRO_MAX)
        throw std::runtime_error("filtro invalido");
    if ((d.filtros & (1 << filtro)) == 0)
        throw std::runtime_error(std::string("codec ") + d.nome + " nao suporta esse filtro");
}

std::vector<uint8_t> codec_encode_payload(int id, const uint8_t* in, size_t n, int nivel,
                                          int filtro) {
    const CodecDef* d = codec_por_id(id);
    if (!d) throw std::runtime_error("algoritmo/codec invalido");
    if (!d->implementado)
        throw std::runtime_error(std::string("codec ") + d->nome +
                                 " ainda nao implementado nesta build (veja 'gpurar-native codecs')");
    if (n > GPURAR_MAX_CHUNK) throw std::runtime_error("chunk grande demais (limite 16 MiB)");
    codec_validar_opcoes(*d, nivel, filtro);
    std::vector<uint8_t> filtrado;
    const uint8_t* src = in;
    if (filtro != GPURAR_FILTRO_NENHUM && n > 0) {
        filtrado.resize(n);
        codec_aplicar_filtro_otimizado(filtro, in, filtrado.data(), n);
        src = filtrado.data();
    }
    std::vector<uint8_t> corpo = codec_encode_body(id, src, n, nivel);
    Vec out;
    codec_escrever_mini(out, id, nivel, filtro, (uint64_t)n);
    out.b.insert(out.b.end(), corpo.begin(), corpo.end());
    return out.b;
}

// expected_len != UINT64_MAX => tamanho original esperado (chunk .gpurar);
// max_out limita a saida mesmo no modo generico (expected_len == UINT64_MAX).
std::vector<uint8_t> codec_decode_payload(int id, const uint8_t* p, size_t len,
                                          uint64_t expected_len, uint64_t max_out) {
    const CodecDef* d = codec_por_id(id);
    if (!d) throw std::runtime_error("algoritmo/codec invalido");
    if (!d->implementado)
        throw std::runtime_error(std::string("codec ") + d->nome + " nao implementado nesta build");
    CodecMini m = codec_ler_mini(p, len, id, expected_len, max_out);
    const uint8_t* corpo = p + (size_t)GPURAR_CODEC_MINI_BYTES;
    size_t clen = len - (size_t)GPURAR_CODEC_MINI_BYTES;
    std::vector<uint8_t> dec = codec_decode_body(id, corpo, clen, m.orig);
    if (dec.size() != (size_t)m.orig)
        throw std::runtime_error("tamanho decodificado nao confere");
    if (m.filtro == GPURAR_FILTRO_NENHUM) return dec;
    std::vector<uint8_t> out(dec.size());
    codec_reverter_filtro_otimizado(m.filtro, dec.data(), out.data(), dec.size());
    return out;
}
