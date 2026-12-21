// Codecs LZ rapidos da Fase 6/Onda 1: LZ4 (block/frame/HC), Snappy
// (raw/framing), LZF (e alias LZFX), FastLZ (niveis 1/2), LZAV (lzav.h
// vendorizado, MIT), LZJB, Lizard/LZ5 (niveis 10..19, codewords LZ4).
// Incluido dentro de gpurar_codecs_impl.h (namespace anonimo de gpurar_core.cpp).
//
// Formatos:
//   LZ4 block raw: LZ4 block format (token, extensoes 255, literais, offset
//     LE16, match; ultima sequencia so literais). niveis: 0/1=fast,
//     2..12=hash chain (HC); janela 65535.
//   LZ4 frame: RFC/descrito em lz4_Frame_format.md (magic 0x184D2204, FLG
//     0x6C, BD 0x40 = blocos 64 KiB independentes, content size 8 B,
//     header checksum xxh32>>8, bloco comprimido ou uncompressed bit31,
//     endmark 0, content checksum xxh32). Decoder valida checksums e
//     suporta tambem blocos dependentes (B.Indep=0) e multiplos frames.
//   Snappy raw block: varint tamanho + tags (literal/copy1/copy2/copy4).
//   Snappy framing: stream identifier 0xff sNaPpY + chunks comprimidos (0x00,
//     CRC32C mascarado) / uncompressed (0x01) de ate 64 KiB.
//   LZF/LZFX stream: ctrl<32 literal (len=ctrl+1); senao backref
//     len=ctrl>>5 (+extra se 7; copia len+2), off=((ctrl&31)<<8)|byte,
//     distancia=off+1; literais max 32, distancia max 8192, match 3..264.
//   FastLZ stream (niveis 1/2): ctrl<32 literal (len ctrl+1); senao match
//     len=(ctrl>>5)-1 (+extra; +3), distancia near 13 bits+1; nivel 2 tem
//     bit5 no primeiro byte e match far (ctrl&31==31, byte 255, u16 BE).
//   LZAV: stream raw do lzav.h v7.2 (formato 4, mref=5).
//   LZJB: grupos de 8 tokens, byte de mapa (bit0=1o token; 1=match);
//     literal 1 B; match 2 B: b0=((len-3)<<2)|(off>>8), b1=off&255,
//     distancia 1..1023, match 3..65.
//   Lizard (niveis 10..19 = codewords LZ4): 1o byte = nivel; blocos de
//     128 KiB: header 128=uncompressed + u24 len + dados, ou header 0 +
//     5 streams (len, off16, off24, flags, literals), cada um com u24 len;
//     flags = tokens LZ4, literais/extras/offsets no stream literals;
//     ultimos 16 B sao literais e ultimo match comeca >=20 B antes do fim.
//     Niveis 20..29 (LIZv1) e 30..49 (Huffman) nao incluidos nesta onda.

// ------------------------- utilitarios comuns ------------------------------
inline uint32_t codec_lz_rotl32(uint32_t x, int r) {
    return (x << r) | (x >> (32 - r));
}

inline uint32_t codec_lz_read32le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}
inline void codec_lz_put32le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)x);
    v.push_back((uint8_t)(x >> 8));
    v.push_back((uint8_t)(x >> 16));
    v.push_back((uint8_t)(x >> 24));
}
inline uint16_t codec_lz_read16le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline void codec_lz_put16le(std::vector<uint8_t>& v, uint16_t x) {
    v.push_back((uint8_t)x);
    v.push_back((uint8_t)(x >> 8));
}
inline uint32_t codec_lz_read24le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}
inline void codec_lz_put24le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)x);
    v.push_back((uint8_t)(x >> 8));
    v.push_back((uint8_t)(x >> 16));
}

// xxHash-32 (seed 0) - usado nos checksums do frame LZ4.
inline uint32_t codec_lz_xxh32(const uint8_t* p, size_t len, uint32_t seed = 0) {
    const uint32_t P1 = 2654435761u, P2 = 2246822519u, P3 = 3266489917u;
    const uint32_t P4 = 668265263u, P5 = 374761393u;
    size_t i = 0;
    uint32_t h;
    if (len >= 16) {
        uint32_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        while (i + 16 <= len) {
            v1 = codec_lz_rotl32(v1 + codec_lz_read32le(p + i) * P2, 13) * P1;
            v2 = codec_lz_rotl32(v2 + codec_lz_read32le(p + i + 4) * P2, 13) * P1;
            v3 = codec_lz_rotl32(v3 + codec_lz_read32le(p + i + 8) * P2, 13) * P1;
            v4 = codec_lz_rotl32(v4 + codec_lz_read32le(p + i + 12) * P2, 13) * P1;
            i += 16;
        }
        h = codec_lz_rotl32(v1, 1) + codec_lz_rotl32(v2, 7) +
            codec_lz_rotl32(v3, 12) + codec_lz_rotl32(v4, 18);
    } else {
        h = seed + P5;
    }
    h += (uint32_t)len;
    while (i + 4 <= len) {
        h += codec_lz_read32le(p + i) * P3;
        h = codec_lz_rotl32(h, 17) * P4;
        i += 4;
    }
    while (i < len) {
        h += (uint32_t)p[i] * P5;
        h = codec_lz_rotl32(h, 11) * P1;
        ++i;
    }
    h ^= h >> 15;
    h *= P2;
    h ^= h >> 13;
    h *= P3;
    h ^= h >> 16;
    return h;
}

// ------------------------- LZ4 block ---------------------------------------
std::vector<uint8_t> codec_lz4_block_enc(const uint8_t* in, size_t n, int nivel) {
    if (n == 0) return {};
    int nv = (nivel <= 0) ? 1 : nivel;
    if (nv > 12) nv = 12;
    const size_t LASTLITERALS = 5, MFLIMIT = 12;
    const size_t HB = 16;
    const size_t HSIZE = 1u << HB;
    const size_t WIN = 65536;
    std::vector<int32_t> head(HSIZE, -1);
    std::vector<int32_t> prev(WIN, -1);  // anel por posicao para HC
    auto hash4 = [&](size_t p) -> uint32_t {
        return (codec_lz_read32le(in + p) * 2654435761u) >> (32 - HB);
    };
    std::vector<uint8_t> out;
    out.reserve(n + n / 255 + 16);
    auto put_ext = [&](size_t len) {
        while (len >= 255) {
            out.push_back(255);
            len -= 255;
        }
        out.push_back((uint8_t)len);
    };
    auto final_literals = [&](size_t anchor) {
        size_t lit = n - anchor;
        size_t hi = lit < 15 ? lit : 15;
        out.push_back((uint8_t)(hi << 4));
        if (lit >= 15) put_ext(lit - 15);
        out.insert(out.end(), in + anchor, in + n);
    };
    if (n < MFLIMIT + 1) {
        final_literals(0);
        return out;
    }
    int tentativas = (nv <= 1) ? 1 : (1 << (nv - 1 < 10 ? nv - 1 : 10));
    size_t match_limit = n - LASTLITERALS;
    size_t pos = 0, anchor = 0;
    while (pos + MFLIMIT <= n && pos < match_limit) {
        uint32_t h = hash4(pos);
        int32_t cand = head[h];
        prev[pos & (WIN - 1)] = cand;
        head[h] = (int32_t)pos;
        size_t best_len = 0, best_dist = 0;
        int t = 0;
        int32_t cur = cand;
        size_t maxl = match_limit - pos;
        while (cur >= 0 && (size_t)cur < pos && t < tentativas) {
            size_t dist = pos - (size_t)cur;
            if (dist > 65535) break;
            size_t l = 0;
            while (l < maxl && in[(size_t)cur + l] == in[pos + l]) ++l;
            if (l >= 4 && l > best_len) {
                best_len = l;
                best_dist = dist;
                if (l == maxl || (nv <= 1 && l >= 64)) break;
            }
            int32_t prox = prev[(size_t)cur & (WIN - 1)];
            if (prox >= cur) break;
            cur = prox;
            ++t;
        }
        if (best_len >= 4) {
            size_t lit = pos - anchor;
            size_t hi = lit < 15 ? lit : 15;
            size_t ml = best_len - 4;
            size_t lo = ml < 15 ? ml : 15;
            out.push_back((uint8_t)((hi << 4) | lo));
            if (lit >= 15) put_ext(lit - 15);
            out.insert(out.end(), in + anchor, in + pos);
            uint16_t off = (uint16_t)best_dist;
            out.push_back((uint8_t)(off & 255));
            out.push_back((uint8_t)(off >> 8));
            if (ml >= 15) put_ext(ml - 15);
            pos += best_len;
            anchor = pos;
        } else {
            ++pos;
        }
    }
    final_literals(anchor);
    return out;
}

// Decodifica um bloco LZ4 raw acrescentando em `out` (offsets podem
// referenciar bytes ja presentes em out, para blocos dependentes de frame).
void codec_lz4_block_dec_into(const uint8_t* p, size_t len, std::vector<uint8_t>& out,
                              uint64_t max_out) {
    size_t ip = 0;
    while (ip < len) {
        if (ip >= len) throw std::runtime_error("LZ4 truncado (token)");
        uint8_t token = p[ip++];
        size_t lit = (size_t)(token >> 4);
        if (lit == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) throw std::runtime_error("LZ4 truncado (literais)");
                s = p[ip++];
                lit += s;
            } while (s == 255);
        }
        if (lit > len - ip) throw std::runtime_error("LZ4 truncado (literais)");
        if ((uint64_t)lit > max_out - out.size())
            throw std::runtime_error("LZ4 saida excede o limite");
        out.insert(out.end(), p + ip, p + ip + lit);
        ip += lit;
        if (ip == len) break;  // ultima sequencia: so literais
        if (len - ip < 2) throw std::runtime_error("LZ4 truncado (offset)");
        uint16_t off = codec_lz_read16le(p + ip);
        ip += 2;
        if (off == 0 || (size_t)off > out.size())
            throw std::runtime_error("LZ4 distancia invalida");
        size_t ml = (size_t)(token & 15);
        if (ml == 15) {
            uint8_t s = 0;
            do {
                if (ip >= len) throw std::runtime_error("LZ4 truncado (match)");
                s = p[ip++];
                ml += s;
            } while (s == 255);
        }
        ml += 4;
        if ((uint64_t)ml > max_out - out.size())
            throw std::runtime_error("LZ4 saida excede o limite");
        size_t ref = out.size() - off;
        for (size_t k = 0; k < ml; ++k) out.push_back(out[ref + k]);
    }
}

std::vector<uint8_t> codec_lz4_block_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    codec_lz4_block_dec_into(p, len, out, expected);
    if (out.size() != (size_t)expected)
        throw std::runtime_error("LZ4 tamanho nao confere");
    return out;
}

// ------------------------- LZ4 frame ---------------------------------------
std::vector<uint8_t> codec_lz4_frame_enc(const uint8_t* in, size_t n, int nivel) {
    const uint32_t MAGIC = 0x184D2204u;
    const size_t BLOCK = 65536;
    std::vector<uint8_t> out;
    out.reserve(n + n / 255 + 64);
    codec_lz_put32le(out, MAGIC);
    uint8_t flg = 0x6C;  // v1 | block independence | content size | content checksum
    uint8_t bd = 0x40;   // block max 64 KiB
    size_t desc_start = out.size();
    out.push_back(flg);
    out.push_back(bd);
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t)((uint64_t)n >> (8 * i)));
    uint32_t hc = codec_lz_xxh32(out.data() + desc_start, out.size() - desc_start, 0);
    out.push_back((uint8_t)((hc >> 8) & 0xFF));
    for (size_t off = 0; off < n; off += BLOCK) {
        size_t blen = std::min(BLOCK, n - off);
        std::vector<uint8_t> body = codec_lz4_block_enc(in + off, blen, nivel);
        if (body.size() >= blen) {
            codec_lz_put32le(out, (uint32_t)(0x80000000u | (uint32_t)blen));
            out.insert(out.end(), in + off, in + off + blen);
        } else {
            codec_lz_put32le(out, (uint32_t)body.size());
            out.insert(out.end(), body.begin(), body.end());
        }
    }
    codec_lz_put32le(out, 0);
    codec_lz_put32le(out, codec_lz_xxh32(in, n, 0));
    return out;
}

std::vector<uint8_t> codec_lz4_frame_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len < 4) throw std::runtime_error("LZ4 frame truncado");
    std::vector<uint8_t> out;
    size_t ip = 0;
    size_t frames = 0;
    while (ip < len) {
        if (len - ip < 4) throw std::runtime_error("LZ4 frame truncado (magic)");
        uint32_t magic = codec_lz_read32le(p + ip);
        if (magic != 0x184D2204u) throw std::runtime_error("magic de LZ4 frame invalido");
        ip += 4;
        if (len - ip < 3) throw std::runtime_error("LZ4 frame truncado (header)");
        size_t desc_start = ip;
        uint8_t flg = p[ip++];
        uint8_t bd = p[ip++];
        if ((flg >> 6) != 1) throw std::runtime_error("LZ4 frame versao nao suportada");
        if (flg & 0x02) throw std::runtime_error("LZ4 frame com bit reservado setado");
        bool b_indep = (flg & 0x20) != 0;
        bool b_checksum = (flg & 0x10) != 0;
        bool c_size = (flg & 0x08) != 0;
        bool c_checksum = (flg & 0x04) != 0;
        bool d_id = (flg & 0x01) != 0;
        if ((bd & 0x8F) != 0) throw std::runtime_error("LZ4 frame BD invalido");
        int bmax_id = (bd >> 4) & 7;
        size_t block_max;
        if (bmax_id == 4) block_max = 64 * 1024;
        else if (bmax_id == 5) block_max = 256 * 1024;
        else if (bmax_id == 6) block_max = 1024 * 1024;
        else if (bmax_id == 7) block_max = 4 * 1024 * 1024;
        else throw std::runtime_error("LZ4 frame block max size invalido");
        uint64_t content_size = UINT64_MAX;
        if (c_size) {
            if (len - ip < 8) throw std::runtime_error("LZ4 frame truncado (content size)");
            content_size = 0;
            for (int i = 0; i < 8; ++i) content_size |= (uint64_t)p[ip + i] << (8 * i);
            ip += 8;
            if (content_size > max_out)
                throw std::runtime_error("LZ4 frame excede o limite (content size)");
        }
        if (d_id) {
            if (len - ip < 4) throw std::runtime_error("LZ4 frame truncado (dict id)");
            uint32_t did = codec_lz_read32le(p + ip);
            ip += 4;
            if (did != 0) throw std::runtime_error("LZ4 frame com dictionary id nao suportado");
        }
        if (ip >= len) throw std::runtime_error("LZ4 frame truncado (header checksum)");
        uint8_t hc = p[ip++];
        uint32_t calc_hc = codec_lz_xxh32(p + desc_start, ip - 1 - desc_start, 0);
        if (((calc_hc >> 8) & 0xFF) != hc)
            throw std::runtime_error("LZ4 frame header checksum nao confere");
        while (true) {
            if (len - ip < 4) throw std::runtime_error("LZ4 frame truncado (bloco)");
            uint32_t bs = codec_lz_read32le(p + ip);
            ip += 4;
            if (bs == 0) break;
            bool uncomp = (bs & 0x80000000u) != 0;
            uint32_t blen = bs & 0x7FFFFFFFu;
            if ((uint64_t)blen > block_max || blen > len - ip)
                throw std::runtime_error("LZ4 frame bloco invalido/truncado");
            const uint8_t* bptr = p + ip;
            ip += blen;
            if (b_checksum) {
                if (len - ip < 4) throw std::runtime_error("LZ4 frame truncado (block checksum)");
                uint32_t expected = codec_lz_read32le(p + ip);
                ip += 4;
                if (codec_lz_xxh32(bptr, blen, 0) != expected)
                    throw std::runtime_error("LZ4 frame block checksum nao confere");
            }
            if (uncomp) {
                if ((uint64_t)blen > max_out - out.size())
                    throw std::runtime_error("LZ4 frame excede o limite");
                out.insert(out.end(), bptr, bptr + blen);
            } else if (b_indep) {
                std::vector<uint8_t> blk;
                uint64_t cap = std::min<uint64_t>(block_max, max_out - out.size());
                blk.reserve((size_t)std::min<uint64_t>(block_max, cap));
                codec_lz4_block_dec_into(bptr, blen, blk, cap);
                out.insert(out.end(), blk.begin(), blk.end());
            } else {
                size_t before = out.size();
                codec_lz4_block_dec_into(bptr, blen, out, max_out);
                if (out.size() - before > block_max)
                    throw std::runtime_error("LZ4 frame bloco dependente grande demais");
            }
        }
        if (c_checksum) {
            if (len - ip < 4) throw std::runtime_error("LZ4 frame truncado (content checksum)");
            uint32_t expected = codec_lz_read32le(p + ip);
            ip += 4;
            if (codec_lz_xxh32(out.data(), out.size(), 0) != expected)
                throw std::runtime_error("LZ4 frame content checksum nao confere");
        }
        if (c_size && (uint64_t)out.size() != content_size)
            throw std::runtime_error("LZ4 frame content size nao confere");
        ++frames;
    }
    if (frames == 0) throw std::runtime_error("LZ4 frame ausente");
    return out;
}

// ------------------------- Snappy raw block --------------------------------
inline void codec_snappy_put_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back((uint8_t)(v | 0x80));
        v >>= 7;
    }
    out.push_back((uint8_t)v);
}

inline uint64_t codec_snappy_get_varint(const uint8_t* p, size_t len, size_t& ip) {
    uint64_t v = 0;
    int shift = 0;
    while (true) {
        if (ip >= len) throw std::runtime_error("Snappy varint truncado");
        uint8_t c = p[ip++];
        v |= (uint64_t)(c & 0x7Fu) << shift;
        if (!(c & 0x80u)) break;
        shift += 7;
        if (shift > 63) throw std::runtime_error("Snappy varint invalido");
    }
    return v;
}

std::vector<uint8_t> codec_snappy_block_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    std::vector<uint8_t> out;
    codec_snappy_put_varint(out, n);
    if (n == 0) return out;
    const size_t HB = 14, HSIZE = 1u << HB;
    std::vector<int32_t> head(HSIZE, -1);
    auto hash4 = [&](size_t p) -> uint32_t {
        return (codec_lz_read32le(in + p) * 0x1e35a7bdu) >> (32 - HB);
    };
    auto emit_lit = [&](size_t start, size_t len) {
        if (len == 0) return;
        uint64_t v = len - 1;
        if (v < 60) {
            out.push_back((uint8_t)(v << 2));
        } else {
            int nb = 1;
            while (nb < 4 && (v >> (8 * nb)) != 0) ++nb;
            out.push_back((uint8_t)((59 + nb) << 2));
            for (int i = 0; i < nb; ++i) out.push_back((uint8_t)((v >> (8 * i)) & 0xFF));
        }
        out.insert(out.end(), in + start, in + start + len);
    };
    size_t pos = 0, lit_start = 0;
    while (pos + 4 <= n) {
        uint32_t h = hash4(pos);
        int32_t cur = head[h];
        head[h] = (int32_t)pos;
        size_t best_len = 0, best_dist = 0;
        if (cur >= 0 && pos - (size_t)cur <= 65535) {
            size_t maxl = n - pos;
            size_t l = 0;
            while (l < maxl && in[(size_t)cur + l] == in[pos + l]) ++l;
            if (l >= 4) {
                best_len = l;
                best_dist = pos - (size_t)cur;
            }
        }
        if (best_len >= 4) {
            emit_lit(lit_start, pos - lit_start);
            size_t remain = best_len;
            while (remain > 0) {
                size_t chunk = std::min<size_t>(remain, 64);
                out.push_back((uint8_t)(((chunk - 1) << 2) | 0x02));
                out.push_back((uint8_t)(best_dist & 0xFF));
                out.push_back((uint8_t)((best_dist >> 8) & 0xFF));
                remain -= chunk;
            }
            pos += best_len;
            lit_start = pos;
        } else {
            ++pos;
        }
    }
    emit_lit(lit_start, n - lit_start);
    return out;
}

std::vector<uint8_t> codec_snappy_block_dec_with_limit(const uint8_t* p, size_t len,
                                                       uint64_t max_out, bool check_consumed) {
    size_t ip = 0;
    uint64_t declared = codec_snappy_get_varint(p, len, ip);
    if (declared > max_out) throw std::runtime_error("Snappy saida excede o limite");
    std::vector<uint8_t> out;
    out.reserve((size_t)declared);
    while (ip < len) {
        uint8_t tag = p[ip++];
        uint8_t tipo = tag & 3u;
        if (tipo == 0) {
            size_t l = (size_t)(tag >> 2);
            if (l < 60) {
                ++l;
            } else {
                int nb = (int)l - 59;
                if (nb < 1 || nb > 4 || (size_t)nb > len - ip)
                    throw std::runtime_error("Snappy literal invalido");
                uint64_t v = 0;
                for (int i = 0; i < nb; ++i) v |= (uint64_t)p[ip + i] << (8 * i);
                ip += (size_t)nb;
                l = (size_t)(v + 1);
            }
            if (l > len - ip) throw std::runtime_error("Snappy literal truncado");
            if ((uint64_t)l > declared - out.size())
                throw std::runtime_error("Snappy saida maior que o declarado");
            out.insert(out.end(), p + ip, p + ip + l);
            ip += l;
        } else {
            size_t l = 0;
            uint64_t off = 0;
            if (tipo == 1) {
                l = (size_t)((tag >> 2) & 7u) + 4;
                if (ip >= len) throw std::runtime_error("Snappy copy1 truncado");
                off = ((uint64_t)(tag & 0xE0u) << 3) | (uint64_t)p[ip++];
            } else if (tipo == 2) {
                l = (size_t)(tag >> 2) + 1;
                if (len - ip < 2) throw std::runtime_error("Snappy copy2 truncado");
                off = codec_lz_read16le(p + ip);
                ip += 2;
            } else {
                l = (size_t)(tag >> 2) + 1;
                if (len - ip < 4) throw std::runtime_error("Snappy copy4 truncado");
                off = codec_lz_read32le(p + ip);
                ip += 4;
            }
            if (off == 0 || off > out.size())
                throw std::runtime_error("Snappy offset invalido");
            if ((uint64_t)l > declared - out.size())
                throw std::runtime_error("Snappy saida maior que o declarado");
            size_t ref = out.size() - (size_t)off;
            for (size_t k = 0; k < l; ++k) out.push_back(out[ref + k]);
        }
    }
    if (out.size() != (size_t)declared)
        throw std::runtime_error("Snappy tamanho declarado nao confere");
    (void)check_consumed;
    return out;
}

std::vector<uint8_t> codec_snappy_block_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out = codec_snappy_block_dec_with_limit(p, len, expected, true);
    if (out.size() != (size_t)expected)
        throw std::runtime_error("Snappy tamanho nao confere");
    return out;
}

// ------------------------- Snappy framing ----------------------------------
struct CodecCrc32cTab {
    uint32_t t[256];
    CodecCrc32cTab() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
    }
};

inline uint32_t codec_crc32c(const uint8_t* p, size_t n) {
    static const CodecCrc32cTab tab;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = tab.t[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t codec_snappy_mask_crc(uint32_t crc) {
    return ((crc >> 15) | (crc << 17)) + 0xa282ead8u;
}

std::vector<uint8_t> codec_snappy_frame_enc(const uint8_t* in, size_t n, int nivel) {
    std::vector<uint8_t> out;
    const uint8_t sid[10] = {0xff, 0x06, 0x00, 0x00, 's', 'N', 'a', 'P', 'p', 'Y'};
    out.insert(out.end(), sid, sid + 10);
    const size_t CHUNK = 65536;
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t clen = std::min(CHUNK, n - off);
        const uint8_t* raw = in + off;
        std::vector<uint8_t> body = codec_snappy_block_enc(raw, clen, nivel);
        bool comp = body.size() < clen;
        const uint8_t* pay = comp ? body.data() : raw;
        size_t plen = comp ? body.size() : clen;
        out.push_back(comp ? 0x00 : 0x01);
        uint32_t total = (uint32_t)(plen + 4);
        out.push_back((uint8_t)(total & 0xFF));
        out.push_back((uint8_t)((total >> 8) & 0xFF));
        out.push_back((uint8_t)((total >> 16) & 0xFF));
        codec_lz_put32le(out, codec_snappy_mask_crc(codec_crc32c(raw, clen)));
        out.insert(out.end(), pay, pay + plen);
    }
    return out;
}

std::vector<uint8_t> codec_snappy_frame_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len < 10) throw std::runtime_error("Snappy framing truncado (stream identifier)");
    size_t ip = 0;
    bool viu_id = false;
    std::vector<uint8_t> out;
    while (ip < len) {
        if (len - ip < 4) throw std::runtime_error("Snappy framing truncado (chunk header)");
        uint8_t tipo = p[ip];
        uint32_t clen = (uint32_t)p[ip + 1] | ((uint32_t)p[ip + 2] << 8) |
                        ((uint32_t)p[ip + 3] << 16);
        ip += 4;
        if (clen > len - ip) throw std::runtime_error("Snappy framing chunk truncado");
        const uint8_t* pay = p + ip;
        ip += clen;
        if (!viu_id) {
            if (tipo != 0xff || clen != 6 || std::memcmp(pay, "sNaPpY", 6) != 0)
                throw std::runtime_error("Snappy framing sem stream identifier");
            viu_id = true;
            continue;
        }
        if (tipo == 0xff) {
            if (clen != 6 || std::memcmp(pay, "sNaPpY", 6) != 0)
                throw std::runtime_error("Snappy framing stream identifier invalido");
            continue;
        }
        if (tipo == 0xfe) continue;  // padding
        if (tipo >= 0x80) continue;  // skippable
        if (tipo == 0x00 || tipo == 0x01) {
            if (clen < 4) throw std::runtime_error("Snappy framing chunk curto");
            uint32_t crc = codec_lz_read32le(pay);
            const uint8_t* dados = pay + 4;
            size_t dlen = clen - 4;
            std::vector<uint8_t> raw;
            if (tipo == 0x00) {
                raw = codec_snappy_block_dec_with_limit(dados, dlen, max_out - out.size(), true);
            } else {
                if ((uint64_t)dlen > max_out - out.size())
                    throw std::runtime_error("Snappy framing excede o limite");
                raw.assign(dados, dados + dlen);
            }
            if (crc != codec_snappy_mask_crc(codec_crc32c(raw.data(), raw.size())))
                throw std::runtime_error("Snappy framing CRC32C nao confere");
            if ((uint64_t)raw.size() > max_out - out.size())
                throw std::runtime_error("Snappy framing excede o limite");
            out.insert(out.end(), raw.begin(), raw.end());
        } else {
            throw std::runtime_error("Snappy framing chunk reservado nao suportado");
        }
    }
    if (!viu_id) throw std::runtime_error("Snappy framing sem stream identifier");
    return out;
}

// ------------------------- LZF / LZFX (alias) ------------------------------
std::vector<uint8_t> codec_lzf_enc(const uint8_t* in, size_t n) {
    std::vector<uint8_t> out;
    out.reserve(n);
    if (n == 0) return out;
    const size_t HSIZE = 1u << 16;
    std::vector<int32_t> head(HSIZE, -1);
    auto h3 = [&](size_t p) -> uint32_t {
        uint32_t h = ((uint32_t)in[p] << 16) | ((uint32_t)in[p + 1] << 8) | in[p + 2];
        return ((h * 0x1e35a7bdu) >> (32 - 16)) & (uint32_t)(HSIZE - 1);
    };
    size_t lit_start = 0;
    auto flush_lit = [&](size_t end) {
        size_t len = end - lit_start;
        while (len > 0) {
            size_t c = std::min<size_t>(len, 32);
            out.push_back((uint8_t)(c - 1));
            out.insert(out.end(), in + lit_start, in + lit_start + c);
            lit_start += c;
            len -= c;
        }
    };
    size_t pos = 0;
    while (pos + 2 < n) {
        uint32_t h = h3(pos);
        int32_t cur = head[h];
        head[h] = (int32_t)pos;
        size_t mlen = 0, dist = 0;
        if (cur >= 0 && (size_t)cur < pos) {
            size_t d = pos - (size_t)cur;
            if (d <= 8192) {
                size_t maxl = std::min<size_t>(264, n - pos);
                size_t l = 0;
                while (l < maxl && in[(size_t)cur + l] == in[pos + l]) ++l;
                if (l >= 3) {
                    mlen = l;
                    dist = d;
                }
            }
        }
        if (mlen >= 3) {
            flush_lit(pos);
            size_t off = dist - 1;
            if (mlen <= 8) {
                out.push_back((uint8_t)(((mlen - 2) << 5) | (off >> 8)));
            } else {
                out.push_back((uint8_t)((7u << 5) | (off >> 8)));
                out.push_back((uint8_t)(mlen - 9));
            }
            out.push_back((uint8_t)(off & 0xFF));
            for (size_t k = 1; k < mlen && pos + k + 2 < n; ++k)
                head[h3(pos + k)] = (int32_t)(pos + k);
            pos += mlen;
            lit_start = pos;
        } else {
            ++pos;
        }
    }
    flush_lit(n);
    return out;
}

std::vector<uint8_t> codec_lzf_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    size_t ip = 0;
    while (ip < len) {
        uint8_t ctrl = p[ip++];
        if (ctrl < 32) {
            size_t cnt = (size_t)ctrl + 1;
            if (cnt > len - ip) throw std::runtime_error("LZF truncado (literal)");
            if ((uint64_t)cnt > expected - out.size())
                throw std::runtime_error("LZF saida maior que o esperado");
            out.insert(out.end(), p + ip, p + ip + cnt);
            ip += cnt;
        } else {
            size_t lf = (size_t)(ctrl >> 5);
            size_t off = (size_t)(ctrl & 0x1F) << 8;
            if (lf == 7) {
                if (ip >= len) throw std::runtime_error("LZF truncado (extra)");
                lf += p[ip++];
            }
            if (ip >= len) throw std::runtime_error("LZF truncado (offset)");
            off += p[ip++];
            size_t dist = off + 1;
            size_t cnt = lf + 2;
            if (dist > out.size()) throw std::runtime_error("LZF distancia invalida");
            if ((uint64_t)cnt > expected - out.size())
                throw std::runtime_error("LZF saida maior que o esperado");
            size_t ref = out.size() - dist;
            for (size_t k = 0; k < cnt; ++k) out.push_back(out[ref + k]);
        }
    }
    if (out.size() != (size_t)expected) throw std::runtime_error("LZF tamanho nao confere");
    return out;
}

// ------------------- conversores de matches GPU -> streams ----------------
// Recebem listas (starts, lens, dists) do LZ77 CUDA e montam um stream valido
// no formato do codec. Matches fora de ordem/sobrepostos ou que violam as
// restricoes de parsing sao ignorados (viram literais).
std::vector<uint8_t> codec_lz4_body_from_matches(const uint8_t* in, size_t n,
                                                 const int32_t* starts,
                                                 const int32_t* lens,
                                                 const int32_t* dists, int64_t nm) {
    if (n == 0) return {};
    std::vector<uint8_t> out;
    out.reserve(n + n / 255 + 16);
    auto put_ext = [&](size_t v) {
        while (v >= 255) {
            out.push_back(255);
            v -= 255;
        }
        out.push_back((uint8_t)v);
    };
    auto final_lit = [&](size_t pos) {
        size_t lit = n - pos;
        size_t hi = lit < 15 ? lit : 15;
        out.push_back((uint8_t)(hi << 4));
        if (lit >= 15) put_ext(lit - 15);
        out.insert(out.end(), in + pos, in + n);
    };
    if (n < 13) {
        final_lit(0);
        return out;
    }
    size_t pos = 0;
    for (int64_t i = 0; i < nm; ++i) {
        int64_t sc = starts[i], lc = lens[i], dc = dists[i];
        if (sc < 0 || lc < 0 || dc <= 0) continue;
        size_t s = (size_t)sc, l = (size_t)lc, d = (size_t)dc;
        if (s < pos || s >= n || n - s < 12) continue;
        if (l < 4 || d > 65535 || d > s) continue;
        size_t maxl = n - 5 - s;
        if (maxl < 4) continue;
        if (l > maxl) l = maxl;
        if (l < 4) continue;
        size_t lit = s - pos;
        size_t hi = lit < 15 ? lit : 15;
        size_t ml = l - 4;
        size_t lo = ml < 15 ? ml : 15;
        out.push_back((uint8_t)((hi << 4) | lo));
        if (lit >= 15) put_ext(lit - 15);
        out.insert(out.end(), in + pos, in + s);
        uint16_t off = (uint16_t)d;
        out.push_back((uint8_t)(off & 255));
        out.push_back((uint8_t)(off >> 8));
        if (ml >= 15) put_ext(ml - 15);
        pos = s + l;
    }
    final_lit(pos);
    return out;
}

std::vector<uint8_t> codec_snappy_body_from_matches(const uint8_t* in, size_t n,
                                                    const int32_t* starts,
                                                    const int32_t* lens,
                                                    const int32_t* dists, int64_t nm) {
    std::vector<uint8_t> out;
    codec_snappy_put_varint(out, n);
    if (n == 0) return out;
    auto emit_lit = [&](size_t start, size_t len) {
        if (len == 0) return;
        uint64_t v = len - 1;
        if (v < 60) {
            out.push_back((uint8_t)(v << 2));
        } else {
            int nb = 1;
            while (nb < 4 && (v >> (8 * nb)) != 0) ++nb;
            out.push_back((uint8_t)((59 + nb) << 2));
            for (int k = 0; k < nb; ++k) out.push_back((uint8_t)((v >> (8 * k)) & 0xFF));
        }
        out.insert(out.end(), in + start, in + start + len);
    };
    size_t pos = 0;
    for (int64_t i = 0; i < nm; ++i) {
        int64_t sc = starts[i], lc = lens[i], dc = dists[i];
        if (sc < 0 || lc < 0 || dc <= 0) continue;
        size_t s = (size_t)sc, l = (size_t)lc, d = (size_t)dc;
        if (s < pos || s >= n || n - s < 4) continue;
        if (l < 4 || d > 65535 || d > s) continue;
        if (l > n - s) l = n - s;
        if (l < 4) continue;
        emit_lit(pos, s - pos);
        size_t rem = l;
        while (rem > 0) {
            size_t chunk = std::min<size_t>(rem, 64);
            out.push_back((uint8_t)(((chunk - 1) << 2) | 0x02));
            out.push_back((uint8_t)(d & 0xFF));
            out.push_back((uint8_t)((d >> 8) & 0xFF));
            rem -= chunk;
        }
        pos = s + l;
    }
    emit_lit(pos, n - pos);
    return out;
}

std::vector<uint8_t> codec_lzf_body_from_matches(const uint8_t* in, size_t n,
                                                 const int32_t* starts,
                                                 const int32_t* lens,
                                                 const int32_t* dists, int64_t nm) {
    std::vector<uint8_t> out;
    out.reserve(n);
    if (n == 0) return out;
    auto emit_lit = [&](size_t start, size_t end) {
        while (start < end) {
            size_t c = std::min<size_t>(end - start, 32);
            out.push_back((uint8_t)(c - 1));
            out.insert(out.end(), in + start, in + start + c);
            start += c;
        }
    };
    size_t pos = 0;
    for (int64_t i = 0; i < nm; ++i) {
        int64_t sc = starts[i], lc = lens[i], dc = dists[i];
        if (sc < 0 || lc < 0 || dc <= 0) continue;
        size_t s = (size_t)sc, l = (size_t)lc, d = (size_t)dc;
        if (s < pos || s >= n || n - s < 3) continue;
        if (l < 3 || d > 8192 || d > s) continue;
        if (l > 264) l = 264;
        if (l > n - s) l = n - s;
        if (l < 3) continue;
        emit_lit(pos, s);
        size_t off = d - 1;
        if (l <= 8) {
            out.push_back((uint8_t)(((l - 2) << 5) | (off >> 8)));
        } else {
            out.push_back((uint8_t)((7u << 5) | (off >> 8)));
            out.push_back((uint8_t)(l - 9));
        }
        out.push_back((uint8_t)(off & 255));
        pos = s + l;
    }
    emit_lit(pos, n);
    return out;
}

// ------------------------- FastLZ (niveis 1 e 2) ---------------------------
inline void codec_fastlz_extra(std::vector<uint8_t>& out, size_t v, int nivel) {
    if (nivel == 1) {
        out.push_back((uint8_t)v);
    } else {
        while (v >= 255) {
            out.push_back(255);
            v -= 255;
        }
        out.push_back((uint8_t)v);
    }
}

std::vector<uint8_t> codec_fastlz_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 1 : nivel;
    if (lvl != 1 && lvl != 2) throw std::runtime_error("FastLZ: nivel deve ser 1 ou 2");
    if (n == 0) return {};
    std::vector<uint8_t> out;
    out.reserve(n + n / 32 + 16);
    auto emit_literals = [&](size_t start, size_t len) {
        while (len > 0) {
            size_t c = std::min<size_t>(len, 32);
            out.push_back((uint8_t)(c - 1));
            out.insert(out.end(), in + start, in + start + c);
            start += c;
            len -= c;
        }
    };
    auto emit_match = [&](size_t mlen, size_t dist) {
        size_t field = mlen - 2;  // len_field
        size_t d0 = dist - 1;
        if (lvl == 1) {
            if (field < 7) {
                out.push_back((uint8_t)((field << 5) | (d0 >> 8)));
                out.push_back((uint8_t)(d0 & 0xFF));
            } else {
                out.push_back((uint8_t)((7u << 5) | (d0 >> 8)));
                codec_fastlz_extra(out, field - 7, 1);
                out.push_back((uint8_t)(d0 & 0xFF));
            }
        } else {
            if (d0 < 8191) {
                if (field < 7) {
                    out.push_back((uint8_t)((field << 5) | (d0 >> 8)));
                    out.push_back((uint8_t)(d0 & 0xFF));
                } else {
                    out.push_back((uint8_t)((7u << 5) | (d0 >> 8)));
                    codec_fastlz_extra(out, field - 7, 2);
                    out.push_back((uint8_t)(d0 & 0xFF));
                }
            } else {
                size_t far_d = d0 - 8191;
                if (field < 7) {
                    out.push_back((uint8_t)((field << 5) | 31u));
                    out.push_back(255);
                    out.push_back((uint8_t)((far_d >> 8) & 0xFF));
                    out.push_back((uint8_t)(far_d & 0xFF));
                } else {
                    out.push_back((uint8_t)((7u << 5) | 31u));
                    codec_fastlz_extra(out, field - 7, 2);
                    out.push_back(255);
                    out.push_back((uint8_t)((far_d >> 8) & 0xFF));
                    out.push_back((uint8_t)(far_d & 0xFF));
                }
            }
        }
    };
    const size_t HSIZE = 1u << 13;
    std::vector<int32_t> head(HSIZE, -1);
    auto hash3 = [&](size_t p) -> uint32_t {
        uint32_t seq = (uint32_t)in[p] | ((uint32_t)in[p + 1] << 8) | ((uint32_t)in[p + 2] << 16);
        return (uint32_t)(((uint64_t)seq * 2654435769ull) >> (32 - 13)) & (uint32_t)(HSIZE - 1);
    };
    size_t max_dist = (lvl == 2) ? 73725 : 8191;
    size_t pos = 0, anchor = 0;
    while (pos + 4 <= n) {
        size_t best_len = 0, best_dist = 0;
        if (pos + 2 < n) {
            uint32_t h = hash3(pos);
            int32_t cur = head[h];
            head[h] = (int32_t)pos;
            if (cur >= 0 && (size_t)cur < pos) {
                size_t d = pos - (size_t)cur;
                if (d <= max_dist) {
                    size_t maxl = std::min<size_t>(264, n - pos);
                    size_t l = 0;
                    while (l < maxl && in[(size_t)cur + l] == in[pos + l]) ++l;
                    if (l >= 3 && !(lvl == 2 && d >= 8192 && l < 5)) {
                        best_len = l;
                        best_dist = d;
                    }
                }
            }
        }
        if (best_len >= 3) {
            emit_literals(anchor, pos - anchor);
            emit_match(best_len, best_dist);
            for (size_t k = 1; k < best_len && pos + k + 2 < n; ++k)
                head[hash3(pos + k)] = (int32_t)(pos + k);
            pos += best_len;
            anchor = pos;
        } else {
            ++pos;
        }
    }
    emit_literals(anchor, n - anchor);
    if (lvl == 2 && !out.empty()) out[0] |= 0x20;
    return out;
}

std::vector<uint8_t> codec_fastlz_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (len == 0) {
        if (expected == 0) return {};
        throw std::runtime_error("FastLZ truncado");
    }
    int lvl = (int)(p[0] >> 5) + 1;
    if (lvl != 1 && lvl != 2) throw std::runtime_error("FastLZ nivel invalido");
    size_t ip = 0;
    uint32_t ctrl = (uint32_t)(p[ip++] & 31u);
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    while (true) {
        if (ctrl >= 32) {
            uint32_t lf = (ctrl >> 5) - 1;
            uint32_t ofs = (ctrl & 31u) << 8;
            if (lf == 6) {
                uint8_t code = 0;
                do {
                    if (ip >= len) throw std::runtime_error("FastLZ truncado (len)");
                    code = p[ip++];
                    lf += code;
                } while (lvl == 2 && code == 255);
            }
            if (ip >= len) throw std::runtime_error("FastLZ truncado (offset)");
            uint8_t low = p[ip++];
            size_t dist;
            if (lvl == 2 && low == 255 && ofs == (31u << 8)) {
                if (len - ip < 2) throw std::runtime_error("FastLZ truncado (far)");
                uint32_t fard = ((uint32_t)p[ip] << 8) | p[ip + 1];
                ip += 2;
                dist = (size_t)fard + 8192;
            } else {
                dist = (size_t)ofs + low + 1;
            }
            size_t mlen = (size_t)lf + 3;
            if (dist == 0 || dist > out.size())
                throw std::runtime_error("FastLZ distancia invalida");
            if ((uint64_t)mlen > expected - out.size())
                throw std::runtime_error("FastLZ saida maior que o esperado");
            size_t ref = out.size() - dist;
            for (size_t k = 0; k < mlen; ++k) out.push_back(out[ref + k]);
        } else {
            size_t cnt = (size_t)ctrl + 1;
            if (cnt > len - ip) throw std::runtime_error("FastLZ truncado (literal)");
            if ((uint64_t)cnt > expected - out.size())
                throw std::runtime_error("FastLZ saida maior que o esperado");
            out.insert(out.end(), p + ip, p + ip + cnt);
            ip += cnt;
        }
        if (ip >= len) break;
        ctrl = p[ip++];
    }
    if (out.size() != (size_t)expected) throw std::runtime_error("FastLZ tamanho nao confere");
    return out;
}

// ------------------------- LZAV (vendorizado, MIT) -------------------------
std::vector<uint8_t> codec_lzav_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n == 0) return {};
    // mref=5 abaixo: o bound precisa ser o de mref5 (lzav_compress_bound
    // escolhe o de mref6 para entradas grandes, que pode ser menor).
    int bound = lzav::lzav_compress_bound_mref5((int)n);
    if (bound <= 0) throw std::runtime_error("LZAV: compress_bound invalido");
    std::vector<uint8_t> out((size_t)bound);
    int r = lzav::lzav_compress(in, out.data(), (int)n, bound, nullptr, 0, 5);
    if (r <= 0) throw std::runtime_error("LZAV: falha na compressao");
    out.resize((size_t)r);
    return out;
}

std::vector<uint8_t> codec_lzav_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected == 0) {
        if (len == 0) return {};
        throw std::runtime_error("LZAV: dados com tamanho original zero");
    }
    if (len == 0) throw std::runtime_error("LZAV truncado");
    std::vector<uint8_t> out((size_t)expected);
    int r = lzav::lzav_decompress(p, out.data(), (int)len, (int)expected);
    if (r < 0 || (uint64_t)r != expected)
        throw std::runtime_error("LZAV: payload invalido");
    return out;
}

// ------------------------- LZJB --------------------------------------------
std::vector<uint8_t> codec_lzjb_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n == 0) return {};
    const size_t LEMPEL = 1024, WIN = 1023, MATCH_MIN = 3, MATCH_MAX = 65;
    std::vector<int32_t> tab(LEMPEL, -1);
    std::vector<uint8_t> out;
    out.reserve(n);
    size_t copymap_pos = 0;
    uint8_t copymap = 0;
    int bit = 0;
    auto novo_grupo = [&]() {
        copymap_pos = out.size();
        out.push_back(0);
        copymap = 0;
        bit = 0;
    };
    auto gravar_bit = [&]() {
        copymap |= (uint8_t)(1u << bit);
    };
    auto fechar_grupo = [&]() { out[copymap_pos] = copymap; };
    novo_grupo();
    size_t pos = 0;
    while (pos < n) {
        if (bit == 8) {
            fechar_grupo();
            novo_grupo();
        }
        int best_len = 0, best_dist = 0;
        if (pos + 2 < n) {
            uint32_t hash = ((uint32_t)in[pos] << 16) | ((uint32_t)in[pos + 1] << 8) | in[pos + 2];
            hash += hash >> 9;
            hash += hash >> 5;
            int32_t cur = tab[hash & (LEMPEL - 1)];
            tab[hash & (LEMPEL - 1)] = (int32_t)pos;
            if (cur >= 0 && (size_t)cur < pos) {
                size_t d = pos - (size_t)cur;
                if (d <= WIN) {
                    size_t maxl = std::min<size_t>(MATCH_MAX, n - pos);
                    size_t l = 0;
                    while (l < maxl && in[(size_t)cur + l] == in[pos + l]) ++l;
                    if (l >= MATCH_MIN) {
                        best_len = (int)l;
                        best_dist = (int)d;
                    }
                }
            }
        }
        if (best_len >= (int)MATCH_MIN) {
            gravar_bit();
            out.push_back((uint8_t)(((best_len - 3) << 2) | (best_dist >> 8)));
            out.push_back((uint8_t)(best_dist & 0xFF));
            ++bit;
            pos += (size_t)best_len;
        } else {
            out.push_back(in[pos++]);
            ++bit;
        }
    }
    fechar_grupo();
    return out;
}

std::vector<uint8_t> codec_lzjb_dec(const uint8_t* p, size_t len, uint64_t expected) {
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    size_t ip = 0;
    uint8_t copymap = 0;
    int bit = 8;  // forca ler novo mapa no primeiro token
    while (out.size() < expected) {
        if (bit == 8) {
            if (ip >= len) throw std::runtime_error("LZJB truncado (mapa)");
            copymap = p[ip++];
            bit = 0;
        }
        if (copymap & (1u << bit)) {
            if (len - ip < 2) throw std::runtime_error("LZJB truncado (match)");
            uint8_t b0 = p[ip++], b1 = p[ip++];
            size_t mlen = (size_t)(b0 >> 2) + 3;
            size_t dist = (((size_t)b0 << 8) | b1) & 1023u;
            if (dist == 0 || dist > out.size())
                throw std::runtime_error("LZJB distancia invalida");
            if ((uint64_t)mlen > expected - out.size())
                throw std::runtime_error("LZJB saida maior que o esperado");
            size_t ref = out.size() - dist;
            for (size_t k = 0; k < mlen; ++k) out.push_back(out[ref + k]);
        } else {
            if (ip >= len) throw std::runtime_error("LZJB truncado (literal)");
            out.push_back(p[ip++]);
        }
        ++bit;
    }
    if (ip != len) throw std::runtime_error("LZJB com dados extras");
    return out;
}

// ------------------------- Lizard (niveis 10..19, codewords LZ4) -----------
inline void codec_lizard_extra(std::vector<uint8_t>& v, uint64_t x) {
    if (x < 254) {
        v.push_back((uint8_t)x);
    } else if (x <= 0xFFFF) {
        v.push_back(254);
        v.push_back((uint8_t)(x & 0xFF));
        v.push_back((uint8_t)((x >> 8) & 0xFF));
    } else {
        v.push_back(255);
        v.push_back((uint8_t)(x & 0xFF));
        v.push_back((uint8_t)((x >> 8) & 0xFF));
        v.push_back((uint8_t)((x >> 16) & 0xFF));
    }
}

inline uint64_t codec_lizard_read_len(const uint8_t* lp, size_t llen, size_t& pos) {
    if (pos >= llen) throw std::runtime_error("Lizard truncado (len)");
    uint8_t b = lp[pos++];
    if (b < 254) return b;
    if (b == 254) {
        if (llen - pos < 2) throw std::runtime_error("Lizard truncado (len16)");
        uint64_t v = (uint64_t)lp[pos] | ((uint64_t)lp[pos + 1] << 8);
        pos += 2;
        return v;
    }
    if (llen - pos < 3) throw std::runtime_error("Lizard truncado (len24)");
    uint64_t v = (uint64_t)lp[pos] | ((uint64_t)lp[pos + 1] << 8) | ((uint64_t)lp[pos + 2] << 16);
    pos += 3;
    return v;
}

std::vector<uint8_t> codec_lizard_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 17 : nivel;
    if (lvl < 10 || lvl > 49)
        throw std::runtime_error("Lizard: niveis suportados 10..49 (10..19 codewords LZ4; 20..49 LIZv1/Huffman)");
    if (lvl >= 20) {
        // Niveis LIZv1 (20..29) e LIZv1+Huffman (30..49): implementacao de
        // referencia vendorizada (BSD-2-Clause, third_party/lizard).
        if (n > (size_t)0x7E000000) throw std::runtime_error("Lizard: entrada grande demais");
        int bound = Lizard_compressBound((int)n);
        if (bound <= 0) throw std::runtime_error("Lizard: compressBound invalido");
        static const uint8_t vazio = 0;
        const uint8_t* src = n ? in : &vazio;
        std::vector<uint8_t> out((size_t)bound);
        int r = Lizard_compress((const char*)src, (char*)out.data(), (int)n, bound, lvl);
        if (r <= 0 || r > bound) throw std::runtime_error("Lizard: compressao falhou");
        out.resize((size_t)r);
        return out;
    }
    std::vector<uint8_t> out;
    out.push_back((uint8_t)lvl);
    if (n == 0) return out;
    const size_t BLOCK = 1u << 17;  // 128 KiB
    const size_t HB = 16, HSIZE = 1u << HB;
    for (size_t boff = 0; boff < n; boff += BLOCK) {
        size_t blen = std::min(BLOCK, n - boff);
        const uint8_t* b = in + boff;
        if (blen < 20) {
            out.push_back(128);
            codec_lz_put24le(out, (uint32_t)blen);
            out.insert(out.end(), b, b + blen);
            continue;
        }
        std::vector<uint8_t> flags, lits;
        std::vector<int32_t> head(HSIZE, -1);
        auto hash4 = [&](size_t p) -> uint32_t {
            return (codec_lz_read32le(b + p) * 2654435761u) >> (32 - HB);
        };
        size_t pos = 0, anchor = 0;
        while (pos + 20 <= blen) {
            uint32_t h = hash4(pos);
            int32_t cur = head[h];
            head[h] = (int32_t)pos;
            size_t best_len = 0, best_dist = 0;
            size_t maxl = blen - 16 - pos;
            if (cur >= 0 && (size_t)cur < pos) {
                size_t dist = pos - (size_t)cur;
                if (dist <= 65535 && maxl >= 4) {
                    size_t l = 0;
                    while (l < maxl && b[(size_t)cur + l] == b[pos + l]) ++l;
                    if (l >= 4) {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
            if (best_len >= 4) {
                // Lizard LZ4-codewords: nibble baixo = literais, alto = match-4
                // (diferente do LZ4 block padrao; ver lizard_compress_lz4.h).
                size_t lit = pos - anchor;
                size_t ml = best_len - 4;
                size_t lit_nib = lit < 15 ? lit : 15;
                size_t ml_nib = ml < 15 ? ml : 15;
                flags.push_back((uint8_t)((ml_nib << 4) | lit_nib));
                if (lit >= 15) codec_lizard_extra(lits, lit - 15);
                lits.insert(lits.end(), b + anchor, b + pos);
                uint16_t off = (uint16_t)best_dist;
                lits.push_back((uint8_t)(off & 255));
                lits.push_back((uint8_t)(off >> 8));
                if (ml >= 15) codec_lizard_extra(lits, ml - 15);
                pos += best_len;
                anchor = pos;
            } else {
                ++pos;
            }
        }
        lits.insert(lits.end(), b + anchor, b + blen);
        size_t block_total = 1 + 5 * 3 + flags.size() + lits.size();
        bool comp = (blen - anchor >= 16) && flags.size() > 0 &&
                    (block_total + block_total / 32 + 512 <= blen);
        if (!comp) {
            out.push_back(128);
            codec_lz_put24le(out, (uint32_t)blen);
            out.insert(out.end(), b, b + blen);
        } else {
            out.push_back(0);  // header: streams sem Huffman, LZ4 codewords
            codec_lz_put24le(out, 0);  // len stream vazio
            codec_lz_put24le(out, 0);  // offset16 vazio
            codec_lz_put24le(out, 0);  // offset24 vazio
            codec_lz_put24le(out, (uint32_t)flags.size());
            out.insert(out.end(), flags.begin(), flags.end());
            codec_lz_put24le(out, (uint32_t)lits.size());
            out.insert(out.end(), lits.begin(), lits.end());
        }
    }
    return out;
}

std::vector<uint8_t> codec_lizard_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (len == 0) {
        if (expected == 0) return {};
        throw std::runtime_error("Lizard truncado");
    }
    size_t ip = 0;
    uint8_t lvl = p[ip++];
    if (lvl < 10 || lvl > 49)
        throw std::runtime_error("Lizard: nivel/codewords nao suportado (10..49)");
    if (lvl >= 20) {
        if (len > (size_t)0x7FFFFFFF || expected > (size_t)0x7FFFFFFF)
            throw std::runtime_error("Lizard: tamanho grande demais");
        if (expected == 0) {
            if (len == 1) return {};
            throw std::runtime_error("Lizard: tamanho nao confere");
        }
        std::vector<uint8_t> out((size_t)expected);
        int r = Lizard_decompress_safe((const char*)p, (char*)out.data(),
                                       (int)len, (int)expected);
        if (r < 0 || (uint64_t)r != expected)
            throw std::runtime_error("Lizard: descompressao falhou ou tamanho nao confere");
        return out;
    }
    std::vector<uint8_t> out;
    out.reserve((size_t)expected);
    while (ip < len) {
        if (ip >= len) throw std::runtime_error("Lizard truncado (header)");
        uint8_t hdr = p[ip++];
        if (hdr == 128) {
            if (len - ip < 3) throw std::runtime_error("Lizard truncado (uncompressed)");
            uint32_t blen = codec_lz_read24le(p + ip);
            ip += 3;
            if (blen > len - ip) throw std::runtime_error("Lizard bloco uncompressed truncado");
            if ((uint64_t)blen > expected - out.size())
                throw std::runtime_error("Lizard saida maior que o esperado");
            out.insert(out.end(), p + ip, p + ip + blen);
            ip += blen;
            continue;
        }
        if (hdr != 0)
            throw std::runtime_error("Lizard: bloco com flags/Huffman nao suportado");
        const uint8_t* campos[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        uint32_t lens[5] = {0, 0, 0, 0, 0};
        bool vazio_obrig[5] = {true, true, true, false, false};
        for (int s = 0; s < 5; ++s) {
            if (len - ip < 3) throw std::runtime_error("Lizard truncado (streams)");
            uint32_t sl = codec_lz_read24le(p + ip);
            ip += 3;
            if (sl > len - ip) throw std::runtime_error("Lizard stream truncado");
            campos[s] = p + ip;
            lens[s] = sl;
            ip += sl;
            if (vazio_obrig[s] && sl != 0)
                throw std::runtime_error("Lizard: stream nao vazio em codewords LZ4");
        }
        const uint8_t* flags = campos[3];
        size_t flen = lens[3];
        const uint8_t* lits = campos[4];
        size_t llen = lens[4];
        size_t fp = 0, lp = 0;
        while (fp < flen) {
            uint8_t token = flags[fp++];
            size_t lit = (size_t)(token & 15);
            if (lit == 15) {
                uint64_t v = codec_lizard_read_len(lits, llen, lp);
                if (v > expected) throw std::runtime_error("Lizard lit length invalida");
                lit += (size_t)v;
            }
            if (lit > llen - lp) throw std::runtime_error("Lizard literais truncados");
            if ((uint64_t)lit > expected - out.size())
                throw std::runtime_error("Lizard saida maior que o esperado");
            out.insert(out.end(), lits + lp, lits + lp + lit);
            lp += lit;
            if (llen - lp < 2) throw std::runtime_error("Lizard truncado (offset)");
            uint16_t off = codec_lz_read16le(lits + lp);
            lp += 2;
            if (off == 0 || (size_t)off > out.size())
                throw std::runtime_error("Lizard distancia invalida");
            size_t ml = (size_t)(token >> 4);
            if (ml == 15) {
                uint64_t v = codec_lizard_read_len(lits, llen, lp);
                if (v > expected) throw std::runtime_error("Lizard match length invalido");
                ml += (size_t)v;
            }
            ml += 4;
            if ((uint64_t)ml > expected - out.size())
                throw std::runtime_error("Lizard saida maior que o esperado");
            size_t ref = out.size() - off;
            for (size_t k = 0; k < ml; ++k) out.push_back(out[ref + k]);
        }
        // ultimos literais: todo o restante do stream de literais
        size_t tail = llen - lp;
        if ((uint64_t)tail > expected - out.size())
            throw std::runtime_error("Lizard saida maior que o esperado");
        out.insert(out.end(), lits + lp, lits + llen);
    }
    if (out.size() != (size_t)expected) throw std::runtime_error("Lizard tamanho nao confere");
    return out;
}
