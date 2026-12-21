// Formatos legados e contêineres standalone da Fase 6/Onda 4.
// Incluído dentro de gpurar_codecs_impl.h (namespace anônimo de gpurar_core.cpp).
//
//   - ID 28 LZH/LHA: decodifica arquivos .lzh/.lha (lhasa ISC vendorizado:
//     -lh0-..-lh7-, -lhx-, -lk7-, -lz4-, -lz5-, -lzs-, -pm0-..-pm2-) e
//     codifica com -lh5- próprio (LZ77 16 KiB + Huffman por bloco) ou -lh0-.
//   - .Z (compress/LZW Unix): encoder/decoder próprios (9..16 bits, block mode).
//   - gzip (RFC 1952): cabeçalho/trailer CRC32+ISIZE em volta do Deflate.
//   - contêineres standalone: gzip, bzip2, xz, LZMA-alone, Zstd, Brotli,
//     LZ4 frame, LZFSE, .Z, ZPAQ e LZH (API gpurar_container_api.h).

// ---------------------------------------------------------------------------
// 28 - LZH/LHA
// ---------------------------------------------------------------------------
static uint16_t gpurar_lha_crc16(const uint8_t* p, size_t n) {
    uint16_t crc = 0;
    if (n) lha_crc16_buf(&crc, const_cast<uint8_t*>(p), n);
    return crc;
}

struct GpurarLzhTok {
    uint16_t len;   // 0 = literal
    uint16_t dist;  // 1..16384
    uint8_t lit;
};

static void gpurar_lha_put_len(CodecBitWriterMSB& bw, int len) {
    if (len < 0 || len > 28) throw std::runtime_error("LZH: comprimento de codigo invalido");
    if (len < 7) {
        bw.put((uint64_t)len, 3);
        return;
    }
    bw.put(7, 3);
    if (len > 7) bw.put((1ull << (len - 7)) - 1ull, len - 7);
    bw.put(0, 1);
}

static inline int gpurar_lha_off_bits(uint32_t off) {
    if (off == 0) return 0;
    if (off == 1) return 1;
    int k = 0;
    uint32_t t = off;
    while (t) { ++k; t >>= 1; }
    return k;  // 2..14 para off 2..16383
}

static void gpurar_lzh_emit_block(CodecBitWriterMSB& bw,
                                  const std::vector<GpurarLzhTok>& toks) {
    size_t m = toks.size();
    if (m == 0 || m > 65535) throw std::runtime_error("LZH: bloco invalido");
    std::vector<uint64_t> counts(510, 0);
    std::vector<uint64_t> offc(15, 0);
    int max_code = 255;
    for (const GpurarLzhTok& t : toks) {
        if (t.len == 0) {
            counts[t.lit]++;
        } else {
            if (t.len < 3 || t.len > 256 || t.dist < 1 || t.dist > 16384)
                throw std::runtime_error("LZH: token invalido");
            int code = (int)t.len - 3 + 256;
            counts[(size_t)code]++;
            if (code > max_code) max_code = code;
            int k = gpurar_lha_off_bits((uint32_t)t.dist - 1u);
            offc[(size_t)k]++;
        }
    }
    int N = std::max(256, max_code + 1);
    if (N > 510) throw std::runtime_error("LZH: tabela de codigos grande demais");
    std::vector<uint64_t> w((size_t)N);
    for (int i = 0; i < N; ++i) w[(size_t)i] = counts[(size_t)i] ? counts[(size_t)i] : 1;
    std::vector<int> code_len;
    huffman_lengths(w, N, 15, code_len);
    for (int i = 0; i < N; ++i) {
        if (code_len[(size_t)i] <= 0 || code_len[(size_t)i] > 28)
            throw std::runtime_error("LZH: arvore de codigos invalida");
    }
    std::vector<uint32_t> code_codes;
    canonical_codes(code_len, N, code_codes);

    // Tabela temporária (31 símbolos: 0..2 = skip, >=3 = comprimento+2).
    std::vector<uint64_t> tc(31, 0);
    for (int i = 0; i < N; ++i) {
        int sym = code_len[(size_t)i] + 2;
        if (sym < 3 || sym > 30) throw std::runtime_error("LZH: comprimento de codigo grande demais");
        tc[(size_t)sym]++;
    }
    std::vector<int> t_len;
    huffman_lengths(tc, 31, 15, t_len);
    std::vector<uint32_t> t_codes;
    canonical_codes(t_len, 31, t_codes);

    // Tabela de offsets (símbolo = número de bits do offset).
    std::vector<uint64_t> ow(15);
    for (int i = 0; i < 15; ++i) ow[(size_t)i] = offc[(size_t)i] ? offc[(size_t)i] : 1;
    std::vector<int> o_len;
    huffman_lengths(ow, 15, 15, o_len);
    std::vector<uint32_t> o_codes;
    canonical_codes(o_len, 15, o_codes);

    bw.put((uint64_t)m, 16);
    // temp table: n=31, depois dos 3 primeiros comprimentos vem skip 2 bits = 0.
    bw.put(31, 5);
    for (int i = 0; i < 31; ++i) {
        gpurar_lha_put_len(bw, t_len[(size_t)i]);
        if (i == 2) bw.put(0, 2);
    }
    // code table: n = N, cada comprimento L é o símbolo L+2 na temp tree.
    bw.put((uint64_t)N, 9);
    for (int i = 0; i < N; ++i) {
        int sym = code_len[(size_t)i] + 2;
        if (t_len[(size_t)sym] <= 0) throw std::runtime_error("LZH: temp tree invalida");
        bw.put(t_codes[(size_t)sym], t_len[(size_t)sym]);
    }
    // offset table: n=15
    bw.put(15, 4);
    for (int i = 0; i < 15; ++i) gpurar_lha_put_len(bw, o_len[(size_t)i]);

    for (const GpurarLzhTok& t : toks) {
        if (t.len == 0) {
            int code = t.lit;
            bw.put(code_codes[(size_t)code], code_len[(size_t)code]);
        } else {
            int code = (int)t.len - 3 + 256;
            bw.put(code_codes[(size_t)code], code_len[(size_t)code]);
            uint32_t off = (uint32_t)t.dist - 1u;
            int k = gpurar_lha_off_bits(off);
            bw.put(o_codes[(size_t)k], o_len[(size_t)k]);
            if (k >= 2) {
                uint32_t low = off - (1u << (k - 1));
                bw.put(low, k - 1);
            }
        }
    }
}

static inline uint32_t gpurar_lzh_hash3(const uint8_t* p) {
    uint32_t h = (uint32_t)p[0] * 257u + p[1];
    h = h * 257u + p[2];
    return (h * 2654435761u) >> 16;  // 16 bits
}

static std::vector<uint8_t> gpurar_lzh_lh5_body(const uint8_t* in, size_t n) {
    CodecBitWriterMSB bw;
    if (n == 0) return bw.out;
    const size_t JANELA = 16384;
    std::vector<int32_t> head(65536, -1);
    std::vector<int32_t> prev(n, -1);
    auto inserir = [&](size_t p) {
        if (p + 2 >= n) return;
        uint32_t h = gpurar_lzh_hash3(in + p);
        prev[p] = head[h];
        head[h] = (int32_t)p;
    };
    std::vector<GpurarLzhTok> bloco;
    bloco.reserve(32768);
    auto flush = [&]() {
        if (!bloco.empty()) {
            gpurar_lzh_emit_block(bw, bloco);
            bloco.clear();
        }
    };
    size_t i = 0;
    while (i < n) {
        size_t best_len = 0, best_dist = 0;
        if (i + 2 < n) {
            uint32_t h = gpurar_lzh_hash3(in + i);
            int32_t cand = head[h];
            size_t minp = i > JANELA ? i - JANELA : 0;
            size_t maxl = std::min<size_t>(256, n - i);
            int chain = 0;
            while (cand >= 0 && chain < 64) {
                size_t cp = (size_t)cand;
                if (cp < minp || cp >= i) break;
                if (in[cp] == in[i]) {
                    size_t l = 0;
                    while (l < maxl && in[cp + l] == in[i + l]) ++l;
                    if (l > best_len) {
                        best_len = l;
                        best_dist = i - cp;
                        if (l == maxl) break;
                    }
                }
                cand = prev[cp];
                ++chain;
            }
            // Insere a posição atual depois de procurar (não casa consigo).
            prev[i] = head[h];
            head[h] = (int32_t)i;
        }
        if (best_len >= 3) {
            GpurarLzhTok t;
            t.len = (uint16_t)best_len;
            t.dist = (uint16_t)best_dist;
            t.lit = 0;
            bloco.push_back(t);
            for (size_t k = 1; k < best_len; ++k) inserir(i + k);
            i += best_len;
        } else {
            GpurarLzhTok t;
            t.len = 0;
            t.dist = 0;
            t.lit = in[i];
            bloco.push_back(t);
            ++i;
        }
        if (bloco.size() >= 32768) flush();
    }
    flush();
    bw.flush();
    return bw.out;
}

static void gpurar_put32le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

static std::vector<uint8_t> gpurar_lha_montar(const uint8_t* in, size_t n,
                                              const uint8_t* corpo, size_t corpo_len,
                                              const char* metodo) {
    static const char nome[] = "dados";
    size_t plen = sizeof(nome) - 1;
    size_t header_len = 22 + plen;
    if (header_len > 255) throw std::runtime_error("LZH: cabecalho grande demais");
    if (n > 0xFFFFFFFFull || corpo_len > 0xFFFFFFFFull)
        throw std::runtime_error("LZH: tamanho grande demais");
    std::vector<uint8_t> out(2 + header_len + corpo_len + 1, 0);
    out[0] = (uint8_t)header_len;
    std::memcpy(out.data() + 2, metodo, 5);
    gpurar_put32le(out.data() + 7, (uint32_t)corpo_len);
    gpurar_put32le(out.data() + 11, (uint32_t)n);
    gpurar_put32le(out.data() + 15, 0);
    out[19] = 0x20;
    out[20] = 0;  // level 0
    out[21] = (uint8_t)plen;
    std::memcpy(out.data() + 22, nome, plen);
    uint16_t crc = gpurar_lha_crc16(in, n);
    out[22 + plen] = (uint8_t)crc;
    out[23 + plen] = (uint8_t)(crc >> 8);
    uint8_t soma = 0;
    for (size_t i = 2; i < 2 + header_len; ++i) soma = (uint8_t)(soma + out[i]);
    out[1] = soma;
    if (corpo_len) std::memcpy(out.data() + 2 + header_len, corpo, corpo_len);
    return out;
}

std::vector<uint8_t> codec_lzh_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n > GPURAR_MAX_CHUNK) throw std::runtime_error("LZH: entrada grande demais");
    if (n > 0xFFFFFFFFull) throw std::runtime_error("LZH: entrada grande demais");
    std::vector<uint8_t> lh5 = gpurar_lzh_lh5_body(in, n);
    if (lh5.size() < n) return gpurar_lha_montar(in, n, lh5.data(), lh5.size(), "-lh5-");
    return gpurar_lha_montar(in, n, in, n, "-lh0-");
}

struct GpurarLhaMem {
    const uint8_t* p;
    size_t len;
    size_t pos;
};

static int gpurar_lha_mem_read(void* h, void* buf, size_t n) {
    GpurarLhaMem* s = reinterpret_cast<GpurarLhaMem*>(h);
    if (n > (size_t)0x7FFFFFFF) return -1;
    size_t k = s->len - s->pos;
    if (k > n) k = n;
    if (k) {
        std::memcpy(buf, s->p + s->pos, k);
        s->pos += k;
    }
    return (int)k;
}

static bool gpurar_lha_metodo_conhecido(const uint8_t* m) {
    static const char* metodos[] = {
        "-lh0-", "-lh1-", "-lh4-", "-lh5-", "-lh6-", "-lh7-",
        "-lhx-", "-lk7-", "-lz4-", "-lz5-", "-lzs-", "-pm0-", "-pm1-", "-pm2-"
    };
    for (const char* s : metodos)
        if (std::memcmp(m, s, 5) == 0) return true;
    return false;
}

// expected == UINT64_MAX => usa o tamanho declarado no cabeçalho LHA (e limita
// por max_out); caso contrário exige tamanho exato.
static std::vector<uint8_t> codec_lzh_dec_impl(const uint8_t* p, size_t len,
                                               uint64_t expected, uint64_t max_out) {
    if (len < 18 || len < 24) throw std::runtime_error("LZH: payload truncado");
    if (p[2] != '-' || p[6] != '-')
        throw std::runtime_error("LZH: assinatura de cabecalho ausente/invalida");
    if (p[20] > 3) throw std::runtime_error("LZH: nivel de cabecalho invalido");
    if (!gpurar_lha_metodo_conhecido(p + 2))
        throw std::runtime_error("LZH: metodo de compressao nao suportado");
    if (max_out > GPURAR_MAX_SAIDA_PADRAO) max_out = GPURAR_MAX_SAIDA_PADRAO;
    GpurarLhaMem st{p, len, 0};
    LHAInputStreamType tipo;
    tipo.read = gpurar_lha_mem_read;
    tipo.skip = nullptr;
    tipo.close = nullptr;
    LHAInputStream* is = lha_input_stream_new(&tipo, &st);
    if (!is) throw std::runtime_error("LZH: falha ao criar stream");
    LHABasicReader* br = lha_basic_reader_new(is);
    if (!br) {
        lha_input_stream_free(is);
        throw std::runtime_error("LZH: falha ao criar leitor");
    }
    try {
        LHAFileHeader* fh = lha_basic_reader_next_file(br);
        if (!fh) throw std::runtime_error("LZH: cabecalho invalido/truncado");
        size_t header_consumido = st.pos;
        if (std::strcmp(fh->compress_method, "-lhd-") == 0 ||
            fh->filename == nullptr)
            throw std::runtime_error("LZH: diretorio/entrada sem arquivo nao suportado");
        size_t ulen = fh->length;
        size_t clen = fh->compressed_length;
        if ((uint64_t)ulen > max_out)
            throw std::runtime_error("LZH: saida excede o limite (zip bomb?)");
        if (expected != UINT64_MAX && (uint64_t)ulen != expected)
            throw std::runtime_error("LZH: tamanho original nao confere");
        if (clen > len || header_consumido > len - clen)
            throw std::runtime_error("LZH: dados comprimidos truncados");
        size_t end_data = header_consumido + clen;
        LHADecoder* dec = lha_basic_reader_decode(br);
        if (!dec) throw std::runtime_error("LZH: metodo nao suportado ou falha no decoder");
        std::vector<uint8_t> out(ulen);
        size_t done = 0;
        while (done < ulen) {
            size_t r = lha_decoder_read(dec, out.data() + done, ulen - done);
            if (r == 0) break;
            done += r;
        }
        bool ok_len = (done == ulen);
        bool ok_crc = (lha_decoder_get_length(dec) == ulen &&
                       lha_decoder_get_crc(dec) == fh->crc);
        lha_decoder_free(dec);
        if (!ok_len || !ok_crc)
            throw std::runtime_error("LZH: descompressao falhou (tamanho/CRC16 nao confere)");
        // O arquivo termina nos dados comprimidos;bytes extras só são aceitos
        // se forem o terminador NUL padrão do LHA (ou padding 0x1A do PMarc).
        if (st.pos > end_data)
            throw std::runtime_error("LZH: leitura alem dos dados comprimidos");
        if (st.pos != end_data)
            throw std::runtime_error("LZH: stream comprimido com bytes nao consumidos");
        for (size_t i = end_data; i < len; ++i) {
            uint8_t b = p[i];
            if (b == 0x00) continue;
            if (p[2] == '-' && p[3] == 'p' && p[4] == 'm' && b == 0x1A) continue;
            throw std::runtime_error("LZH: dados extras/invalidos apos o arquivo");
        }
        lha_basic_reader_free(br);
        lha_input_stream_free(is);
        return out;
    } catch (...) {
        lha_basic_reader_free(br);
        lha_input_stream_free(is);
        throw;
    }
}

std::vector<uint8_t> codec_lzh_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("LZH: saida grande demais");
    return codec_lzh_dec_impl(p, len, expected, expected);
}

// ---------------------------------------------------------------------------
// .Z (Unix compress / LZW) - encoder/decoder próprios
// ---------------------------------------------------------------------------
struct GpurarBitWriterLSB {
    std::vector<uint8_t> out;
    uint64_t acc = 0;
    int bits = 0;
    void put(uint32_t v, int n) {
        if (n <= 0) return;
        acc |= ((uint64_t)v & ((1ull << n) - 1ull)) << bits;
        bits += n;
        while (bits >= 8) {
            out.push_back((uint8_t)(acc & 0xFF));
            acc >>= 8;
            bits -= 8;
        }
    }
    void flush() {
        if (bits > 0) {
            out.push_back((uint8_t)(acc & 0xFF));
            acc = 0;
            bits = 0;
        }
    }
};

struct GpurarBitReaderLSB {
    const uint8_t* p;
    size_t len;
    size_t pos;
    uint64_t acc = 0;
    int bits = 0;
    bool get(int n, uint32_t& out) {
        while (bits < n && pos < len) {
            acc |= (uint64_t)p[pos++] << bits;
            bits += 8;
        }
        if (bits < n) return false;
        out = (uint32_t)(acc & ((1ull << n) - 1ull));
        acc >>= n;
        bits -= n;
        return true;
    }
};

std::vector<uint8_t> codec_z_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n > 0xFFFFFFFFull) throw std::runtime_error(".Z: entrada grande demais");
    const int maxbits = 16;
    const uint32_t maxmax = 1u << maxbits;
    std::vector<uint8_t> out;
    out.push_back(0x1F);
    out.push_back(0x9D);
    out.push_back((uint8_t)(0x80 | maxbits));
    if (n == 0) return out;
    GpurarBitWriterLSB bw;
    const uint32_t HSIZE = 1u << 17;  // 131072 (carga <= 0.5 para 65279 entradas)
    const uint32_t HMASK = HSIZE - 1;
    std::vector<int32_t> keys(HSIZE, -1);
    std::vector<uint16_t> vals(HSIZE, 0);
    auto hash_key = [&](uint32_t key) -> uint32_t {
        return (key * 2654435761u) >> 15;
    };
    auto procurar = [&](uint32_t key) -> int {
        uint32_t h = hash_key(key) & HMASK;
        for (uint32_t it = 0; it < HSIZE; ++it) {
            int32_t k = keys[h];
            if (k < 0) return -1;
            if ((uint32_t)k == key) return (int)vals[h];
            h = (h + 1) & HMASK;
        }
        return -1;
    };
    auto inserir = [&](uint32_t key, uint16_t code) {
        uint32_t h = hash_key(key) & HMASK;
        while (keys[h] >= 0) h = (h + 1) & HMASK;
        keys[h] = (int32_t)key;
        vals[h] = code;
    };
    auto limpar = [&]() { std::fill(keys.begin(), keys.end(), -1); };
    int n_bits = 9;
    uint32_t maxcode = (1u << n_bits) - 1u;
    uint32_t free_ent = 257;  // 256 = CLEAR
    auto emitir = [&](uint32_t code) {
        bw.put(code, n_bits);
        // Atualiza a largura depois de escrever o código (sincroniza com o
        // decoder: o decoder atualiza após acrescentar a entrada do código).
        if (free_ent > maxcode && n_bits < maxbits) {
            ++n_bits;
            maxcode = (n_bits == maxbits) ? maxmax : ((1u << n_bits) - 1u);
        }
    };
    uint32_t ent = in[0];
    for (size_t i = 1; i < n; ++i) {
        uint8_t c = in[i];
        uint32_t key = (ent << 8) | c;
        int found = procurar(key);
        if (found >= 0) {
            ent = (uint32_t)found;
            continue;
        }
        emitir(ent);
        if (free_ent < maxmax) {
            inserir(key, (uint16_t)free_ent);
            ++free_ent;
        } else {
            // Tabela cheia: emite CLEAR na largura atual e reinicia.
            bw.put(256, n_bits);
            n_bits = 9;
            maxcode = (1u << n_bits) - 1u;
            free_ent = 257;
            limpar();
        }
        ent = c;
    }
    emitir(ent);
    bw.flush();
    out.insert(out.end(), bw.out.begin(), bw.out.end());
    return out;
}

std::vector<uint8_t> codec_z_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len < 3 || p[0] != 0x1F || p[1] != 0x9D)
        throw std::runtime_error(".Z: magic invalido/truncado");
    uint8_t flags = p[2];
    if (flags & 0x60u) throw std::runtime_error(".Z: flags reservadas invalidas");
    int maxbits = (int)(flags & 0x1Fu);
    if (maxbits < 9 || maxbits > 16)
        throw std::runtime_error(".Z: maxbits invalido (use 9..16)");
    bool block_mode = (flags & 0x80u) != 0;
    uint32_t maxmax = 1u << maxbits;
    GpurarBitReaderLSB br{p, len, 3};
    uint32_t width = 9;
    uint32_t maxcode = (1u << width) - 1u;
    uint32_t free_ent = block_mode ? 257u : 256u;
    std::vector<uint16_t> prefix(maxmax, 0);
    std::vector<uint8_t> suffix(maxmax, 0);
    std::vector<uint8_t> stack(maxmax + 8);
    std::vector<uint8_t> out;
    int old = -1;
    uint8_t finchar = 0;
    uint32_t code = 0;
    while (br.get((int)width, code)) {
        if (block_mode && code == 256) {
            width = 9;
            maxcode = (1u << width) - 1u;
            free_ent = 257;
            old = -1;
            continue;
        }
        if (old < 0) {
            if (code >= 256) throw std::runtime_error(".Z: codigo inicial invalido");
            if ((uint64_t)out.size() >= max_out)
                throw std::runtime_error(".Z: saida excede o limite (zip bomb?)");
            out.push_back((uint8_t)code);
            finchar = (uint8_t)code;
            old = (int)code;
            continue;
        }
        uint32_t incode = code;
        size_t sp = 0;
        if (code == free_ent) {
            if (free_ent >= maxmax) throw std::runtime_error(".Z: codigo invalido");
            stack[sp++] = finchar;
            code = (uint32_t)old;
        } else if (code > free_ent) {
            throw std::runtime_error(".Z: codigo fora do dicionario");
        }
        size_t guard = 0;
        while (code >= 256) {
            if (code >= free_ent || sp >= stack.size() || ++guard > maxmax)
                throw std::runtime_error(".Z: cadeia de dicionario invalida");
            stack[sp++] = suffix[code];
            code = prefix[code];
        }
        if (sp >= stack.size()) throw std::runtime_error(".Z: string longa demais");
        stack[sp++] = (uint8_t)code;
        finchar = stack[sp - 1];
        if ((uint64_t)out.size() + (uint64_t)sp > max_out)
            throw std::runtime_error(".Z: saida excede o limite (zip bomb?)");
        for (size_t i = sp; i-- > 0;) out.push_back(stack[i]);
        if (free_ent < maxmax) {
            prefix[free_ent] = (uint16_t)old;
            suffix[free_ent] = finchar;
            ++free_ent;
            if (free_ent > maxcode && width < (uint32_t)maxbits) {
                ++width;
                maxcode = (width == (uint32_t)maxbits) ? maxmax : ((1u << width) - 1u);
            }
        }
        old = (int)incode;
    }
    return out;
}

// ---------------------------------------------------------------------------
// gzip (RFC 1952) em volta do Deflate do núcleo
// ---------------------------------------------------------------------------
static size_t gpurar_gzip_header(const uint8_t* p, size_t len, size_t pos) {
    if (len - pos < 10 || p[pos] != 0x1F || p[pos + 1] != 0x8B)
        throw std::runtime_error("gzip: magic invalido");
    if (p[pos + 2] != 8) throw std::runtime_error("gzip: metodo diferente de Deflate");
    uint8_t flg = p[pos + 3];
    if (flg & 0xE0u) throw std::runtime_error("gzip: flags reservadas invalidas");
    size_t ini = pos;
    pos += 10;
    if (flg & 0x04u) {
        if (len - pos < 2) throw std::runtime_error("gzip: FEXTRA truncado");
        uint16_t xlen = (uint16_t)(p[pos] | ((uint16_t)p[pos + 1] << 8));
        pos += 2;
        if (len - pos < xlen) throw std::runtime_error("gzip: FEXTRA truncado");
        pos += xlen;
    }
    if (flg & 0x08u) {
        while (pos < len && p[pos] != 0) ++pos;
        if (pos >= len) throw std::runtime_error("gzip: FNAME truncado");
        ++pos;
    }
    if (flg & 0x10u) {
        while (pos < len && p[pos] != 0) ++pos;
        if (pos >= len) throw std::runtime_error("gzip: FCOMMENT truncado");
        ++pos;
    }
    if (flg & 0x02u) {
        if (len - pos < 2) throw std::runtime_error("gzip: FHCRC truncado");
        uint32_t hc = crc32_buf(p + ini, pos - ini) & 0xFFFFu;
        uint16_t got = (uint16_t)(p[pos] | ((uint16_t)p[pos + 1] << 8));
        if (got != hc) throw std::runtime_error("gzip: FHCRC nao confere");
        pos += 2;
    }
    return pos;
}

std::vector<uint8_t> container_gzip_enc(const uint8_t* in, size_t n) {
    if ((uint64_t)n > 0xFFFFFFFFull)
        throw std::runtime_error("gzip: entrada maior que 4 GiB-1 nao suportada");
    std::vector<uint8_t> def = deflate_compress_cpp(in, n, 1u << 20, 0, 3, 3, 1,
                                                    nullptr, nullptr);
    std::vector<uint8_t> out;
    out.reserve(10 + def.size() + 8);
    static const uint8_t hdr[10] = {0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0, 0xFF};
    out.insert(out.end(), hdr, hdr + 10);
    out.insert(out.end(), def.begin(), def.end());
    uint32_t crc = crc32_buf(in, n);
    uint32_t isize = (uint32_t)((uint64_t)n & 0xFFFFFFFFull);
    out.push_back((uint8_t)crc); out.push_back((uint8_t)(crc >> 8));
    out.push_back((uint8_t)(crc >> 16)); out.push_back((uint8_t)(crc >> 24));
    out.push_back((uint8_t)isize); out.push_back((uint8_t)(isize >> 8));
    out.push_back((uint8_t)(isize >> 16)); out.push_back((uint8_t)(isize >> 24));
    return out;
}

std::vector<uint8_t> container_gzip_dec(const uint8_t* p, size_t len,
                                        uint64_t max_out,
                                        gpurar_cb_progresso cb, void* user) {
    std::vector<uint8_t> out;
    size_t pos = 0;
    bool qualquer = false;
    while (pos < len) {
        size_t start = gpurar_gzip_header(p, len, pos);
        pos = start;
        size_t consumido = 0;
        std::vector<uint8_t> membro = deflate_decompress_cpp(
            p + pos, len - pos, max_out - (uint64_t)out.size(), cb, user, &consumido);
        if (consumido == 0 || len - pos < consumido + 8)
            throw std::runtime_error("gzip: stream Deflate ou trailer truncado");
        pos += consumido;
        uint32_t crc = (uint32_t)p[pos] | ((uint32_t)p[pos + 1] << 8) |
                       ((uint32_t)p[pos + 2] << 16) | ((uint32_t)p[pos + 3] << 24);
        uint32_t isize = (uint32_t)p[pos + 4] | ((uint32_t)p[pos + 5] << 8) |
                         ((uint32_t)p[pos + 6] << 16) | ((uint32_t)p[pos + 7] << 24);
        pos += 8;
        if (crc32_buf(membro.data(), membro.size()) != crc)
            throw std::runtime_error("gzip: CRC32 nao confere");
        if ((uint32_t)(membro.size() & 0xFFFFFFFFu) != isize)
            throw std::runtime_error("gzip: ISIZE nao confere");
        if ((uint64_t)out.size() + (uint64_t)membro.size() > max_out)
            throw std::runtime_error("gzip: saida excede o limite (zip bomb?)");
        out.insert(out.end(), membro.begin(), membro.end());
        qualquer = true;
    }
    if (!qualquer) throw std::runtime_error("gzip: payload vazio/truncado");
    return out;
}

// ---------------------------------------------------------------------------
// Helpers de descompressão dos contêineres standalone
// ---------------------------------------------------------------------------
std::vector<uint8_t> container_bzip2_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len == 0 || len > 0xFFFFFFFFull)
        throw std::runtime_error("bzip2: payload vazio ou entrada grande demais");
    std::vector<uint8_t> out;
    size_t pos = 0;
    while (pos < len) {
        if (len - pos < 4 || p[pos] != 'B' || p[pos + 1] != 'Z' || p[pos + 2] != 'h')
            throw std::runtime_error("bzip2: magic invalido/dados extras");
        bz_stream s;
        std::memset(&s, 0, sizeof(s));
        size_t restante = len - pos;
        if (restante > 0xFFFFFFFEull) restante = 0xFFFFFFFEull;
        s.next_in = (char*)(p + pos);
        s.avail_in = (unsigned int)restante;
        if (BZ2_bzDecompressInit(&s, 0, 0) != BZ_OK)
            throw std::runtime_error("bzip2: falha ao inicializar decoder");
        bool terminou = false;
        size_t consumido_stream = 0;
        try {
            for (;;) {
                uint8_t buf[65536];
                s.next_out = (char*)buf;
                s.avail_out = (unsigned int)sizeof(buf);
                unsigned antes = s.avail_in;
                int r = BZ2_bzDecompress(&s);
                consumido_stream += (size_t)(antes - s.avail_in);
                size_t produzido = sizeof(buf) - (size_t)s.avail_out;
                if (produzido) {
                    if ((uint64_t)out.size() + produzido > max_out)
                        throw std::runtime_error("bzip2: saida excede o limite (zip bomb?)");
                    out.insert(out.end(), buf, buf + produzido);
                }
                if (r == BZ_STREAM_END) { terminou = true; break; }
                if (r != BZ_OK)
                    throw std::runtime_error("bzip2: stream corrompido");
                if (s.avail_in == 0 && produzido == 0)
                    throw std::runtime_error("bzip2: stream truncado");
            }
            BZ2_bzDecompressEnd(&s);
        } catch (...) {
            BZ2_bzDecompressEnd(&s);
            throw;
        }
        if (!terminou || consumido_stream == 0)
            throw std::runtime_error("bzip2: stream invalido");
        pos += consumido_stream;
    }
    if (pos != len) throw std::runtime_error("bzip2: dados extras");
    return out;
}

// Descobre o tamanho descompactado total de um stream .xz simples pelo
// index/footer (validação completa fica com codec_lzma2_dec).
static uint64_t gpurar_xz_expected_from_index(const uint8_t* p, size_t len) {
    if (len < 12 + 8 + 12)
        throw std::runtime_error("LZMA2/xz: stream truncado");
    gpurar_7z_init_tables();
    static const uint8_t magic[6] = {0xFD, '7', 'z', 'X', 'Z', 0};
    if (std::memcmp(p, magic, 6) != 0)
        throw std::runtime_error("LZMA2/xz: magic invalido");
    if (len < 24) throw std::runtime_error("LZMA2/xz: stream truncado");
    const uint8_t* footer = p + len - 12;
    if (footer[10] != 'Y' || footer[11] != 'Z')
        throw std::runtime_error("LZMA2/xz: stream footer ausente/invalido");
    uint32_t backward = gpurar_xz_read32(footer + 4);
    uint64_t index_size = ((uint64_t)backward + 1ull) * 4ull;
    if (index_size > len - 12 - 12)
        throw std::runtime_error("LZMA2/xz: index fora do stream");
    size_t index_start = len - 12 - (size_t)index_size;
    size_t index_end = len - 12;
    if (p[index_start] != 0)
        throw std::runtime_error("LZMA2/xz: index invalido");
    if (CrcCalc(p + index_start, (size_t)index_size - 4) !=
        gpurar_xz_read32(p + index_end - 4))
        throw std::runtime_error("LZMA2/xz: CRC do index invalido");
    size_t ip = index_start + 1;
    uint64_t nrec = 0;
    if (!gpurar_xz_read_vli(p, index_end - 4, ip, nrec) || nrec > (1ull << 24))
        throw std::runtime_error("LZMA2/xz: registros do index invalidos");
    uint64_t total = 0;
    for (uint64_t i = 0; i < nrec; ++i) {
        uint64_t unp = 0, unpk = 0;
        if (!gpurar_xz_read_vli(p, index_end - 4, ip, unp) ||
            !gpurar_xz_read_vli(p, index_end - 4, ip, unpk))
            throw std::runtime_error("LZMA2/xz: registro do index invalido");
        if (unpk > GPURAR_MAX_SAIDA_PADRAO - total)
            throw std::runtime_error("LZMA2/xz: saida grande demais");
        total += unpk;
    }
    return total;
}

// LZMA-alone com tamanho desconhecido no header (0xFFFFFFFFFFFFFFFF): decodifica
// em streaming até o marcador de fim, respeitando max_out.
static std::vector<uint8_t> gpurar_lzma_alone_stream_dec(const uint8_t* p, size_t len,
                                                         uint64_t max_out) {
    CLzmaDec dec;
    LzmaDec_Construct(&dec);
    SRes ar = LzmaDec_Allocate(&dec, p, 5, &gpurar_7z_allocator);
    if (ar != SZ_OK) {
        LzmaDec_Free(&dec, &gpurar_7z_allocator);
        throw std::runtime_error("LZMA: falha ao alocar decoder");
    }
    LzmaDec_Init(&dec);
    std::vector<uint8_t> out;
    size_t srcPos = 13;
    bool done = false;
    try {
        for (;;) {
            uint8_t tmp[65536];
            size_t outAvail = sizeof(tmp);
            size_t inAvail = len - srcPos;
            ELzmaStatus st = LZMA_STATUS_NOT_SPECIFIED;
            SRes r = LzmaDec_DecodeToBuf(&dec, tmp, &outAvail, p + srcPos, &inAvail,
                                         LZMA_FINISH_ANY, &st);
            srcPos += inAvail;
            if (r != SZ_OK) throw std::runtime_error("LZMA: stream corrompido");
            if (outAvail) {
                if ((uint64_t)out.size() + outAvail > max_out)
                    throw std::runtime_error("LZMA: saida excede o limite (zip bomb?)");
                out.insert(out.end(), tmp, tmp + outAvail);
            }
            if (st == LZMA_STATUS_FINISHED_WITH_MARK) { done = true; break; }
            if (inAvail == 0 && outAvail == 0)
                throw std::runtime_error("LZMA: stream truncado");
        }
    } catch (...) {
        LzmaDec_Free(&dec, &gpurar_7z_allocator);
        throw;
    }
    LzmaDec_Free(&dec, &gpurar_7z_allocator);
    if (!done) throw std::runtime_error("LZMA: fim de stream ausente");
    if (srcPos != len) throw std::runtime_error("LZMA: dados extras ou stream truncado");
    return out;
}

std::vector<uint8_t> container_lzma_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len < 13) throw std::runtime_error("LZMA: payload truncado (header LZMA-alone)");
    CLzmaProps lp;
    if (LzmaProps_Decode(&lp, p, 5) != SZ_OK)
        throw std::runtime_error("LZMA: propriedades invalidas");
    if (lp.dicSize < (1u << 12) || lp.dicSize > (64u << 20))
        throw std::runtime_error("LZMA: dicionario invalido/grande demais");
    uint64_t usize = 0;
    for (int i = 0; i < 8; ++i) usize |= (uint64_t)p[5 + i] << (8 * i);
    if (usize == UINT64_MAX) return gpurar_lzma_alone_stream_dec(p, len, max_out);
    if (usize > max_out)
        throw std::runtime_error("LZMA: saida excede o limite (zip bomb?)");
    if (usize > GPURAR_MAX_SAIDA_PADRAO)
        throw std::runtime_error("LZMA: saida grande demais");
    return codec_lzma_dec(p, len, usize);
}

std::vector<uint8_t> container_zstd_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len == 0) throw std::runtime_error("Zstd: frame vazio/truncado");
    ZSTD_DStream* ds = ZSTD_createDStream();
    if (!ds) throw std::runtime_error("Zstd: falha ao criar decoder");
    size_t r = ZSTD_initDStream(ds);
    if (ZSTD_isError(r)) {
        ZSTD_freeDStream(ds);
        throw std::runtime_error(std::string("Zstd: init falhou (") + ZSTD_getErrorName(r) + ")");
    }
    std::vector<uint8_t> out;
    ZSTD_inBuffer inb;
    inb.src = p; inb.size = len; inb.pos = 0;
    size_t ret = 1;
    try {
        int iter = 0;
        while (inb.pos < len || ret != 0) {
            uint8_t buf[65536];
            ZSTD_outBuffer outb;
            outb.dst = buf; outb.size = sizeof(buf); outb.pos = 0;
            size_t prev_in = inb.pos;
            ret = ZSTD_decompressStream(ds, &outb, &inb);
            if (ZSTD_isError(ret))
                throw std::runtime_error(std::string("Zstd: descompressao falhou (") +
                                         ZSTD_getErrorName(ret) + ")");
            if (outb.pos) {
                if ((uint64_t)out.size() + outb.pos > max_out)
                    throw std::runtime_error("Zstd: saida excede o limite (zip bomb?)");
                out.insert(out.end(), buf, buf + outb.pos);
            }
            if (ret == 0 && inb.pos == len) break;
            if (outb.pos == 0 && inb.pos == prev_in) {
                if (inb.pos == len)
                    throw std::runtime_error("Zstd: frame truncado");
                if (++iter > 1000000)
                    throw std::runtime_error("Zstd: decoder sem progresso");
            }
        }
    } catch (...) {
        ZSTD_freeDStream(ds);
        throw;
    }
    ZSTD_freeDStream(ds);
    if (ret != 0) throw std::runtime_error("Zstd: frame truncado");
    return out;
}

std::vector<uint8_t> container_brotli_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len == 0) throw std::runtime_error("Brotli: payload vazio/truncado");
    void* st = BrotliDecoderCreateInstance(nullptr, nullptr, nullptr);
    if (!st) throw std::runtime_error("Brotli: falha ao inicializar decoder");
    size_t avail_in = len;
    const uint8_t* next_in = p;
    std::vector<uint8_t> out;
    bool ok = false;
    try {
        for (;;) {
            uint8_t buf[65536];
            size_t avail_out = sizeof(buf);
            uint8_t* next_out = buf;
            size_t total_out = 0;
            int r = BrotliDecoderDecompressStream(st, &avail_in, &next_in,
                                                  &avail_out, &next_out, &total_out);
            size_t produzido = sizeof(buf) - avail_out;
            if (produzido) {
                if ((uint64_t)out.size() + produzido > max_out)
                    throw std::runtime_error("Brotli: saida excede o limite (zip bomb?)");
                out.insert(out.end(), buf, buf + produzido);
            }
            if (r == 1) {  // SUCCESS
                if (avail_in != 0) throw std::runtime_error("Brotli: dados extras");
                ok = true;
                break;
            }
            if (r == 3) continue;  // NEEDS_MORE_OUTPUT
            if (r == 2) {          // NEEDS_MORE_INPUT
                if (avail_in == 0) throw std::runtime_error("Brotli: stream truncado");
                continue;
            }
            throw std::runtime_error("Brotli: stream corrompido");
        }
    } catch (...) {
        BrotliDecoderDestroyInstance(st);
        throw;
    }
    BrotliDecoderDestroyInstance(st);
    if (!ok) throw std::runtime_error("Brotli: descompressao falhou");
    return out;
}

std::vector<uint8_t> container_lzfse_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (len < 4) throw std::runtime_error("LZFSE: payload vazio/truncado");
    if (p[0] != 'b' || p[1] != 'v' || p[2] != 'x' ||
        (p[3] != '-' && p[3] != '1' && p[3] != '2' && p[3] != 'n'))
        throw std::runtime_error("LZFSE: magic do primeiro bloco invalido");
    uint32_t tail = (uint32_t)p[len - 4] | ((uint32_t)p[len - 3] << 8) |
                    ((uint32_t)p[len - 2] << 16) | ((uint32_t)p[len - 1] << 24);
    if (tail != 0x24787662u)
        throw std::runtime_error("LZFSE: fim de stream (EOS) ausente/invalido");
    if (max_out > GPURAR_MAX_SAIDA_PADRAO) max_out = GPURAR_MAX_SAIDA_PADRAO;
    uint64_t cap = std::min<uint64_t>(max_out + 1, 65536);
    if (cap < 1) cap = 1;
    for (int it = 0; it < 64; ++it) {
        std::vector<uint8_t> out((size_t)cap);
        size_t r = lzfse_decode_buffer(out.data(), out.size(), p, len, nullptr);
        if (r > max_out)
            throw std::runtime_error("LZFSE: saida excede o limite (zip bomb?)");
        if (r < cap) {
            out.resize(r);
            return out;
        }
        if (cap > max_out) {
            // Ja decodificou com cap=max_out+1 sem truncar: r>max_out.
            throw std::runtime_error("LZFSE: saida excede o limite (zip bomb?)");
        }
        uint64_t novo = std::min<uint64_t>(max_out + 1, cap * 2);
        if (novo <= cap) throw std::runtime_error("LZFSE: saida grande demais");
        cap = novo;
    }
    throw std::runtime_error("LZFSE: descompressao falhou");
}

std::vector<uint8_t> container_lz4_dec(const uint8_t* p, size_t len, uint64_t max_out) {
    if (max_out > GPURAR_MAX_SAIDA_PADRAO) max_out = GPURAR_MAX_SAIDA_PADRAO;
    return codec_lz4_frame_dec(p, len, max_out);
}

// ---------------------------------------------------------------------------
// API interna de contêineres
// ---------------------------------------------------------------------------
struct GpurarContainerDef {
    int id;
    const char* nome;
    const char* descricao;
    int nivel_min;
    int nivel_max;
};

static const GpurarContainerDef kContainers[] = {
    {GPURAR_CONTAINER_GZIP, "gzip", "gzip RFC 1952 (membros concatenados; CRC32/ISIZE)", 0, 9},
    {GPURAR_CONTAINER_BZIP2, "bzip2", "bzip2 standalone (BZh; membros concatenados)", 1, 9},
    {GPURAR_CONTAINER_XZ, "xz", "xz/LZMA2 (stream unico, multiplos blocos, checks do .xz)", 1, 9},
    {GPURAR_CONTAINER_LZMA, "lzma", "LZMA-alone (.lzma; header de 13 B)", 1, 9},
    {GPURAR_CONTAINER_ZSTD, "zstd", "Zstandard frame (RFC 8878)", 1, 19},
    {GPURAR_CONTAINER_BROTLI, "brotli", "Brotli raw (RFC 7932)", 1, 11},
    {GPURAR_CONTAINER_LZ4, "lz4", "LZ4 frame (magic 0x184D2204)", 0, 12},
    {GPURAR_CONTAINER_LZFSE, "lzfse", "LZFSE stream (Apple, EOS 0x24787662)", 0, 0},
    {GPURAR_CONTAINER_Z, "z", "Unix compress .Z (LZW 9..16 bits, block mode)", 0, 0},
    {GPURAR_CONTAINER_ZPAQ, "zpaq", "ZPAQ standalone (libzpaq 7.15, bloco nivel 2)", 1, 5},
    {GPURAR_CONTAINER_LZH, "lzh", "LHA/LZH standalone (lhasa ISC + encoder LH5/LH0)", 0, 0},
};
static const size_t kContainersTotal = sizeof(kContainers) / sizeof(kContainers[0]);

static const GpurarContainerDef* container_por_id(int id) {
    for (const auto& d : kContainers)
        if (d.id == id) return &d;
    return nullptr;
}

static const GpurarContainerDef* container_por_nome(const char* nome) {
    if (!nome || !*nome) return nullptr;
    char low[32];
    size_t n = std::strlen(nome);
    if (n >= sizeof(low)) return nullptr;
    for (size_t i = 0; i <= n; ++i) {
        unsigned char c = (unsigned char)nome[i];
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        low[i] = (char)c;
    }
    if (std::strcmp(low, "gz") == 0) return container_por_id(GPURAR_CONTAINER_GZIP);
    if (std::strcmp(low, "bz2") == 0) return container_por_id(GPURAR_CONTAINER_BZIP2);
    if (std::strcmp(low, "zst") == 0) return container_por_id(GPURAR_CONTAINER_ZSTD);
    if (std::strcmp(low, "br") == 0) return container_por_id(GPURAR_CONTAINER_BROTLI);
    if (std::strcmp(low, "compress") == 0 || std::strcmp(low, "lzwz") == 0)
        return container_por_id(GPURAR_CONTAINER_Z);
    if (std::strcmp(low, "lha") == 0) return container_por_id(GPURAR_CONTAINER_LZH);
    // "z" maiúsculo era normalizado para "z": use o id direto.
    if (std::strcmp(low, "z") == 0) return container_por_id(GPURAR_CONTAINER_Z);
    for (const auto& d : kContainers)
        if (std::strcmp(d.nome, low) == 0) return &d;
    return nullptr;
}

static int container_detectar_impl(const uint8_t* p, size_t n) {
    if (!p) return -1;
    if (n >= 2 && p[0] == 0x1F && p[1] == 0x8B) return GPURAR_CONTAINER_GZIP;
    if (n >= 4 && p[0] == 'B' && p[1] == 'Z' && p[2] == 'h' &&
        p[3] >= '1' && p[3] <= '9') return GPURAR_CONTAINER_BZIP2;
    if (n >= 6 && p[0] == 0xFD && p[1] == '7' && p[2] == 'z' &&
        p[3] == 'X' && p[4] == 'Z' && p[5] == 0) return GPURAR_CONTAINER_XZ;
    if (n >= 4 && p[0] == 0x28 && p[1] == 0xB5 && p[2] == 0x2F && p[3] == 0xFD)
        return GPURAR_CONTAINER_ZSTD;
    if (n >= 4 && p[0] == 0x04 && p[1] == 0x22 && p[2] == 0x4D && p[3] == 0x18)
        return GPURAR_CONTAINER_LZ4;
    if (n >= 4 && p[0] == 'b' && p[1] == 'v' && p[2] == 'x' &&
        (p[3] == '-' || p[3] == '1' || p[3] == '2' || p[3] == 'n'))
        return GPURAR_CONTAINER_LZFSE;
    if (n >= 3 && p[0] == 0x1F && p[1] == 0x9D) return GPURAR_CONTAINER_Z;
    if (n >= 13) {
        static const uint8_t tag[13] = {0x37, 0x6B, 0x53, 0x74, 0xA0, 0x31, 0x83,
                                        0xD3, 0x8C, 0xB2, 0x28, 0xB0, 0xD3};
        if (std::memcmp(p, tag, 13) == 0) return GPURAR_CONTAINER_ZPAQ;
    }
    // LZH/LHA: cabeçalho level 0..3 com método "-xx?-".
    if (n >= 24 && p[2] == '-' && p[6] == '-' && p[20] <= 3 &&
        gpurar_lha_metodo_conhecido(p + 2))
        return GPURAR_CONTAINER_LZH;
    // LZMA-alone: propriedades plausíveis + dicionário potência de 2.
    if (n >= 13 && p[0] < 225) {
        uint32_t dic = (uint32_t)p[1] | ((uint32_t)p[2] << 8) |
                       ((uint32_t)p[3] << 16) | ((uint32_t)p[4] << 24);
        if (dic >= (1u << 12) && dic <= (64u << 20) && (dic & 3u) == 0)
            return GPURAR_CONTAINER_LZMA;
    }
    return -1;
}

static void container_validar_nivel(const GpurarContainerDef& d, int nivel) {
    if (d.nivel_min == 0 && d.nivel_max == 0) {
        if (nivel != 0)
            throw std::runtime_error(std::string("formato ") + d.nome +
                                     " nao aceita nivel (use 0)");
    } else if (nivel != 0 && (nivel < d.nivel_min || nivel > d.nivel_max)) {
        throw std::runtime_error(std::string("nivel invalido para ") + d.nome +
                                 " (0=default; niveis " +
                                 std::to_string(d.nivel_min) + ".." +
                                 std::to_string(d.nivel_max) + ")");
    }
}

std::vector<uint8_t> container_compress_interno(int id, const uint8_t* in, size_t n,
                                                int nivel) {
    const GpurarContainerDef* d = container_por_id(id);
    if (!d) throw std::runtime_error("formato/container invalido");
    container_validar_nivel(*d, nivel);
    if (n > GPURAR_MAX_SAIDA_PADRAO) throw std::runtime_error("entrada grande demais");
    switch (id) {
        case GPURAR_CONTAINER_GZIP: return container_gzip_enc(in, n);
        case GPURAR_CONTAINER_BZIP2: return codec_bzip2_enc(in, n, nivel);
        case GPURAR_CONTAINER_XZ: return codec_lzma2_enc(in, n, nivel);
        case GPURAR_CONTAINER_LZMA: return codec_lzma_enc(in, n, nivel);
        case GPURAR_CONTAINER_ZSTD: return codec_zstd_enc(in, n, nivel);
        case GPURAR_CONTAINER_BROTLI: return codec_brotli_enc(in, n, nivel);
        case GPURAR_CONTAINER_LZ4: return codec_lz4_frame_enc(in, n, nivel);
        case GPURAR_CONTAINER_LZFSE: return codec_lzfse_enc(in, n, nivel);
        case GPURAR_CONTAINER_Z: return codec_z_enc(in, n, nivel);
        case GPURAR_CONTAINER_ZPAQ: return codec_zpaq_enc(in, n, nivel);
        case GPURAR_CONTAINER_LZH: return codec_lzh_enc(in, n, nivel);
        default: throw std::runtime_error("formato/container invalido");
    }
}

std::vector<uint8_t> container_decompress_interno(int id, const uint8_t* p, size_t len,
                                                  uint64_t max_out,
                                                  gpurar_cb_progresso cb, void* user) {
    const GpurarContainerDef* d = container_por_id(id);
    if (!d) throw std::runtime_error("formato/container invalido");
    if (max_out > GPURAR_MAX_SAIDA_ABS) max_out = GPURAR_MAX_SAIDA_ABS;
    switch (id) {
        case GPURAR_CONTAINER_GZIP:
            return container_gzip_dec(p, len, max_out, cb, user);
        case GPURAR_CONTAINER_BZIP2:
            return container_bzip2_dec(p, len, max_out);
        case GPURAR_CONTAINER_XZ: {
            uint64_t total = gpurar_xz_expected_from_index(p, len);
            if (total > max_out)
                throw std::runtime_error("LZMA2/xz: saida excede o limite (zip bomb?)");
            return codec_lzma2_dec(p, len, total);
        }
        case GPURAR_CONTAINER_LZMA:
            return container_lzma_dec(p, len, max_out);
        case GPURAR_CONTAINER_ZSTD:
            return container_zstd_dec(p, len, max_out);
        case GPURAR_CONTAINER_BROTLI:
            return container_brotli_dec(p, len, max_out);
        case GPURAR_CONTAINER_LZ4:
            return container_lz4_dec(p, len, max_out);
        case GPURAR_CONTAINER_LZFSE:
            return container_lzfse_dec(p, len, max_out);
        case GPURAR_CONTAINER_Z:
            return codec_z_dec(p, len, max_out);
        case GPURAR_CONTAINER_ZPAQ:
            return codec_zpaq_dec_limit(p, len, max_out);
        case GPURAR_CONTAINER_LZH:
            return codec_lzh_dec_impl(p, len, UINT64_MAX, max_out);
        default:
            throw std::runtime_error("formato/container invalido");
    }
}
