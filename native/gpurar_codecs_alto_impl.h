// Codecs de alto razao da Fase 6/Onda 3 (vendorizados sob licencas
// permissivas/dominio publico; ver THIRD_PARTY_NOTICES.md):
//   18 Brotli  - google/brotli 1.1.0 (MIT), niveis 1..11 (0=6)
//   19 LZMA    - LZMA SDK/7-Zip 24.09 (dominio publico), formato LZMA-alone
//                (.lzma com header de 13 bytes), niveis 1..9 (0=6)
//   20 LZMA2   - LZMA2 do mesmo SDK + container .xz proprio (streams de 1
//                bloco, checksum CRC64, decoder aceita None/CRC32/CRC64/SHA256),
//                niveis 1..9 (0=6)
//   21 bzip2   - libarchive/bzip2 1.0.8 (BSD-like), niveis 1..9 (0=9);
//                o build CUDA substitui o BWT pelo hook opcional GPURAR_BZIP2_GPU
//   22 PPMd    - PPMd var.I (Ppmd8) do 7-Zip SDK (dominio publico), niveis
//                1..5 (0=3); header proprio de 3 bytes (versao/ordem/mem MiB)
//   23 ZPAQ    - libzpaq 7.15 (Unlicense/dominio publico; divsufsort MIT),
//                niveis 1..5 (0=3), bloco ZPAQ nivel 2 padrao
// Incluido dentro de gpurar_codecs_impl.h (namespace anonimo de gpurar_core.cpp).
// CPU-only nesta onda (exceto o hook BWT CUDA opcional do bzip2).

// ------------------------- helpers comuns ---------------------------------
struct GpurarSzAllocVars {};
static void* gpurar_7z_alloc(ISzAllocPtr, size_t size) {
    return std::malloc(size ? size : 1);
}
static void gpurar_7z_free(ISzAllocPtr, void* addr) {
    std::free(addr);
}
static ISzAlloc gpurar_7z_allocator = { gpurar_7z_alloc, gpurar_7z_free };

static void gpurar_7z_init_tables() {
    static const int init = (CrcGenerateTable(), Crc64GenerateTable(), 0);
    (void)init;
}

// ------------------------- Brotli (ID 18) ----------------------------------
std::vector<uint8_t> codec_brotli_enc(const uint8_t* in, size_t n, int nivel) {
    int q = (nivel == 0) ? 6 : nivel;
    if (q < 1 || q > 11)
        throw std::runtime_error("Brotli: nivel deve ser 1..11 (0=6)");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    size_t cap = BrotliEncoderMaxCompressedSize(n);
    if (cap < 64) cap = 64;
    for (int t = 0; t < 3; ++t) {
        std::vector<uint8_t> out(cap);
        size_t enc = cap;
        int ok = BrotliEncoderCompress(q, 22 /* janela RFC 7932 */, 0 /* generic */,
                                       n, src, &enc, out.data());
        if (ok == 1 && enc > 0 && enc <= cap) {
            out.resize(enc);
            return out;
        }
        if (cap > ((size_t)1 << 29)) break;
        cap *= 2;
    }
    throw std::runtime_error("Brotli: compressao falhou");
}

std::vector<uint8_t> codec_brotli_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("Brotli: saida grande demais");
    if (len == 0) {
        if (expected == 0) throw std::runtime_error("Brotli: payload vazio/truncado");
        throw std::runtime_error("Brotli: payload vazio/truncado");
    }
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    void* st = BrotliDecoderCreateInstance(nullptr, nullptr, nullptr);
    if (!st) throw std::runtime_error("Brotli: falha ao inicializar decoder");
    size_t avail_in = len;
    const uint8_t* next_in = p;
    size_t avail_out = (expected ? (size_t)expected : 1);
    uint8_t* next_out = out.data();
    size_t total_out = 0;
    bool ok = false;
    for (int it = 0; it < 16; ++it) {
        int r = BrotliDecoderDecompressStream(st, &avail_in, &next_in,
                                              &avail_out, &next_out, &total_out);
        if (r == 1 /* BROTLI_DECODER_RESULT_SUCCESS */) {
            ok = (avail_in == 0 && (uint64_t)total_out == expected);
            break;
        }
        if (r == 3 /* NEEDS_MORE_OUTPUT */) {
            if (avail_out != 0) continue;
            break;
        }
        break;  // NEEDS_MORE_INPUT (truncado) ou erro
    }
    BrotliDecoderDestroyInstance(st);
    if (!ok)
        throw std::runtime_error("Brotli: descompressao falhou ou tamanho nao confere");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- BZip2 (ID 21) -----------------------------------
std::vector<uint8_t> codec_bzip2_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 9 : nivel;
    if (lvl < 1 || lvl > 9)
        throw std::runtime_error("bzip2: nivel deve ser 1..9 (0=9)");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("bzip2: entrada grande demais");
    size_t cap = n + n / 50 + 1024;
    if (cap < 2048) cap = 2048;
    std::vector<uint8_t> out(cap);
    unsigned int dl = (unsigned int)cap;
    static const uint8_t vazio = 0;
    char* src = (char*)(const void*)(n ? in : &vazio);
    int r = BZ2_bzBuffToBuffCompress((char*)out.data(), &dl, src, (unsigned int)n,
                                      lvl, 0, 30);
    if (r != 0 || dl == 0 || dl > cap)
        throw std::runtime_error(std::string("bzip2: compressao falhou (") +
                                 std::to_string(r) + ")");
    out.resize(dl);
    return out;
}

std::vector<uint8_t> codec_bzip2_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("bzip2: saida grande demais");
    if (len == 0) throw std::runtime_error("bzip2: payload vazio/truncado");
    if (len > 0xFFFFFFFFull || expected > 0xFFFFFFFFull)
        throw std::runtime_error("bzip2: tamanho grande demais");
    size_t capOut = (size_t)expected + 1;  // 1 byte sentinela para detectar excesso
    std::vector<uint8_t> out(capOut);
    bz_stream s;
    std::memset(&s, 0, sizeof(s));
    s.next_in = (char*)p;
    s.avail_in = (unsigned int)len;
    s.next_out = (char*)out.data();
    s.avail_out = (unsigned int)capOut;
    int r0 = BZ2_bzDecompressInit(&s, 0, 0);
    if (r0 != BZ_OK)
        throw std::runtime_error("bzip2: falha ao inicializar decoder");
    int r = BZ_OK;
    unsigned prevIn = 0xFFFFFFFFu, prevOut = 0xFFFFFFFFu;
    for (int it = 0; it < 16; ++it) {
        r = BZ2_bzDecompress(&s);
        if (r != BZ_OK) break;
        if (s.avail_in == prevIn && s.avail_out == prevOut) break;
        prevIn = s.avail_in;
        prevOut = s.avail_out;
        if (s.avail_out == 0) break;          // saida maior que a esperada
        if (s.avail_in == 0) break;           // truncado (faltam bytes)
    }
    size_t produced = capOut - (size_t)s.avail_out;
    unsigned int left = s.avail_in;
    int endRes = BZ2_bzDecompressEnd(&s);
    if (r != BZ_STREAM_END || endRes != BZ_OK || produced != (size_t)expected || left != 0)
        throw std::runtime_error(std::string("bzip2: descompressao falhou ou tamanho/consumo nao confere (") +
                                 std::to_string(r) + ")");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- LZMA (ID 19, LZMA-alone) ------------------------
static uint32_t gpurar_lzma_dict_for(size_t n) {
    uint64_t need = n < 4096 ? 4096 : (uint64_t)n;
    uint32_t d = 4096;
    while ((uint64_t)d < need && d < (1u << 26)) d <<= 1;
    return d;
}

std::vector<uint8_t> codec_lzma_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 6 : nivel;
    if (lvl < 1 || lvl > 9)
        throw std::runtime_error("LZMA: nivel deve ser 1..9 (0=6)");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("LZMA: entrada grande demais");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    CLzmaEncProps props;
    LzmaEncProps_Init(&props);
    props.level = lvl;
    props.dictSize = gpurar_lzma_dict_for(n);
    props.reduceSize = (UInt64)n;
    props.numThreads = 1;
    LzmaEncProps_Normalize(&props);
    size_t cap = n + n / 8 + 65536;
    for (int t = 0; t < 3; ++t) {
        std::vector<uint8_t> out(13 + cap);
        size_t destLen = cap;
        Byte propsEnc[LZMA_PROPS_SIZE];
        SizeT propsSize = LZMA_PROPS_SIZE;
        SRes res = LzmaEncode(out.data() + 13, &destLen, src, n, &props,
                              propsEnc, &propsSize, 0, nullptr,
                              &gpurar_7z_allocator, &gpurar_7z_allocator);
        if (res == SZ_OK && propsSize == LZMA_PROPS_SIZE && destLen > 0 && destLen <= cap) {
            std::memcpy(out.data(), propsEnc, LZMA_PROPS_SIZE);
            for (int i = 0; i < 8; ++i)
                out[5 + i] = (uint8_t)(((uint64_t)n >> (8 * i)) & 0xFF);
            out.resize(13 + destLen);
            return out;
        }
        if (res != SZ_ERROR_OUTPUT_EOF || cap > ((size_t)1 << 29)) break;
        cap *= 2;
    }
    throw std::runtime_error("LZMA: compressao falhou");
}

std::vector<uint8_t> codec_lzma_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_SAIDA_PADRAO) throw std::runtime_error("LZMA: saida grande demais");
    if (len < 13) throw std::runtime_error("LZMA: payload truncado (header LZMA-alone)");
    CLzmaProps lp;
    if (LzmaProps_Decode(&lp, p, 5) != SZ_OK)
        throw std::runtime_error("LZMA: propriedades invalidas");
    if (lp.dicSize < (1u << 12) || lp.dicSize > (64u << 20))
        throw std::runtime_error("LZMA: dicionario invalido/grande demais");
    uint64_t usize = 0;
    for (int i = 0; i < 8; ++i) usize |= (uint64_t)p[5 + i] << (8 * i);
    if (usize != UINT64_MAX && usize != expected)
        throw std::runtime_error("LZMA: tamanho original do header nao confere");
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    size_t destLen = (size_t)expected;
    size_t srcLen = len - 13;
    ELzmaStatus status = LZMA_STATUS_NOT_SPECIFIED;
    ELzmaFinishMode fm = (usize == UINT64_MAX) ? LZMA_FINISH_END : LZMA_FINISH_ANY;
    SRes res = LzmaDecode(out.data(), &destLen, p + 13, &srcLen, p, 5, fm,
                          &status, &gpurar_7z_allocator);
    if (res != SZ_OK || (uint64_t)destLen != expected)
        throw std::runtime_error("LZMA: descompressao falhou ou tamanho nao confere");
    if (usize == UINT64_MAX) {
        if (status != LZMA_STATUS_FINISHED_WITH_MARK)
            throw std::runtime_error("LZMA: fim de stream ausente/invalido");
    } else if (status != LZMA_STATUS_FINISHED_WITH_MARK &&
               status != LZMA_STATUS_MAYBE_FINISHED_WITHOUT_MARK) {
        throw std::runtime_error("LZMA: stream incompleto");
    }
    if (srcLen != len - 13)
        throw std::runtime_error("LZMA: dados extras ou stream truncado");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- LZMA2 / XZ (ID 20) ------------------------------
static void gpurar_xz_put_vli(std::vector<uint8_t>& v, uint64_t x) {
    while (x >= 0x80) {
        v.push_back((uint8_t)((x & 0x7F) | 0x80));
        x >>= 7;
    }
    v.push_back((uint8_t)x);
}

static bool gpurar_xz_read_vli(const uint8_t* p, size_t end, size_t& pos, uint64_t& val) {
    val = 0;
    int shift = 0;
    for (int i = 0; i < 9; ++i) {
        if (pos >= end) return false;
        uint8_t b = p[pos++];
        if (i == 8 && b > 1) return false;
        val |= (uint64_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) return true;
        shift += 7;
    }
    return false;
}

static void gpurar_xz_put32(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back((uint8_t)(x & 0xFF));
    v.push_back((uint8_t)((x >> 8) & 0xFF));
    v.push_back((uint8_t)((x >> 16) & 0xFF));
    v.push_back((uint8_t)((x >> 24) & 0xFF));
}

static uint32_t gpurar_xz_read32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static size_t gpurar_xz_check_size(int chk) {
    switch (chk) {
        case 0: return 0;   // None
        case 1: return 4;   // CRC32
        case 4: return 8;   // CRC64
        case 10: return 32; // SHA256
        default: return 0;
    }
}

static void gpurar_xz_digest(int chk, const uint8_t* data, size_t n, uint8_t* out) {
    if (chk == 1) {
        uint32_t crc = 0;
        bool ok = false;
#ifdef GPURAR_CUDA_BUILD
        if (n >= (256u << 10)) ok = gpurar_gpu::crc32_gpu_host(data, n, crc);
#endif
        if (!ok) crc = CrcCalc(data, n);
        out[0] = (uint8_t)crc; out[1] = (uint8_t)(crc >> 8);
        out[2] = (uint8_t)(crc >> 16); out[3] = (uint8_t)(crc >> 24);
    } else if (chk == 4) {
        uint64_t crc = 0;
        bool ok = false;
#ifdef GPURAR_CUDA_BUILD
        if (n >= (256u << 10)) ok = gpurar_gpu::crc64_gpu_host(data, n, crc);
#endif
        if (!ok) crc = CRC64_GET_DIGEST(Crc64Update(CRC64_INIT_VAL, data, n));
        for (int i = 0; i < 8; ++i) out[i] = (uint8_t)(crc >> (8 * i));
    } else if (chk == 10) {
        CSha256 sha;
        Sha256_Init(&sha);
        Sha256_Update(&sha, data, n);
        Sha256_Final(&sha, out);
    }
}

static void gpurar_xz_put_header(std::vector<uint8_t>& out, int chk) {
    gpurar_7z_init_tables();
    static const uint8_t magic[6] = { 0xFD, '7', 'z', 'X', 'Z', 0 };
    out.insert(out.end(), magic, magic + 6);
    uint8_t flags[2] = { 0, (uint8_t)chk };
    out.push_back(flags[0]); out.push_back(flags[1]);
    gpurar_xz_put32(out, CrcCalc(flags, 2));
}

static void gpurar_xz_finish_stream(std::vector<uint8_t>& out,
                                    const std::vector<std::pair<uint64_t, uint64_t>>& recs,
                                    int chk) {
    // Index: indicator 0, count, records (unpadded, unpacked), padding, CRC32
    size_t idxStart = out.size();
    out.push_back(0);
    gpurar_xz_put_vli(out, (uint64_t)recs.size());
    for (const auto& r : recs) {
        gpurar_xz_put_vli(out, r.first);
        gpurar_xz_put_vli(out, r.second);
    }
    while ((out.size() - idxStart) & 3) out.push_back(0);
    uint32_t icrc = CrcCalc(out.data() + idxStart, out.size() - idxStart);
    gpurar_xz_put32(out, icrc);
    uint64_t idxSize = out.size() - idxStart;
    uint32_t backward = (uint32_t)(idxSize / 4 - 1);
    uint8_t footerFields[6];
    footerFields[0] = (uint8_t)backward; footerFields[1] = (uint8_t)(backward >> 8);
    footerFields[2] = (uint8_t)(backward >> 16); footerFields[3] = (uint8_t)(backward >> 24);
    footerFields[4] = 0; footerFields[5] = (uint8_t)chk;
    gpurar_xz_put32(out, CrcCalc(footerFields, 6));
    out.insert(out.end(), footerFields, footerFields + 6);
    out.push_back('Y'); out.push_back('Z');
}

std::vector<uint8_t> codec_lzma2_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 6 : nivel;
    if (lvl < 1 || lvl > 9)
        throw std::runtime_error("LZMA2/xz: nivel deve ser 1..9 (0=6)");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("LZMA2/xz: entrada grande demais");
    const int CHK = 4;  // CRC64 (padrao do xz/Python)
    std::vector<uint8_t> out;
    gpurar_xz_put_header(out, CHK);
    if (n == 0) {
        std::vector<std::pair<uint64_t, uint64_t>> vazia;
        gpurar_xz_finish_stream(out, vazia, CHK);
        return out;
    }
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    CLzmaEncProps lprops;
    LzmaEncProps_Init(&lprops);
    lprops.level = lvl;
    lprops.dictSize = gpurar_lzma_dict_for(n);
    lprops.reduceSize = (UInt64)n;
    lprops.numThreads = 1;
    LzmaEncProps_Normalize(&lprops);
    CLzma2EncProps props;
    Lzma2EncProps_Init(&props);
    props.lzmaProps = lprops;
    props.numTotalThreads = 1;
    props.numBlockThreads_Max = 1;
    props.numBlockThreads_Reduced = 1;
    CLzma2EncHandle enc = Lzma2Enc_Create(&gpurar_7z_allocator, &gpurar_7z_allocator);
    if (!enc) throw std::runtime_error("LZMA2/xz: falha ao criar encoder");
    std::vector<uint8_t> comp;
    Byte prop = 0;
    SRes res = SZ_ERROR_FAIL;
    try {
        res = Lzma2Enc_SetProps(enc, &props);
        if (res != SZ_OK) throw std::runtime_error("LZMA2/xz: parametros invalidos");
        prop = Lzma2Enc_WriteProperties(enc);
        Lzma2Enc_SetDataSize(enc, (UInt64)n);
        size_t cap = n + n / 8 + 65536;
        if (cap < 1024) cap = 1024;
        comp.resize(cap);
        size_t outSize = cap;
        res = Lzma2Enc_Encode2(enc, nullptr, comp.data(), &outSize, nullptr, src, n, nullptr);
        if (res != SZ_OK || outSize == 0 || outSize > cap)
            throw std::runtime_error("LZMA2/xz: compressao falhou");
        comp.resize(outSize);
    } catch (...) {
        Lzma2Enc_Destroy(enc);
        throw;
    }
    Lzma2Enc_Destroy(enc);
    // Block header: 1 filtro LZMA2 sem pack/unpack size (flags=0)
    std::vector<uint8_t> bh;
    bh.push_back(2);  // header total = (2+1)*4 = 12 bytes
    bh.push_back(0);
    bh.push_back(0x21);  // filter ID LZMA2
    bh.push_back(1);     // props size
    bh.push_back(prop);
    while (bh.size() & 3) bh.push_back(0);
    gpurar_xz_put32(bh, CrcCalc(bh.data(), bh.size()));
    out.insert(out.end(), bh.begin(), bh.end());
    out.insert(out.end(), comp.begin(), comp.end());
    size_t pad = (4 - (comp.size() & 3)) & 3;
    for (size_t i = 0; i < pad; ++i) out.push_back(0);
    uint8_t digest[32];
    gpurar_xz_digest(CHK, src, n, digest);
    out.insert(out.end(), digest, digest + gpurar_xz_check_size(CHK));
    std::vector<std::pair<uint64_t, uint64_t>> recs;
    recs.push_back({ (uint64_t)(bh.size() + comp.size() + gpurar_xz_check_size(CHK)), (uint64_t)n });
    gpurar_xz_finish_stream(out, recs, CHK);
    return out;
}

std::vector<uint8_t> codec_lzma2_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_SAIDA_PADRAO) throw std::runtime_error("LZMA2/xz: saida grande demais");
    if (len < 12 + 8 + 12) throw std::runtime_error("LZMA2/xz: payload truncado");
    gpurar_7z_init_tables();
    static const uint8_t magic[6] = { 0xFD, '7', 'z', 'X', 'Z', 0 };
    if (std::memcmp(p, magic, 6) != 0)
        throw std::runtime_error("LZMA2/xz: magic invalido");
    if (p[6] != 0 || (p[7] & 0xF0) != 0)
        throw std::runtime_error("LZMA2/xz: stream flags invalidos");
    int chk = p[7] & 0x0F;
    if (chk != 0 && chk != 1 && chk != 4 && chk != 10)
        throw std::runtime_error("LZMA2/xz: tipo de checksum nao suportado");
    if (CrcCalc(p + 6, 2) != gpurar_xz_read32(p + 8))
        throw std::runtime_error("LZMA2/xz: CRC do stream header invalido");
    size_t checkSize = gpurar_xz_check_size(chk);
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    uint64_t outUsed = 0;
    size_t pos = 12;
    std::vector<std::pair<uint64_t, uint64_t>> recs;
    for (;;) {
        if (pos >= len) throw std::runtime_error("LZMA2/xz: stream truncado (sem index)");
        if (p[pos] == 0) break;  // index indicator
        // Block header
        if (len - pos < 8) throw std::runtime_error("LZMA2/xz: block header truncado");
        size_t hsize = ((size_t)p[pos] + 1) * 4;
        if (hsize < 8 || pos + hsize > len)
            throw std::runtime_error("LZMA2/xz: block header invalido");
        const uint8_t* hb = p + pos;
        if (CrcCalc(hb, hsize - 4) != gpurar_xz_read32(hb + hsize - 4))
            throw std::runtime_error("LZMA2/xz: CRC do block header invalido");
        size_t hend = pos + hsize - 4;
        size_t hp = pos + 2;
        if (hb[1] & ~(0x03 | 0x40 | 0x80))
            throw std::runtime_error("LZMA2/xz: flags de bloco nao suportadas");
        unsigned nf = (hb[1] & 0x03) + 1;
        uint64_t packHdr = 0, unpackHdr = 0;
        if (hb[1] & 0x40) {
            if (!gpurar_xz_read_vli(p, hend, hp, packHdr))
                throw std::runtime_error("LZMA2/xz: pack size invalido");
        }
        if (hb[1] & 0x80) {
            if (!gpurar_xz_read_vli(p, hend, hp, unpackHdr))
                throw std::runtime_error("LZMA2/xz: unpack size invalido");
        }
        if (nf < 1 || nf > 4)
            throw std::runtime_error("LZMA2/xz: numero de filtros invalido");
        // Cadeia de filtros do bloco (ordem de compressao): ultimo deve ser
        // LZMA2; antes dele aceitamos Delta (id 3) e BCJ x86 (id 4).
        uint64_t fids[4] = {0};
        uint8_t fprops[4][20];
        uint32_t fpropsSize[4] = {0};
        for (unsigned i = 0; i < nf; ++i) {
            uint64_t fid = 0, psz = 0;
            if (!gpurar_xz_read_vli(p, hend, hp, fid) ||
                !gpurar_xz_read_vli(p, hend, hp, psz))
                throw std::runtime_error("LZMA2/xz: filtro truncado");
            if (psz > 20 || hp + (size_t)psz > hend)
                throw std::runtime_error("LZMA2/xz: propriedades de filtro invalidas");
            fids[i] = fid;
            fpropsSize[i] = (uint32_t)psz;
            if (psz) std::memcpy(fprops[i], p + hp, (size_t)psz);
            hp += (size_t)psz;
        }
        while (hp < hend) {
            if (p[hp++] != 0) throw std::runtime_error("LZMA2/xz: padding de header invalido");
        }
        if (fids[nf - 1] != 0x21 || fpropsSize[nf - 1] != 1)
            throw std::runtime_error("LZMA2/xz: ultimo filtro deve ser LZMA2 (props 1 B)");
        for (unsigned i = 0; i + 1 < nf; ++i) {
            if (fids[i] == 0x03) {
                if (fpropsSize[i] != 1) throw std::runtime_error("LZMA2/xz: props do filtro Delta invalidas");
            } else if (fids[i] == 0x04) {
                if (fpropsSize[i] != 0 && fpropsSize[i] != 4)
                    throw std::runtime_error("LZMA2/xz: props do filtro BCJ x86 invalidas");
            } else {
                throw std::runtime_error("LZMA2/xz: filtro interno nao suportado (apenas Delta/BCJ x86 + LZMA2)");
            }
        }
        Byte prop = fprops[nf - 1][0];
        if (prop > 40) throw std::runtime_error("LZMA2/xz: propriedade LZMA2 invalida");
        uint64_t dict = (uint64_t)(2 | (prop & 1)) << (prop / 2 + 11);
        if (dict > (64ull << 20)) throw std::runtime_error("LZMA2/xz: dicionario grande demais");
        size_t dataPos = pos + hsize;
        size_t avail = len - dataPos;
        size_t srcLen = avail;
        size_t destLen = (size_t)(expected - outUsed);
        if (unpackHdr && unpackHdr > destLen)
            throw std::runtime_error("LZMA2/xz: bloco maior que a saida esperada");
        ELzmaStatus status = LZMA_STATUS_NOT_SPECIFIED;
        SRes res = Lzma2Decode(out.data() + outUsed, &destLen, p + dataPos, &srcLen,
                               prop, LZMA_FINISH_END, &status, &gpurar_7z_allocator);
        if (res != SZ_OK || status != LZMA_STATUS_FINISHED_WITH_MARK || srcLen == 0)
            throw std::runtime_error("LZMA2/xz: descompressao falhou");
        if (unpackHdr && unpackHdr != destLen)
            throw std::runtime_error("LZMA2/xz: unpack size do header nao confere");
        if (packHdr && packHdr != srcLen)
            throw std::runtime_error("LZMA2/xz: pack size do header nao confere");
        if ((uint64_t)destLen > expected - outUsed)
            throw std::runtime_error("LZMA2/xz: saida maior que a esperada");
        // Aplica os filtros inversos na ordem reversa (BCJ/Delta antes do LZMA2).
        uint8_t* blk = out.data() + outUsed;
        for (unsigned i = nf - 1; i-- > 0;) {
            if (fids[i] == 0x03) {
                Byte st[DELTA_STATE_SIZE];
                Delta_Init(st);
                Delta_Decode(st, (unsigned)fprops[i][0] + 1u, blk, destLen);
            } else {  // BCJ x86 (id 4)
                UInt32 start = 0;
                if (fpropsSize[i] == 4) {
                    start = (UInt32)fprops[i][0] | ((UInt32)fprops[i][1] << 8) |
                            ((UInt32)fprops[i][2] << 16) | ((UInt32)fprops[i][3] << 24);
                }
                UInt32 st = Z7_BRANCH_CONV_ST_X86_STATE_INIT_VAL;
                z7_BranchConvSt_X86_Dec(blk, destLen, start, &st);
            }
        }
        uint8_t digest[32];
        gpurar_xz_digest(chk, blk, destLen, digest);
        outUsed += destLen;
        size_t bpad = (4 - (srcLen & 3)) & 3;
        size_t after = dataPos + srcLen;
        if (after + bpad + checkSize > len)
            throw std::runtime_error("LZMA2/xz: bloco truncado (padding/check)");
        for (size_t i = 0; i < bpad; ++i)
            if (p[after + i] != 0) throw std::runtime_error("LZMA2/xz: padding de bloco invalido");
        if (checkSize && std::memcmp(p + after + bpad, digest, checkSize) != 0)
            throw std::runtime_error("LZMA2/xz: checksum do bloco nao confere");
        recs.push_back({ (uint64_t)(hsize + srcLen + checkSize), (uint64_t)destLen });
        pos = after + bpad + checkSize;
    }
    // Index: pos aponta para o indicador 0; footer ocupa os ultimos 12 bytes
    if (len < pos + 8 + 12) throw std::runtime_error("LZMA2/xz: index/footer truncado");
    size_t indexStart = pos;
    size_t indexEnd = len - 12;
    size_t indexSize = indexEnd - indexStart;
    if ((indexSize & 3) != 0 || indexSize < 8)
        throw std::runtime_error("LZMA2/xz: tamanho de index invalido");
    const uint8_t* footer = p + indexEnd;
    if (footer[10] != 'Y' || footer[11] != 'Z' || footer[8] != 0 || footer[9] != (uint8_t)chk)
        throw std::runtime_error("LZMA2/xz: stream footer invalido");
    if (CrcCalc(footer + 4, 6) != gpurar_xz_read32(footer))
        throw std::runtime_error("LZMA2/xz: CRC do stream footer invalido");
    uint32_t backward = gpurar_xz_read32(footer + 4);
    if (((uint64_t)backward + 1) * 4 != (uint64_t)indexSize)
        throw std::runtime_error("LZMA2/xz: backward size nao confere");
    if (CrcCalc(p + indexStart, indexSize - 4) != gpurar_xz_read32(p + indexEnd - 4))
        throw std::runtime_error("LZMA2/xz: CRC do index invalido");
    size_t ip = indexStart + 1;
    uint64_t nrec = 0;
    if (!gpurar_xz_read_vli(p, indexEnd - 4, ip, nrec) || nrec != recs.size())
        throw std::runtime_error("LZMA2/xz: numero de registros do index nao confere");
    for (const auto& r : recs) {
        uint64_t unp = 0, unpk = 0;
        if (!gpurar_xz_read_vli(p, indexEnd - 4, ip, unp) ||
            !gpurar_xz_read_vli(p, indexEnd - 4, ip, unpk) ||
            unp != r.first || unpk != r.second)
            throw std::runtime_error("LZMA2/xz: registro do index nao confere");
    }
    while (ip < indexEnd - 4) {
        if (p[ip++] != 0) throw std::runtime_error("LZMA2/xz: padding do index invalido");
    }
    if (outUsed != expected)
        throw std::runtime_error("LZMA2/xz: tamanho descomprimido nao confere");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- PPMd var.I / Ppmd8 (ID 22) ----------------------
struct GpurarPpmdOut {
    IByteOut vt;
    std::vector<uint8_t>* out;
};
static void gpurar_ppmd_write(IByteOutPtr p, Byte b) {
    GpurarPpmdOut* s = reinterpret_cast<GpurarPpmdOut*>(const_cast<IByteOut*>(p));
    s->out->push_back((uint8_t)b);
}
struct GpurarPpmdIn {
    IByteIn vt;
    const uint8_t* p;
    size_t len;
    size_t pos;
    bool eof;
};
static Byte gpurar_ppmd_read(IByteInPtr p) {
    GpurarPpmdIn* s = reinterpret_cast<GpurarPpmdIn*>(const_cast<IByteIn*>(p));
    if (s->pos >= s->len) {
        s->eof = true;
        return 0;
    }
    return (Byte)s->p[s->pos++];
}

std::vector<uint8_t> codec_ppmd_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 3 : nivel;
    if (lvl < 1 || lvl > 5)
        throw std::runtime_error("PPMd: nivel deve ser 1..5 (0=3)");
    static const uint8_t orders[5] = { 4, 6, 8, 12, 16 };
    static const uint8_t mem_mb[5] = { 4, 8, 16, 32, 64 };
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("PPMd: entrada grande demais");
    unsigned order = orders[lvl - 1];
    unsigned mem = mem_mb[lvl - 1];
    UInt32 mem_bytes = (UInt32)mem << 20;
    CPpmd8 pp;
    std::memset(&pp, 0, sizeof(pp));
    Ppmd8_Construct(&pp);
    if (!Ppmd8_Alloc(&pp, mem_bytes, &gpurar_7z_allocator))
        throw std::runtime_error("PPMd: falha ao alocar modelo");
    std::vector<uint8_t> out;
    out.push_back(1);  // versao do header interno
    out.push_back((uint8_t)order);
    out.push_back((uint8_t)mem);
    out.reserve(out.size() + n + n / 8 + 64);
    GpurarPpmdOut os;
    os.vt.Write = gpurar_ppmd_write;
    os.out = &out;
    pp.Stream.Out = &os.vt;
    Ppmd8_Init(&pp, order, PPMD8_RESTORE_METHOD_RESTART);
    Ppmd8_Init_RangeEnc(&pp);
    for (size_t i = 0; i < n; ++i)
        Ppmd8_EncodeSymbol(&pp, (Byte)in[i]);
    Ppmd8_EncodeSymbol(&pp, -1);
    Ppmd8_Flush_RangeEnc(&pp);
    Ppmd8_Free(&pp, &gpurar_7z_allocator);
    return out;
}

std::vector<uint8_t> codec_ppmd_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("PPMd: saida grande demais");
    if (len < 4) throw std::runtime_error("PPMd: payload truncado");
    if (p[0] != 1) throw std::runtime_error("PPMd: versao/header interno invalido");
    unsigned order = p[1];
    unsigned mem = p[2];
    if (order < PPMD8_MIN_ORDER || order > PPMD8_MAX_ORDER)
        throw std::runtime_error("PPMd: ordem invalida");
    if (mem < 1 || mem > 64) throw std::runtime_error("PPMd: memoria invalida/grande demais");
    CPpmd8 pp;
    std::memset(&pp, 0, sizeof(pp));
    Ppmd8_Construct(&pp);
    if (!Ppmd8_Alloc(&pp, (UInt32)mem << 20, &gpurar_7z_allocator))
        throw std::runtime_error("PPMd: falha ao alocar modelo");
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    GpurarPpmdIn is;
    is.vt.Read = gpurar_ppmd_read;
    is.p = p + 3;
    is.len = len - 3;
    is.pos = 0;
    is.eof = false;
    pp.Stream.In = &is.vt;
    Ppmd8_Init(&pp, order, PPMD8_RESTORE_METHOD_RESTART);
    if (!Ppmd8_Init_RangeDec(&pp)) {
        Ppmd8_Free(&pp, &gpurar_7z_allocator);
        throw std::runtime_error("PPMd: range decoder inicial invalido");
    }
    for (size_t i = 0; i < expected; ++i) {
        int sym = Ppmd8_DecodeSymbol(&pp);
        if (sym < 0) {
            Ppmd8_Free(&pp, &gpurar_7z_allocator);
            throw std::runtime_error("PPMd: stream truncado/invalido");
        }
        out[i] = (uint8_t)sym;
    }
    int end = Ppmd8_DecodeSymbol(&pp);
    bool eof = is.eof;
    size_t used = is.pos;
    Ppmd8_Free(&pp, &gpurar_7z_allocator);
    if (end != PPMD8_SYM_END)
        throw std::runtime_error("PPMd: marcador de fim ausente/invalido");
    if (eof || used != len - 3)
        throw std::runtime_error("PPMd: stream truncado ou com bytes extras");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- ZPAQ (ID 23, libzpaq 7.15) ---------------------
struct GpurarZpaqWriter : libzpaq::Writer {
    std::vector<uint8_t>* out;
    size_t limit;
    void put(int c) override {
        if (out->size() >= limit) throw std::runtime_error("ZPAQ: saida maior que a esperada");
        out->push_back((uint8_t)(c & 0xFF));
    }
    void write(const char* buf, int n) override {
        if (n <= 0) return;
        if ((size_t)n > limit - out->size())
            throw std::runtime_error("ZPAQ: saida maior que a esperada");
        const uint8_t* b = (const uint8_t*)buf;
        out->insert(out->end(), b, b + n);
    }
};

struct GpurarZpaqReader : libzpaq::Reader {
    const uint8_t* p;
    size_t len;
    size_t pos;
    int get() override {
        return pos < len ? (int)p[pos++] : -1;
    }
    int read(char* buf, int n) override {
        if (n <= 0) return 0;
        size_t k = len - pos;
        if (k > (size_t)n) k = (size_t)n;
        if (k) {
            std::memcpy(buf, p + pos, k);
            pos += k;
        }
        return (int)k;
    }
};

// Assinatura de 13 bytes que inicia cada bloco ZPAQ (writeTag()).
static const uint8_t kGpurarZpaqTag[13] = {
    0x37, 0x6B, 0x53, 0x74, 0xA0, 0x31, 0x83,
    0xD3, 0x8C, 0xB2, 0x28, 0xB0, 0xD3
};

std::vector<uint8_t> codec_zpaq_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 3 : nivel;
    if (lvl < 1 || lvl > 5)
        throw std::runtime_error("ZPAQ: nivel deve ser 1..5 (0=3)");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("ZPAQ: entrada grande demais");
    libzpaq::StringBuffer buf;
    if (n) buf.write((const char*)in, (int)n);
    std::vector<uint8_t> out;
    size_t cap = n + n / 8 + 65536;
    if (cap < 1024) cap = 1024;
    GpurarZpaqWriter w;
    w.out = &out;
    w.limit = cap;
    char method[2] = { (char)('0' + lvl), 0 };
    libzpaq::compressBlock(&buf, &w, method, nullptr, nullptr, true);
    if (out.empty()) throw std::runtime_error("ZPAQ: compressao falhou");
    return out;
}

std::vector<uint8_t> codec_zpaq_dec_limit(const uint8_t* p, size_t len, uint64_t max_out) {
    if (max_out > GPURAR_MAX_SAIDA_PADRAO) max_out = GPURAR_MAX_SAIDA_PADRAO;
    if (len < sizeof(kGpurarZpaqTag) ||
        std::memcmp(p, kGpurarZpaqTag, sizeof(kGpurarZpaqTag)) != 0)
        throw std::runtime_error("ZPAQ: payload vazio/truncado ou assinatura de bloco ausente");
    GpurarZpaqReader r;
    r.p = p;
    r.len = len;
    r.pos = 0;
    std::vector<uint8_t> out;
    out.reserve((size_t)std::min<uint64_t>(max_out, 1u << 20));
    GpurarZpaqWriter w;
    w.out = &out;
    w.limit = (size_t)max_out;
    libzpaq::Decompresser d;
    d.setInput(&r);
    libzpaq::SHA1 sha1;
    bool anySeg = false;
    bool primeiro = true;
    while (true) {
        if (!primeiro) {
            // O leitor do libzpaq le em blocos de 64 KiB; o proximo byte logico e
            // r.pos menos o que ainda esta no buffer do decoder. Exigimos que
            // qualquer byte restante comece um novo bloco ZPAQ valido (rejeita
            // lixo/bytes extras entre ou depois de blocos).
            size_t logical = r.pos - (size_t)d.buffered();
            if (logical >= len) break;
            if (len - logical < sizeof(kGpurarZpaqTag) ||
                std::memcmp(p + logical, kGpurarZpaqTag, sizeof(kGpurarZpaqTag)) != 0)
                throw std::runtime_error("ZPAQ: dados extras/invalidos apos o bloco");
        }
        primeiro = false;
        double mem = 0;
        if (!d.findBlock(&mem)) throw std::runtime_error("ZPAQ: bloco nao encontrado/truncado");
        if (mem > 512.0 * 1024.0 * 1024.0)
            throw std::runtime_error("ZPAQ: memoria declarada grande demais");
        while (d.findFilename(nullptr)) {
            d.readComment(nullptr);
            anySeg = true;
            d.setOutput(&w);
            d.setSHA1(&sha1);
            while (d.decompress(4096)) {}
            char shaOut[21];
            std::memset(shaOut, 0, sizeof(shaOut));
            d.readSegmentEnd(shaOut);
            if (shaOut[0] == 1) {
                if (std::memcmp(sha1.result(), shaOut + 1, 20) != 0)
                    throw std::runtime_error("ZPAQ: SHA1 nao confere");
            }
        }
    }
    if (!anySeg) throw std::runtime_error("ZPAQ: nenhum segmento encontrado");
    return out;
}

std::vector<uint8_t> codec_zpaq_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("ZPAQ: saida grande demais");
    std::vector<uint8_t> out = codec_zpaq_dec_limit(p, len, expected);
    if (out.size() != (size_t)expected)
        throw std::runtime_error("ZPAQ: descompressao falhou ou tamanho nao confere");
    return out;
}
