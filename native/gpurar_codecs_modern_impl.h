// Codecs modernos/entropia da Fase 6/Onda 2 (vendorizados sob licencas
// permissivas; ver THIRD_PARTY_NOTICES.md):
//   17 Zstd   - zstd.c/zstd.h v1.5.7 (BSD-3 + PATENTS), niveis 1..19 (0=3)
//   24 LZFSE  - Apple lzfse (BSD-3), sem niveis
//   25 LZVN   - Apple lzvn (BSD-3), sem niveis (stream raw LZVN)
//   27 Density - density 0.14.2 (BSD-3), niveis 1=Chameleon, 2=Cheetah, 3=Lion
//                (0=Cheetah); API de contexto/alocacao interna do vendor.
// Incluido dentro de gpurar_codecs_impl.h (namespace anonimo de gpurar_core.cpp).
// Zstd e LZFSE/LZVN/Density sao CPU-only nesta onda (GPU fica para ondas
// seguintes); os headers/funcoes C do vendor sao declarados em gpurar_core.cpp.

// ------------------------- Zstd (ID 17) ------------------------------------
std::vector<uint8_t> codec_zstd_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 3 : nivel;
    if (lvl < 1 || lvl > 19) throw std::runtime_error("Zstd: nivel deve ser 1..19");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("Zstd: entrada grande demais");
    size_t bound = ZSTD_compressBound(n);
    if (ZSTD_isError(bound) || bound == 0)
        throw std::runtime_error("Zstd: compressBound invalido");
    std::vector<uint8_t> out(bound);
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    size_t r = ZSTD_compress(out.data(), out.size(), src, n, lvl);
    if (ZSTD_isError(r))
        throw std::runtime_error(std::string("Zstd: compressao falhou (") + ZSTD_getErrorName(r) + ")");
    out.resize(r);
    return out;
}

std::vector<uint8_t> codec_zstd_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (len == 0) throw std::runtime_error("Zstd: payload vazio/truncado");
    size_t fs = ZSTD_findFrameCompressedSize(p, len);
    if (ZSTD_isError(fs))
        throw std::runtime_error(std::string("Zstd: frame invalido (") + ZSTD_getErrorName(fs) + ")");
    if (fs != len) throw std::runtime_error("Zstd: dados extras ou frame incompleto");
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("Zstd: saida grande demais");
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    size_t r = ZSTD_decompress(out.data(), (size_t)expected, p, len);
    if (ZSTD_isError(r))
        throw std::runtime_error(std::string("Zstd: descompressao falhou (") + ZSTD_getErrorName(r) + ")");
    if ((uint64_t)r != expected) throw std::runtime_error("Zstd: tamanho nao confere");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- LZFSE (ID 24) -----------------------------------
std::vector<uint8_t> codec_lzfse_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n > (size_t)0x3FFFFFFF) throw std::runtime_error("LZFSE: entrada grande demais");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    size_t cap = n + (n / 8) + 65536;
    if (cap < 64) cap = 64;
    for (int t = 0; t < 4; ++t) {
        std::vector<uint8_t> out(cap);
        size_t r = lzfse_encode_buffer(out.data(), out.size(), src, n, nullptr);
        if (r > 0) {
            out.resize(r);
            return out;
        }
        if (cap > ((size_t)1 << 29)) break;
        cap *= 2;
    }
    throw std::runtime_error("LZFSE: compressao falhou");
}

std::vector<uint8_t> codec_lzfse_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (len < 4) throw std::runtime_error("LZFSE: payload vazio/truncado");
    // Todo stream LZFSE valido termina no bloco magico EOS 0x24787662 ("bvx$").
    // O decoder da Apple pode parar ao encher a saida sem exigir o EOS, entao
    // validamos o marcador final para rejeitar streams truncados.
    uint32_t tail = (uint32_t)p[len - 4] | ((uint32_t)p[len - 3] << 8) |
                    ((uint32_t)p[len - 2] << 16) | ((uint32_t)p[len - 1] << 24);
    if (tail != 0x24787662u) throw std::runtime_error("LZFSE: fim de stream (EOS) ausente/invalido");
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("LZFSE: saida grande demais");
    if (expected == 0) {
        uint8_t tmp[8] = {0};
        size_t r = lzfse_decode_buffer(tmp, 1, p, len, nullptr);
        if (r != 0) throw std::runtime_error("LZFSE: payload invalido para saida vazia");
        return {};
    }
    std::vector<uint8_t> out((size_t)expected);
    size_t r = lzfse_decode_buffer(out.data(), out.size(), p, len, nullptr);
    if (r != (size_t)expected)
        throw std::runtime_error("LZFSE: descompressao falhou ou tamanho nao confere");
    return out;
}

// ------------------------- LZVN (ID 25) ------------------------------------
std::vector<uint8_t> codec_lzvn_enc(const uint8_t* in, size_t n, int nivel) {
    (void)nivel;
    if (n > (size_t)0x3FFFFFFF) throw std::runtime_error("LZVN: entrada grande demais");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    size_t wneed = lzvn_encode_scratch_size();
    std::vector<uint8_t> work(wneed ? wneed : 1);
    size_t cap = n + (n / 8) + 4096;
    if (cap < 32) cap = 32;
    for (int t = 0; t < 4; ++t) {
        std::vector<uint8_t> out(cap);
        size_t r = lzvn_encode_buffer(out.data(), out.size(), src, n, work.data());
        if (r > 0) {
            out.resize(r);
            return out;
        }
        if (cap > ((size_t)1 << 29)) break;
        cap *= 2;
    }
    throw std::runtime_error("LZVN: compressao falhou");
}

std::vector<uint8_t> codec_lzvn_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("LZVN: saida grande demais");
    if (len == 0) {
        if (expected == 0) return {};
        throw std::runtime_error("LZVN: payload vazio/truncado");
    }
    if (expected == 0) {
        uint8_t tmp[8] = {0};
        size_t r = lzvn_decode_buffer(tmp, 1, p, len);
        if (r != 0) throw std::runtime_error("LZVN: payload invalido para saida vazia");
        return {};
    }
    std::vector<uint8_t> out((size_t)expected);
    size_t r = lzvn_decode_buffer(out.data(), out.size(), p, len);
    if (r != (size_t)expected)
        throw std::runtime_error("LZVN: descompressao falhou ou tamanho nao confere");
    return out;
}

// ------------------------- Density (ID 27) ---------------------------------
std::vector<uint8_t> codec_density_dec(const uint8_t* p, size_t len, uint64_t expected);

std::vector<uint8_t> codec_density_enc(const uint8_t* in, size_t n, int nivel) {
    int alg = (nivel == 0) ? 2 : nivel;
    if (alg < 1 || alg > 3) throw std::runtime_error("Density: nivel deve ser 1..3 (1=Chameleon,2=Cheetah,3=Lion)");
    if (n > (size_t)0x3FFFFFFF) throw std::runtime_error("Density: entrada grande demais");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    uint_fast64_t cap = density_compress_safe_size((uint_fast64_t)n);
    if (cap < 64) cap = 64;
    if (cap > ((uint64_t)1 << 31)) throw std::runtime_error("Density: compress_safe_size invalido");
    // Margem extra de 4 KiB: os caminhos de cauda do vendor nao usam o limite
    // de saida em algumas escritas de 4 bytes (validado com ASan).
    const uint64_t margem = 4096;
    if (cap > ((uint64_t)1 << 31) - margem) throw std::runtime_error("Density: compress_safe_size invalido");
    std::vector<uint8_t> out((size_t)(cap + margem));
    // O encoder Lion do Density 0.14.2 gera streams que o proprio decoder nao
    // reconstrui (sem erro de memoria; bytesWritten/tamanho divergem) em
    // certos blocos grandes/mistos. Para nunca gravar um chunk invalido,
    // verificamos o roundtrip na compressao e, se falhar, tentamos os
    // algoritmos mais simples na ordem Cheetah -> Chameleon; o cabecalho do
    // corpo registra o algoritmo efetivamente usado (o mini-header mantem o
    // nivel solicitado). Tambem cobre qualquer divergencia rara do vendor.
    int tentativas[3] = {alg, 0, 0};
    int nt = 1;
    if (alg != 2) tentativas[nt++] = 2;
    if (alg != 1) tentativas[nt++] = 1;
    for (int t = 0; t < nt; ++t) {
        DENSITY_ALGORITHM a = (tentativas[t] == 1) ? DENSITY_ALGORITHM_CHAMELEON
                              : (tentativas[t] == 2) ? DENSITY_ALGORITHM_CHEETAH
                                                     : DENSITY_ALGORITHM_LION;
        std::fill(out.begin(), out.end(), uint8_t(0));
        density_processing_result r = density_compress(src, (uint_fast64_t)n, out.data(), cap, a);
        if (r.state != DENSITY_STATE_OK || r.bytesWritten == 0 || r.bytesWritten > cap)
            continue;
        size_t got = (size_t)r.bytesWritten;
        try {
            std::vector<uint8_t> check = codec_density_dec(out.data(), got, (uint64_t)n);
            if (check.size() == n && (n == 0 || std::memcmp(check.data(), src, n) == 0)) {
                out.resize(got);
                return out;
            }
        } catch (...) {
        }
    }
    throw std::runtime_error("Density: compressao falhou na verificacao de roundtrip");
}

std::vector<uint8_t> codec_density_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("Density: saida grande demais");
    if (len == 0) {
        if (expected == 0) return {};
        throw std::runtime_error("Density: payload vazio/truncado");
    }
    // O density_decompress do vendor (0.14.2) faz free(context=NULL) e crasha
    // se o header tiver <8 bytes ou algoritmo invalido; validamos antes.
    if (len < 8) throw std::runtime_error("Density: payload truncado (header ausente)");
    if (p[3] < (uint8_t)DENSITY_ALGORITHM_CHAMELEON ||
        p[3] > (uint8_t)DENSITY_ALGORITHM_LION)
        throw std::runtime_error("Density: algoritmo invalido no header");
    uint_fast64_t cap = density_decompress_safe_size((uint_fast64_t)expected);
    if (cap < expected) cap = expected;
    if (cap < 64) cap = 64;
    if (cap > ((uint64_t)1 << 31)) throw std::runtime_error("Density: decompress_safe_size invalido");
    // O decoder do vendor nao valida o limite de saida no caminho lento
    // (cauda/read_signature) e pode escrever ate ~1 unidade alem do buffer
    // nominal com entrada corrompida; reservamos 4 KiB extras e ainda assim
    // reportamos `cap` como limite logico. O tamanho final e checado abaixo.
    const uint64_t margem = 4096;
    if (cap > ((uint64_t)1 << 31) - margem) throw std::runtime_error("Density: decompress_safe_size invalido");
    std::vector<uint8_t> out((size_t)(cap + margem));
    density_processing_result r = density_decompress(p, (uint_fast64_t)len, out.data(), cap);
    if (r.state != DENSITY_STATE_OK || r.bytesWritten != (uint_fast64_t)expected)
        throw std::runtime_error("Density: descompressao falhou ou tamanho nao confere");
    out.resize((size_t)expected);
    return out;
}

// ------------------------- LZHAM (ID 26) -----------------------------------
// LZHAM 1.0.1 (dominio publico) vendorizado em third_party/lzham. O decoder
// precisa dos mesmos parametros de dicionario/taxa de atualizacao usados na
// compressao; usamos constantes fixas (o nivel afeta so o encoder).
const uint32_t LZHAM_DICT_LOG2_GP = 20;   // dicionario de 1 MiB
const uint32_t LZHAM_TABLE_RATE_GP = 0;   // 0 = default do LZHAM (8)

std::vector<uint8_t> codec_lzham_enc(const uint8_t* in, size_t n, int nivel) {
    int lvl = (nivel == 0) ? 3 : nivel;
    if (lvl < 1 || lvl > 5)
        throw std::runtime_error("LZHAM: nivel deve ser 1..5 (1=FASTEST,2=FASTER,3=DEFAULT,4=BETTER,5=UBER; 0=3)");
    if (n > (size_t)0x7FFFFFFF) throw std::runtime_error("LZHAM: entrada grande demais");
    lzham_compress_params p;
    std::memset(&p, 0, sizeof(p));
    p.m_struct_size = sizeof(p);
    p.m_dict_size_log2 = LZHAM_DICT_LOG2_GP;
    p.m_level = (lzham_compress_level)(lvl - 1);
    p.m_table_update_rate = LZHAM_TABLE_RATE_GP;
    p.m_max_helper_threads = 0;  // build ANSI/sem threads internos; chunks sao paralelizados fora
    lzham_z_ulong bound = lzham_z_compressBound((lzham_z_ulong)n);
    if (bound == 0 || bound > (lzham_z_ulong)0x7FFFFFFF)
        throw std::runtime_error("LZHAM: compressBound invalido");
    static const uint8_t vazio = 0;
    const uint8_t* src = n ? in : &vazio;
    std::vector<uint8_t> out((size_t)bound);
    size_t dlen = out.size();
    lzham_compress_status_t st = lzham_compress_memory(&p, out.data(), &dlen, src, (size_t)n, nullptr);
    if (st != LZHAM_COMP_STATUS_SUCCESS || dlen == 0 || dlen > out.size())
        throw std::runtime_error(std::string("LZHAM: compressao falhou (status ") +
                                 std::to_string((int)st) + ")");
    out.resize(dlen);
    return out;
}

std::vector<uint8_t> codec_lzham_dec(const uint8_t* p, size_t len, uint64_t expected) {
    if (expected > GPURAR_MAX_CHUNK) throw std::runtime_error("LZHAM: saida grande demais");
    if (len == 0) throw std::runtime_error("LZHAM: payload vazio/truncado");
    if (expected > (uint64_t)0x7FFFFFFF) throw std::runtime_error("LZHAM: saida grande demais");
    lzham_decompress_params dp;
    std::memset(&dp, 0, sizeof(dp));
    dp.m_struct_size = sizeof(dp);
    dp.m_dict_size_log2 = LZHAM_DICT_LOG2_GP;
    dp.m_table_update_rate = LZHAM_TABLE_RATE_GP;
    // COMPUTE_ADLER32 valida o adler32 de 32 bits embutido no fim do stream
    // (tambem rejeita truncamentos/corrupcoes que o leitor de bits deixaria
    // passar como sucesso com o formato sem zlib header).
    dp.m_decompress_flags = LZHAM_DECOMP_FLAG_OUTPUT_UNBUFFERED |
                            LZHAM_DECOMP_FLAG_COMPUTE_ADLER32;
    lzham_decompress_state_ptr st = lzham_decompress_init(&dp);
    if (!st) throw std::runtime_error("LZHAM: falha ao inicializar decoder");
    std::vector<uint8_t> out((size_t)(expected ? expected : 1));
    size_t in_used = len;
    size_t out_used = (size_t)expected;
    lzham_decompress_status_t ds = lzham_decompress(st, p, &in_used, out.data(), &out_used, 1);
    lzham_decompress_deinit(st);
    if (ds != LZHAM_DECOMP_STATUS_SUCCESS || out_used != (size_t)expected || in_used != len) {
        throw std::runtime_error(std::string("LZHAM: descompressao falhou ou tamanho/consumo nao confere (status ") +
                                 std::to_string((int)ds) + ")");
    }
    out.resize((size_t)expected);
    return out;
}
