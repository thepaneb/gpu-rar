// Alvo libFuzzer/ASan dos decoders nativos (.gpurar e Deflate RFC 1951).
//
// Inclui gpurar_core.cpp no mesmo TU para exercitar os decoders internos com
// tetos de saída pequenos (rejeição rápida de bombas) e sem depender de
// símbolos exportados. Compilar:
//   Linux/macOS (libFuzzer):
//     clang++ -std=c++17 -O1 -g -fsanitize=fuzzer,address -I native \
//         native/fuzz_target.cpp native/lz77_cpu.cpp -pthread -o fuzz_gpurar
//   Linux/macOS/Windows (standalone ASan, sem libFuzzer):
//     clang++ ... -DGPURAR_FUZZ_STANDALONE -fsanitize=address ...
//     cl /nologo /O1 /EHsc /std:c++17 /MD /fsanitize=address \
//         /DGPURAR_FUZZ_STANDALONE native\fuzz_target.cpp native\lz77_cpu.cpp
//
// O harness chama os decodificadores em todos os modos para cada entrada:
//   - .gpurar (framing/CRC32/alg1/alg2/BWT+MTF+RLE+Huffman) com limite 1 MiB e 64 B;
//   - Deflate cru (stored/fixo/dinâmico) com limite 1 MiB e 64 B;
//   - decode_payload direto (alg1/alg2) com comprimento esperado derivado
//     dos dois primeiros bytes (sem framing/CRC);
//   - codecs da Fase 6/Onda 0 (RLE, LZSS, LZW, LZRW, LZP, Huffman, Deflate)
//     via codec_decode_payload com mini-header sintetizado e teto de 4096 B.
// Qualquer exceção é esperada e absorvida; erros de memória são detectados
// pelo ASan. As entradas são limitadas para manter o fuzz rápido.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gpurar_core.cpp"

static const int GPURAR_FUZZ_CODECS[] = {3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16,
                                         17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30};

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (!data) return 0;
    const uint64_t limite = 1ull << 20;  // 1 MiB
    try {
        (void)gpurar_decompress_cpp(data, size, limite);
    } catch (...) {
    }
    try {
        (void)gpurar_decompress_cpp(data, size, 64);
    } catch (...) {
    }
    try {
        (void)deflate_decompress_cpp(data, size, limite);
    } catch (...) {
    }
    try {
        (void)deflate_decompress_cpp(data, size, 64);
    } catch (...) {
    }
    if (size >= 2) {
        uint64_t esperado = ((uint64_t)data[0] | ((uint64_t)data[1] << 8)) % 4096;
        int alg = 1 + (int)((data[0] ^ data[1]) & 1);
        try {
            (void)decode_payload(data + 2, size - 2, alg, esperado);
        } catch (...) {
        }
    }
    // Codecs da Fase 6/Onda 0: corpo = dados fuzz; mini-header valido sintetizado.
    uint64_t orig = size >= 2 ? ((uint64_t)data[0] | ((uint64_t)data[1] << 8)) % 4096 : 0;
    int filtro = size >= 1 ? (int)(data[0] & 3u) : 0;
    std::vector<uint8_t> buf(16 + size);
    for (size_t i = 0; i < 16; ++i) buf[i] = 0;
    buf[0] = 1;  // versao do payload
    buf[2] = 0;  // nivel
    buf[3] = (uint8_t)filtro;
    buf[8] = (uint8_t)orig;
    buf[9] = (uint8_t)(orig >> 8);
    for (size_t i = 0; i < size; ++i) buf[16 + i] = data[i];
    for (int cid : GPURAR_FUZZ_CODECS) {
        buf[1] = (uint8_t)cid;
        try {
            (void)codec_decode_payload(cid, buf.data(), buf.size(), UINT64_MAX, 4096);
        } catch (...) {
        }
        try {
            (void)codec_decode_payload(cid, buf.data(), buf.size(), orig, orig);
        } catch (...) {
        }
    }
    // Frames padrao LZ4/Snappy (Onda 1) tambem sao exercitados como stream.
    try {
        (void)codec_lz4_frame_dec(data, size, 4096);
    } catch (...) {
    }
    try {
        (void)codec_snappy_frame_dec(data, size, 4096);
    } catch (...) {
    }
    // Contêineres standalone da Onda 4 (gzip/bzip2/xz/lzma/zstd/brotli/lz4/
    // lzfse/.Z/zpaq/lzh) com teto pequeno de saída; também cobre o parser .Z.
    try {
        (void)container_detectar_impl(data, size);
    } catch (...) {
    }
    for (int cid = 1; cid <= GPURAR_CONTAINER_MAX; ++cid) {
        try {
            (void)container_decompress_interno(cid, data, size, 4096, nullptr, nullptr);
        } catch (...) {
        }
    }
    return 0;
}

#ifndef GPURAR_LIBFUZZER
#ifdef GPURAR_FUZZ_STANDALONE
static uint64_t proximo(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

int main(int argc, char** argv) {
    uint64_t seed = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 0xC0FFEEull;
    if (seed == 0) seed = 1;
    int iteracoes = argc > 2 ? std::atoi(argv[2]) : 3000;
    if (iteracoes < 1) iteracoes = 1;
    uint64_t s = seed;
    std::vector<uint8_t> buf;
    // casos estruturados mínimos (.gpurar vazio/truncado e Deflate vazio)
    const uint8_t gp_vazio[] = {'G', 'P', 'U', 'R', 'A', 'R', 2, 2,
                                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    LLVMFuzzerTestOneInput(gp_vazio, sizeof(gp_vazio));
    const uint8_t def_vazio[] = {0x03, 0x00};
    LLVMFuzzerTestOneInput(def_vazio, sizeof(def_vazio));
    // sementes: corpos validos dos codecs novos (sem mini-header) + mutacoes
    // e truncamentos, para o ASan percorrer caminhos profundos dos decoders.
    {
        std::vector<uint8_t> amostra;
        for (int i = 0; i < 4096; ++i) amostra.push_back((uint8_t)((i * 37 + (i >> 3)) & 0xFF));
        for (int i = 0; i < 512; ++i) amostra.push_back((uint8_t)(i & 7));
        // Sementes validas dos 11 conteineres standalone (Onda 4/5): o corpo
        // gerado pelo proprio encoder passa pelos decoders e por mutacoes/truncamentos.
        for (int cid = 1; cid <= GPURAR_CONTAINER_MAX; ++cid) {
            try {
                std::vector<uint8_t> blob = container_compress_interno(
                    cid, amostra.data(), amostra.size(), 0);
                if (blob.empty()) continue;
                LLVMFuzzerTestOneInput(blob.data(), blob.size());
                for (int k = 0; k < 80; ++k) {
                    std::vector<uint8_t> mut = blob;
                    if (k % 3 == 0 && mut.size() > 1)
                        mut.resize((size_t)(proximo(s) % mut.size()));
                    else if (!mut.empty())
                        mut[(size_t)(proximo(s) % mut.size())] ^= (uint8_t)(1u << (proximo(s) & 7u));
                    LLVMFuzzerTestOneInput(mut.data(), mut.size());
                }
            } catch (...) {
            }
        }
        for (int cid : GPURAR_FUZZ_CODECS) {
            // Lizard cobre tambem o caminho vendorizado LIZv1/Huffman (nivel 35)
            // e LZHAM o nivel 5 (UBER); os demais usam o default (nivel 0).
            const int niveis[2] = {0, (cid == 10) ? 35 : ((cid == 26) ? 5 : 0)};
            const int qtd_niveis = niveis[1] ? 2 : 1;
            for (int ni = 0; ni < qtd_niveis; ++ni) {
                try {
                    std::vector<uint8_t> payload = codec_encode_payload(cid, amostra.data(),
                                                                       amostra.size(), niveis[ni], 1);
                    if (payload.size() <= 16) continue;
                    std::vector<uint8_t> corpo(payload.begin() + 16, payload.end());
                    LLVMFuzzerTestOneInput(corpo.data(), corpo.size());
                    for (int k = 0; k < 150; ++k) {
                        std::vector<uint8_t> mut = corpo;
                        if (k % 3 == 0 && mut.size() > 1) mut.resize((size_t)(proximo(s) % mut.size()));
                        else if (!mut.empty()) {
                            size_t pos = (size_t)(proximo(s) % mut.size());
                            mut[pos] ^= (uint8_t)(1u << (proximo(s) & 7u));
                        }
                        LLVMFuzzerTestOneInput(mut.data(), mut.size());
                    }
                } catch (...) {
                }
            }
        }
    }
    for (int it = 0; it < iteracoes; ++it) {
        size_t n = (size_t)(proximo(s) % 600);
        buf.resize(n);
        for (size_t i = 0; i < n; ++i) buf[i] = (uint8_t)proximo(s);
        LLVMFuzzerTestOneInput(buf.data(), buf.size());
    }
    std::printf("fuzz standalone ok: seed=%llu iteracoes=%d\n",
                (unsigned long long)seed, iteracoes);
    return 0;
}
#endif
#endif
