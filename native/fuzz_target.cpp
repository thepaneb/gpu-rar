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
//     dos dois primeiros bytes (sem framing/CRC).
// Qualquer exceção é esperada e absorvida; erros de memória são detectados
// pelo ASan. As entradas são limitadas para manter o fuzz rápido.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "gpurar_core.cpp"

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
