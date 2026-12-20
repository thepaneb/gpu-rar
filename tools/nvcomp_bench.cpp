// Benchmark do nvCOMP (biblioteca de referencia da NVIDIA) para comparacao
// com o prototipo gpu-rar. Compilar com MSVC + CUDA Toolkit:
//   cl /O2 /EHsc /std:c++17 nvcomp_bench.cpp /I<include_nvcomp> /I<include_cuda>
//      /link /LIBPATH:<lib_nvcomp> nvcomp.lib /LIBPATH:<lib_cuda> cudart.lib
//
// Uso: nvcomp_bench.exe <pasta_com_bins> <algoritmos_csv> <chunk_mib> <reps>
//   algoritmos: lz4, snappy, ans, gdeflate
// Saida: CSV em stdout (ASCII): algoritmo,arquivo,mib,compress_ms,decompress_ms,razao,ok

#include <cuda_runtime.h>

#include <nvcomp.hpp>
#include <nvcomp/ans.hpp>
#include <nvcomp/deflate.hpp>
#include <nvcomp/gdeflate.hpp>
#include <nvcomp/gzip.hpp>
#include <nvcomp/lz4.hpp>
#include <nvcomp/snappy.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <windows.h>  // para listar diretorio

static void falhou(const char* msg) {
    std::fprintf(stderr, "erro: %s\n", msg);
    std::exit(1);
}

#define CUDA_OK(call)                                                                  \
    do {                                                                               \
        cudaError_t e_ = (call);                                                       \
        if (e_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA erro %s em %s:%d\n", cudaGetErrorString(e_),     \
                         __FILE__, __LINE__);                                          \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

static std::vector<uint8_t> ler_arquivo(const std::string& caminho) {
    std::ifstream f(caminho, std::ios::binary);
    if (!f) falhou(("nao abriu " + caminho).c_str());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

static std::unique_ptr<nvcomp::nvcompManagerBase> criar_manager(
    const std::string& alg, size_t chunk, cudaStream_t stream) {
    if (alg == "lz4")
        return std::make_unique<nvcomp::LZ4Manager>(
            chunk, nvcompBatchedLZ4CompressDefaultOpts, nvcompBatchedLZ4DecompressDefaultOpts,
            stream);
    if (alg == "snappy")
        return std::make_unique<nvcomp::SnappyManager>(
            chunk, nvcompBatchedSnappyCompressDefaultOpts,
            nvcompBatchedSnappyDecompressDefaultOpts, stream);
    if (alg == "ans")
        return std::make_unique<nvcomp::ANSManager>(
            chunk, nvcompBatchedANSCompressDefaultOpts,
            nvcompBatchedANSDecompressDefaultOpts, stream);
    if (alg == "gdeflate")
        return std::make_unique<nvcomp::GdeflateManager>(
            chunk, nvcompBatchedGdeflateCompressDefaultOpts,
            nvcompBatchedGdeflateDecompressDefaultOpts, stream);
    if (alg == "gzip")
        return std::make_unique<nvcomp::GzipManager>(
            chunk, nvcompBatchedGzipCompressDefaultOpts,
            nvcompBatchedGzipDecompressDefaultOpts, stream);
    if (alg == "deflate")
        return std::make_unique<nvcomp::DeflateManager>(
            chunk, nvcompBatchedDeflateCompressDefaultOpts,
            nvcompBatchedDeflateDecompressDefaultOpts, stream);
    falhou(("algoritmo desconhecido: " + alg).c_str());
    return nullptr;
}

static double medir_ms(std::function<void()> fn, int reps) {
    std::vector<double> tempos;
    for (int r = 0; r < reps + 1; ++r) {  // 1 warmup + reps
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        if (r > 0)
            tempos.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(tempos.begin(), tempos.end());
    return tempos[tempos.size() / 2];
}

static int executar(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "uso: %s <pasta> <lz4,snappy,ans,gdeflate> <chunk_mib> <reps>\n",
                     argv[0]);
        return 1;
    }
    const std::string pasta = argv[1];
    const std::string algos = argv[2];
    const size_t chunk = (size_t)(std::atof(argv[3]) * 1024 * 1024);
    const int reps = std::atoi(argv[4]);

    // lista os .bin da pasta
    std::vector<std::string> arquivos;
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA((pasta + "\\*.bin").c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) falhou("nenhum .bin na pasta");
    do {
        arquivos.push_back(pasta + "\\" + fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    std::sort(arquivos.begin(), arquivos.end());

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    std::stringstream algs(algos);
    std::string alg;
    std::printf("algoritmo,arquivo,mib,compress_ms,decompress_ms,razao,ok\n");
    while (std::getline(algs, alg, ',')) {
        for (const auto& caminho : arquivos) {
            auto dados = ler_arquivo(caminho);
            const size_t n = dados.size();
            uint8_t *d_in, *d_comp, *d_out;
            size_t* d_comp_size;
            CUDA_OK(cudaMalloc(&d_in, n));
            CUDA_OK(cudaMalloc(&d_out, n));
            CUDA_OK(cudaMalloc(&d_comp_size, sizeof(size_t)));
            CUDA_OK(cudaMemcpyAsync(d_in, dados.data(), n, cudaMemcpyHostToDevice, stream));
            CUDA_OK(cudaStreamSynchronize(stream));

            auto mgr = criar_manager(alg, chunk, stream);
            std::fprintf(stderr, "[%s %s] manager ok\n", alg.c_str(), caminho.c_str());
            auto cfg = mgr->configure_compression(n);
            CUDA_OK(cudaMalloc(&d_comp, cfg.max_compressed_buffer_size));
            std::fprintf(stderr, "[%s %s] cfg ok, max_comp=%zu\n", alg.c_str(), caminho.c_str(),
                         cfg.max_compressed_buffer_size);

            double t_comp = medir_ms([&] {
                mgr->compress(d_in, d_comp, cfg, d_comp_size);
                CUDA_OK(cudaDeviceSynchronize());
            }, reps);

            size_t comp_size = 0;
            CUDA_OK(cudaMemcpy(&comp_size, d_comp_size, sizeof(size_t), cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "[%s %s] compress ok: %zu -> %zu\n", alg.c_str(),
                         caminho.c_str(), n, comp_size);
            auto dcfg = mgr->configure_decompression(d_comp, d_comp_size);

            double t_dec = medir_ms([&] {
                mgr->decompress(d_out, d_comp, dcfg);
                CUDA_OK(cudaDeviceSynchronize());
            }, reps);
            std::fprintf(stderr, "[%s %s] decompress ok\n", alg.c_str(), caminho.c_str());

            // verifica roundtrip
            std::vector<uint8_t> volta(n);
            CUDA_OK(cudaMemcpy(volta.data(), d_out, n, cudaMemcpyDeviceToHost));
            bool ok = volta == dados;
            if (!ok) {
                size_t dif = 0;
                for (size_t i = 0; i < n; ++i) dif += (volta[i] != dados[i]);
                std::fprintf(stderr,
                             "[debug] %zu/%zu bytes diferem; dados=%02x%02x%02x%02x volta=%02x%02x%02x%02x\n",
                             dif, n, dados[0], dados[1], dados[2], dados[3], volta[0], volta[1],
                             volta[2], volta[3]);
            }

            // nome do arquivo + tamanho em MiB
            std::string nome = caminho.substr(caminho.find_last_of("\\/") + 1);
            std::printf("%s,%s,%.0f,%.3f,%.3f,%.2f,%d\n", alg.c_str(), nome.c_str(),
                        n / 1048576.0, t_comp, t_dec, (double)n / (double)comp_size, ok ? 1 : 0);

            cudaFree(d_in);
            cudaFree(d_out);
            cudaFree(d_comp);
            cudaFree(d_comp_size);
        }
    }
    cudaStreamDestroy(stream);
    return 0;
}

int main(int argc, char** argv) {
    try {
        return executar(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "excecao: %s\n", e.what());
        return 1;
    }
}
