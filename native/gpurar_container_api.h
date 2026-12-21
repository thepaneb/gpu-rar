/* API C de formatos/contêineres standalone (Fase 6 - Onda 4).
 *
 * Complementa gpurar_codec_api.h (codecs embutidos no .gpurar com mini-header):
 * aqui cada formato é um arquivo/stream padronizado sem mini-header, com
 * detecção por magic e limites de saída.
 *
 * Símbolos exportados por gpurar_core (prefixo gpurar_core_) e gpurar_cuda:
 *   int  gpurar_core_container_total(void);
 *   const char* gpurar_core_container_nome(int id);
 *   int  gpurar_core_container_id_por_nome(const char* nome); // -1 se ausente
 *   int  gpurar_core_container_detectar(const uint8_t* in, uint64_t n);
 *   int  gpurar_core_container_comprimir(int id, const uint8_t* in, uint64_t n,
 *          int32_t nivel, gpurar_cb_progresso cb, void* user,
 *          uint8_t** out, uint64_t* out_len);
 *   int  gpurar_core_container_descomprimir(int id, const uint8_t* in,
 *          uint64_t n, uint64_t max_out, gpurar_cb_progresso cb, void* user,
 *          uint8_t** out, uint64_t* out_len);
 */
#ifndef GPURAR_CONTAINER_API_H
#define GPURAR_CONTAINER_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum gpurar_container_id {
    GPURAR_CONTAINER_NENHUM = 0,
    GPURAR_CONTAINER_GZIP = 1,
    GPURAR_CONTAINER_BZIP2 = 2,
    GPURAR_CONTAINER_XZ = 3,
    GPURAR_CONTAINER_LZMA = 4,
    GPURAR_CONTAINER_ZSTD = 5,
    GPURAR_CONTAINER_BROTLI = 6,
    GPURAR_CONTAINER_LZ4 = 7,
    GPURAR_CONTAINER_LZFSE = 8,
    GPURAR_CONTAINER_Z = 9,
    GPURAR_CONTAINER_ZPAQ = 10,
    GPURAR_CONTAINER_LZH = 11,
    GPURAR_CONTAINER_MAX = 11
};

typedef void (*gpurar_cb_progresso)(uint64_t feito, uint64_t total, void* user);

#ifdef __cplusplus
}
#endif

#endif /* GPURAR_CONTAINER_API_H */
