/* API C / formato de payload dos codecs do nucleo nativo (Fase 6 - Onda 0).
 *
 * Este header descreve:
 *   - os IDs de algoritmos do .gpurar (campo `alg` do header e `alg_chunk`);
 *   - a tabela de registro/capacidades (`gpurar_codec_info`);
 *   - o layout do mini-header de payload usado pelos codecs novos (IDs >= 3).
 *
 * Simbolos exportados por gpurar_core.dll/.so/.dylib (prefixo gpurar_core_) e
 * tambem por gpurar_cuda.* (prefixo gpurar_cuda_, mesmos simbolos com prefixo):
 *   int  gpurar_core_codec_total(void);
 *   int  gpurar_core_codec_info_por_indice(int idx, gpurar_codec_info* out);
 *   int  gpurar_core_codec_info_por_id(int id, gpurar_codec_info* out);
 *   int  gpurar_core_codec_id_por_nome(const char* nome);   // -1 se ausente
 *   int  gpurar_core_codec_comprimir(int id, const uint8_t* in, uint64_t n,
 *          int32_t nivel, int32_t filtro, gpurar_cb_progresso cb, void* user,
 *          uint8_t** out, uint64_t* out_len);
 *   int  gpurar_core_codec_descomprimir(int id, const uint8_t* in, uint64_t n,
 *          uint64_t max_out, gpurar_cb_progresso cb, void* user,
 *          uint8_t** out, uint64_t* out_len);
 *   int  gpurar_core_gpurar_compress_ex_progresso(const uint8_t* in, uint64_t n,
 *          uint64_t chunk_size, int32_t algoritmo, int32_t nivel, int32_t filtro,
 *          gpurar_cb_progresso cb, void* user, uint8_t** out, uint64_t* out_len);
 *   int  gpurar_core_cancelar(int32_t ativo);  // 1 pede cancelamento cooperativo; 0 limpa
 *
 * `codec_comprimir`/`codec_descomprimir` genericos cobrem IDs >= 3; para
 * alg1/alg2 use gpurar_compress/decompress (payloads antigos nao tem
 * mini-header). O retorno e 0=ok, 1=erro (texto em ultimo_erro()).
 *
 * Mini-header (16 bytes, little-endian), seguido do corpo do codec:
 *   offset 0  u8  versao_payload = 1
 *   offset 1  u8  codec_id (deve casar com o ID esperado/chunk)
 *   offset 2  u8  nivel (0 = default)
 *   offset 3  u8  filtro (0=nenhum, 1=delta, 2=bcj_x86, 3=shuffle4)
 *   offset 4  u8  flags (reservado, 0)
 *   offset 5  u8  reservado (0)
 *   offset 6  u8  reservado (0)
 *   offset 7  u8  reservado (0)
 *   offset 8  u64 tamanho_original (LE)
 *
 * O CRC32 do chunk original continua no header do chunk .gpurar; o decoder
 * valida o CRC depois de descomprimir e aplicar o filtro inverso.
 */
#ifndef GPURAR_CODEC_API_H
#define GPURAR_CODEC_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPURAR_CODEC_PAYLOAD_VERSAO 1u
#define GPURAR_CODEC_MINI_BYTES 16u
#define GPURAR_CODEC_MAX_CHUNK (16ull << 20)

/* IDs de algoritmo do .gpurar. 0 = bloco stored; 1/2 = alg1/alg2 historicos;
 * 3..30 = codecs da Fase 6 (planejados/entregues nas ondas); 31 reservado;
 * 32..47 legado opcional (LZX/MSZIP/XPRESS/LZNT1); 128..255 privado. */
enum gpurar_codec_id {
    GPURAR_CODEC_STORED = 0,
    GPURAR_CODEC_ALG1 = 1,
    GPURAR_CODEC_ALG2 = 2,
    GPURAR_CODEC_LZ4 = 3,
    GPURAR_CODEC_SNAPPY = 4,
    GPURAR_CODEC_LZF = 5,
    GPURAR_CODEC_FASTLZ = 6,
    GPURAR_CODEC_LZAV = 7,
    GPURAR_CODEC_LZJB = 8,
    GPURAR_CODEC_LZFX = 9,
    GPURAR_CODEC_LIZARD = 10,
    GPURAR_CODEC_LZO = 11,
    GPURAR_CODEC_RLE = 12,
    GPURAR_CODEC_LZSS = 13,
    GPURAR_CODEC_LZW = 14,
    GPURAR_CODEC_LZRW = 15,
    GPURAR_CODEC_LZP = 16,
    GPURAR_CODEC_ZSTD = 17,
    GPURAR_CODEC_BROTLI = 18,
    GPURAR_CODEC_LZMA = 19,
    GPURAR_CODEC_LZMA2 = 20,
    GPURAR_CODEC_BZIP2 = 21,
    GPURAR_CODEC_PPMD = 22,
    GPURAR_CODEC_ZPAQ = 23,
    GPURAR_CODEC_LZFSE = 24,
    GPURAR_CODEC_LZVN = 25,
    GPURAR_CODEC_LZHAM = 26,
    GPURAR_CODEC_DENSITY = 27,
    GPURAR_CODEC_LZH = 28,
    GPURAR_CODEC_HUFFMAN = 29,
    GPURAR_CODEC_DEFLATE = 30,
    GPURAR_CODEC_RESERVADO = 31
};

/* Filtros de pre-processamento reversiveis (campo `filtro` do mini-header).
 * Bit f em gpurar_codec_info.filtros indica suporte ao filtro f. */
enum gpurar_codec_filtro {
    GPURAR_FILTRO_NENHUM = 0,
    GPURAR_FILTRO_DELTA = 1,
    GPURAR_FILTRO_BCJ_X86 = 2,
    GPURAR_FILTRO_SHUFFLE4 = 3,
    GPURAR_FILTRO_MAX = 3
};
#define GPURAR_FILTRO_MASK_TODOS 0x0Fu  /* bits 0..3 */

/* Registro de codec. Layout estavel para FFI (Rust/ctypes). */
typedef struct gpurar_codec_info {
    int32_t id;
    char nome[24];
    char descricao[96];
    char licenca[32];
    int32_t faixa;        /* 0=reservado, 65='A', 66='B', 67='C' */
    int32_t implementado; /* 1 = disponivel para --algoritmo nesta build */
    int32_t gpu;          /* 1 = aceleracao CUDA implementada (0 = CPU) */
    int32_t nivel_min;    /* 0/0 = sem niveis */
    int32_t nivel_max;
    int32_t filtros;      /* bitmask 1<<filtro; 0 = so sem filtro */
} gpurar_codec_info;

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* GPURAR_CODEC_API_H */
