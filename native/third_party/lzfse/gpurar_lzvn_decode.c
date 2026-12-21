/* Wrapper proprio de decodificacao LZVN raw usando o decoder de baixo nivel
 * vendorizado (lzvn_decode_base.c, BSD-3 Apple). O repositorio lzfse nao
 * fornece lzvn_decode_buffer(); esta funcao segue a convencao de
 * lzfse_decode_buffer: retorna o numero de bytes escritos, ou 0 em erro
 * (stream truncado/invalido). */
#include <string.h>
#include "lzvn_decode_base.h"

size_t lzvn_decode_buffer(void *dst, size_t dst_size, const void *src,
                          size_t src_size) {
    lzvn_decoder_state state;
    memset(&state, 0, sizeof(state));
    state.src = (const unsigned char *)src;
    state.src_end = state.src + src_size;
    state.dst_begin = (unsigned char *)dst;
    state.dst = state.dst_begin;
    state.dst_end = state.dst_begin + dst_size;
    state.d_prev = 0;
    state.end_of_stream = 0;
    lzvn_decode(&state);
    size_t used = (size_t)(state.dst - state.dst_begin);
    if (!state.end_of_stream) {
        /* Se encheu a saida exatamente, o chamador pode estar pedindo um
         * buffer menor; mas para nossos codecs o tamanho e exato, entao
         * tratamos como saida insuficiente/erro. */
        return 0;
    }
    if (state.src != state.src_end) return 0;  /* bytes extras/stream invalido */
    return used;
}
