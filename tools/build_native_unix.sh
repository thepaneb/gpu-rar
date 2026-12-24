#!/usr/bin/env bash
# Compila os módulos nativos em Linux/macOS (sem admin).
#
# - lz77_cpu e gpurar_core (C++ puro) são sempre compilados com $CXX
#   (c++/g++/clang++); gpurar_core = codec .gpurar alg1/alg2 + Deflate/ZIP.
# - A CLI nativa Rust (gpurar-native) é compilada com cargo, se disponível,
#   carregando gpurar_core.{so,dylib} e gpurar_cuda.{so,dylib} via dlopen.
# - Se nvcc estiver no PATH (ou NVCC=<caminho>), compila também rans_native,
#   inflate_native, lz77_native, deflate_pack e gpurar_cuda (alg1/alg2 CUDA
#   sem torch) como .so/.dylib. Para CUB/CCL aponte CCCL_INC para a pasta
#   include/cccl do CUDA/CCCL (default: $CUDA_HOME/include/cccl).
#
# Uso:
#   tools/build_native_unix.sh
#   CUDA_HOME=/usr/local/cuda CCCL_INC=/usr/local/cuda/include/cccl \
#       ARCH=sm_86 tools/build_native_unix.sh
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
case "$(uname -s)" in
    Darwin) EXT="dylib" ;;
    *)      EXT="so" ;;
esac

CXX="${CXX:-c++}"
CXXFLAGS="${CXXFLAGS:--O2 -std=c++17 -shared -fPIC}"
CC="${CC:-cc}"
CFLAGS="${CFLAGS:--O2 -fPIC}"
BUILD_TMP="$(mktemp -d)"
trap 'rm -rf "$BUILD_TMP"' EXIT
# Fontes C vendorizados da Onda 2 (lzfse/lzvn e density; compilados como C).
VENDOR_SRCS=(
    "third_party/lzfse/lzfse_decode.c" "third_party/lzfse/lzfse_decode_base.c"
    "third_party/lzfse/lzfse_encode.c" "third_party/lzfse/lzfse_encode_base.c"
    "third_party/lzfse/lzfse_fse.c" "third_party/lzfse/lzvn_decode_base.c"
    "third_party/lzfse/gpurar_lzvn_decode.c" "third_party/lzfse/lzvn_encode_base.c"
    "third_party/density/globals.c" "third_party/density/algorithms/algorithms.c"
    "third_party/density/algorithms/dictionaries.c"
    "third_party/density/algorithms/chameleon/core/chameleon_decode.c"
    "third_party/density/algorithms/chameleon/core/chameleon_encode.c"
    "third_party/density/algorithms/cheetah/core/cheetah_decode.c"
    "third_party/density/algorithms/cheetah/core/cheetah_encode.c"
    "third_party/density/algorithms/lion/core/lion_decode.c"
    "third_party/density/algorithms/lion/core/lion_encode.c"
    "third_party/density/algorithms/lion/forms/lion_form_model.c"
    "third_party/density/buffers/buffer.c" "third_party/density/structure/header.c"
    "third_party/lizard/lizard_compress.c" "third_party/lizard/lizard_decompress.c"
    "third_party/lizard/entropy/debug.c" "third_party/lizard/entropy/entropy_common.c"
    "third_party/lizard/entropy/fse_compress.c" "third_party/lizard/entropy/fse_decompress.c"
    "third_party/lizard/entropy/hist.c" "third_party/lizard/entropy/huf_compress.c"
    "third_party/lizard/entropy/huf_decompress.c"
    "third_party/brotli/common/constants.c"
    "third_party/brotli/common/context.c"
    "third_party/brotli/common/dictionary.c"
    "third_party/brotli/common/platform.c"
    "third_party/brotli/common/shared_dictionary.c"
    "third_party/brotli/common/transform.c"
    "third_party/brotli/dec/bit_reader.c"
    "third_party/brotli/dec/decode.c"
    "third_party/brotli/dec/huffman.c"
    "third_party/brotli/dec/state.c"
    "third_party/brotli/enc/backward_references.c"
    "third_party/brotli/enc/backward_references_hq.c"
    "third_party/brotli/enc/bit_cost.c"
    "third_party/brotli/enc/block_splitter.c"
    "third_party/brotli/enc/brotli_bit_stream.c"
    "third_party/brotli/enc/cluster.c"
    "third_party/brotli/enc/command.c"
    "third_party/brotli/enc/compound_dictionary.c"
    "third_party/brotli/enc/compress_fragment.c"
    "third_party/brotli/enc/compress_fragment_two_pass.c"
    "third_party/brotli/enc/dictionary_hash.c"
    "third_party/brotli/enc/encode.c"
    "third_party/brotli/enc/encoder_dict.c"
    "third_party/brotli/enc/entropy_encode.c"
    "third_party/brotli/enc/fast_log.c"
    "third_party/brotli/enc/histogram.c"
    "third_party/brotli/enc/literal_cost.c"
    "third_party/brotli/enc/memory.c"
    "third_party/brotli/enc/metablock.c"
    "third_party/brotli/enc/static_dict.c"
    "third_party/brotli/enc/utf8_util.c"
    "third_party/bzip2/blocksort.c"
    "third_party/bzip2/bz_huffman.c"
    "third_party/bzip2/crctable.c"
    "third_party/bzip2/randtable.c"
    "third_party/bzip2/compress.c"
    "third_party/bzip2/decompress.c"
    "third_party/bzip2/bzlib.c"
    "third_party/lzma/LzmaEnc.c"
    "third_party/lzma/LzmaDec.c"
    "third_party/lzma/Lzma2Enc.c"
    "third_party/lzma/Lzma2Dec.c"
    "third_party/lzma/LzFind.c"
    "third_party/lzma/LzFindOpt.c"
    "third_party/lzma/Ppmd8.c"
    "third_party/lzma/Ppmd8Enc.c"
    "third_party/lzma/Ppmd8Dec.c"
    "third_party/lzma/7zCrc.c"
    "third_party/lzma/7zCrcOpt.c third_party/lzma/Aes.c third_party/lzma/AesOpt.c third_party/lzma/7zAes.c"
    "third_party/lzma/CpuArch.c"
    "third_party/lzma/XzCrc64.c"
    "third_party/lzma/XzCrc64Opt.c"
    "third_party/lzma/Sha256.c"
    "third_party/lzma/Sha256Opt.c"
    "third_party/lzma/Bra.c" "third_party/lzma/Bra86.c" "third_party/lzma/Delta.c"
    "third_party/lhasa/lib/crc16.c"
    "third_party/lhasa/lib/ext_header.c"
    "third_party/lhasa/lib/lha_decoder.c"
    "third_party/lhasa/lib/lha_file_header.c"
    "third_party/lhasa/lib/lha_input_stream.c"
    "third_party/lhasa/lib/lha_basic_reader.c"
    "third_party/lhasa/lib/lha_endian.c"
    "third_party/lhasa/lib/lh1_decoder.c"
    "third_party/lhasa/lib/lh5_decoder.c"
    "third_party/lhasa/lib/lh6_decoder.c"
    "third_party/lhasa/lib/lh7_decoder.c"
    "third_party/lhasa/lib/lhx_decoder.c"
    "third_party/lhasa/lib/lk7_decoder.c"
    "third_party/lhasa/lib/lz5_decoder.c"
    "third_party/lhasa/lib/lzs_decoder.c"
    "third_party/lhasa/lib/null_decoder.c"
    "third_party/lhasa/lib/pm1_decoder.c"
    "third_party/lhasa/lib/pm2_decoder.c"
    "third_party/lhasa/lib/lha_arch_unix.c"
)
VENDOR_OBJS=()
vi=0
for src in "${VENDOR_SRCS[@]}"; do
    obj="$BUILD_TMP/v$vi.o"; vi=$((vi + 1))
    "$CC" $CFLAGS -DZ7_ST "-I$RAIZ/native/third_party/brotli/include" "-I$RAIZ/native/third_party/lhasa/lib" "-I$RAIZ/native/third_party/lhasa/lib/public" -c "$RAIZ/native/$src" -o "$obj"
    VENDOR_OBJS+=("$obj")
done
# Fontes C++ vendorizados do LZHAM (dominio publico; build ANSI sem threads internos).
LZHAM_CXXFLAGS="${LZHAM_CXXFLAGS:--O2 -std=c++17 -fPIC -DLZHAM_ANSI_CPLUSPLUS=1 -DNOJIT -Dunix}"
LZHAM_SRCS=(
    "third_party/lzham/lzhamdecomp/lzham_assert.cpp"
    "third_party/lzham/lzhamdecomp/lzham_checksum.cpp"
    "third_party/lzham/lzhamdecomp/lzham_huffman_codes.cpp"
    "third_party/lzham/lzhamdecomp/lzham_lzdecomp.cpp"
    "third_party/lzham/lzhamdecomp/lzham_lzdecompbase.cpp"
    "third_party/lzham/lzhamdecomp/lzham_mem.cpp"
    "third_party/lzham/lzhamdecomp/lzham_platform.cpp"
    "third_party/lzham/lzhamdecomp/lzham_prefix_coding.cpp"
    "third_party/lzham/lzhamdecomp/lzham_symbol_codec.cpp"
    "third_party/lzham/lzhamdecomp/lzham_timer.cpp"
    "third_party/lzham/lzhamdecomp/lzham_vector.cpp"
    "third_party/lzham/lzhamcomp/lzham_lzbase.cpp"
    "third_party/lzham/lzhamcomp/lzham_lzcomp.cpp"
    "third_party/lzham/lzhamcomp/lzham_lzcomp_internal.cpp"
    "third_party/lzham/lzhamcomp/lzham_lzcomp_state.cpp"
    "third_party/lzham/lzhamcomp/lzham_match_accel.cpp"
    "third_party/lzham/lzhamcomp/lzham_pthreads_threading.cpp"
    "third_party/lzham/lzhamcomp/lzham_win32_threading.cpp"
    "third_party/lzham/lzhamlib/lzham_lib.cpp"
    "third_party/zpaq/libzpaq.cpp"
)
LZHAM_OBJS=()
li=0
for src in "${LZHAM_SRCS[@]}"; do
    obj="$BUILD_TMP/l$li.o"; li=$((li + 1))
    "$CXX" $LZHAM_CXXFLAGS \
        -I"$RAIZ/native/third_party/lzham/include" \
        -I"$RAIZ/native/third_party/lzham/lzhamdecomp" \
        -I"$RAIZ/native/third_party/lzham/lzhamcomp" \
        -c "$RAIZ/native/$src" -o "$obj"
    LZHAM_OBJS+=("$obj")
done
echo "[gpurar_core] $CXX -> native/gpurar_core.$EXT"
# lz77_cpu.cpp junto: parsing="otimo" (DP) disponivel dentro do core.
$CXX $CXXFLAGS "-I$RAIZ/native/third_party/lhasa/lib" "-I$RAIZ/native/third_party/lhasa/lib/public" "$RAIZ/native/gpurar_core.cpp" "$RAIZ/native/lz77_cpu.cpp" "${VENDOR_OBJS[@]}" "${LZHAM_OBJS[@]}" -lm -o "$RAIZ/native/gpurar_core.$EXT"
echo "[lz77_cpu] $CXX -> native/lz77_cpu.$EXT"
$CXX $CXXFLAGS "$RAIZ/native/lz77_cpu.cpp" -o "$RAIZ/native/lz77_cpu.$EXT"

if command -v cargo >/dev/null 2>&1; then
    bash "$RAIZ/tools/build_cli_rust.sh"
else
    echo "cargo não encontrado: CLI nativa Rust não compilada (só bibliotecas)." >&2
fi

NVCC="${NVCC:-nvcc}"
if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "nvcc não encontrado: módulos CUDA não compilados (só lz77_cpu)." >&2
    exit 0
fi

if [ -z "${CUDA_HOME:-}" ]; then
    CUDA_HOME="$(dirname "$(dirname "$(command -v "$NVCC")")")"
fi
CUDART_INC="${CUDART_INC:-$CUDA_HOME/include}"
CRT_INC="${CRT_INC:-$CUDA_HOME/include/crt}"
CCCL_INC="${CCCL_INC:-$CUDA_HOME/include/cccl}"
ARCH="${ARCH:-sm_86}"

NVFLAGS=(-arch="$ARCH" -O3 -shared -std=c++17 "-I$CUDART_INC" "-I$RAIZ/native/third_party/lhasa/lib" "-I$RAIZ/native/third_party/lhasa/lib/public")
if [ -d "$CRT_INC" ]; then
    NVFLAGS+=("-I$CRT_INC")
fi

echo "[rans/inflate] $NVCC -> native/*.cu ($EXT)"
"$NVCC" "${NVFLAGS[@]}" "$RAIZ/native/rans_native.cu" -o "$RAIZ/native/rans_native.$EXT"
"$NVCC" "${NVFLAGS[@]}" "$RAIZ/native/inflate_native.cu" -o "$RAIZ/native/inflate_native.$EXT"

if [ ! -d "$CCCL_INC" ]; then
    echo "CCCL não encontrado em CCCL_INC=$CCCL_INC: lz77_native/deflate_pack não compilados." >&2
    exit 0
fi
CUBFLAGS=("${NVFLAGS[@]}" "-I$CCCL_INC" "-I$(dirname "$CCCL_INC")")
echo "[lz77/pack/gpurar_cuda] $NVCC -> native/*.cu (CUB: $CCCL_INC)"
"$NVCC" "${CUBFLAGS[@]}" "$RAIZ/native/lz77_native.cu" -o "$RAIZ/native/lz77_native.$EXT"
"$NVCC" "${CUBFLAGS[@]}" "$RAIZ/native/deflate_pack.cu" -o "$RAIZ/native/deflate_pack.$EXT"
"$NVCC" "${CUBFLAGS[@]}" -Xcompiler -fPIC "$RAIZ/native/gpurar_cuda.cu" "${VENDOR_OBJS[@]}" "${LZHAM_OBJS[@]}" -lm -o "$RAIZ/native/gpurar_cuda.$EXT"

echo "ok: native/*.$EXT gerados em $RAIZ/native"
