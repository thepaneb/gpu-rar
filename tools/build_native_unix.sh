#!/usr/bin/env bash
# Compila os módulos nativos em Linux/macOS (sem admin).
#
# - lz77_cpu (C++ puro) é sempre compilado com $CXX (c++/g++/clang++).
# - Se nvcc estiver no PATH (ou NVCC=<caminho>), compila também rans_native,
#   inflate_native, lz77_native e deflate_pack como .so/.dylib.
#   Para CUB/CCCL (lz77_native/deflate_pack) aponte CCCL_INC para a pasta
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
echo "[gpurar_core] $CXX -> native/gpurar_core.$EXT"
$CXX $CXXFLAGS "$RAIZ/native/gpurar_core.cpp" -o "$RAIZ/native/gpurar_core.$EXT"
echo "[lz77_cpu] $CXX -> native/lz77_cpu.$EXT"
$CXX $CXXFLAGS "$RAIZ/native/lz77_cpu.cpp" -o "$RAIZ/native/lz77_cpu.$EXT"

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

NVFLAGS=(-arch="$ARCH" -O3 -shared -std=c++17 "-I$CUDART_INC")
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
echo "[lz77/pack] $NVCC -> native/*.cu (CUB: $CCCL_INC)"
"$NVCC" "${CUBFLAGS[@]}" "$RAIZ/native/lz77_native.cu" -o "$RAIZ/native/lz77_native.$EXT"
"$NVCC" "${CUBFLAGS[@]}" "$RAIZ/native/deflate_pack.cu" -o "$RAIZ/native/deflate_pack.$EXT"

echo "ok: native/*.$EXT gerados em $RAIZ/native"
