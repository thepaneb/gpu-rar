#!/usr/bin/env bash
# Compila a CLI nativa Rust (native/cli_rust -> native/gpurar-native) no Unix.
# Não depende de Python/torch; a CLI carrega native/gpurar_core.{so,dylib} e,
# se presente, native/gpurar_cuda.{so,dylib} via dlopen.
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo não encontrado: instale o Rust (https://rustup.rs) para compilar a CLI nativa." >&2
    exit 1
fi
echo "[cli_rust] cargo -> native/gpurar-native"
cargo build --release --offline --manifest-path "$RAIZ/native/cli_rust/Cargo.toml"
cp "$RAIZ/native/cli_rust/target/release/gpurar-native" "$RAIZ/native/gpurar-native"
chmod +x "$RAIZ/native/gpurar-native" 2>/dev/null || true
echo "gerado: $RAIZ/native/gpurar-native"
