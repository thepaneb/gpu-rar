#!/usr/bin/env bash
# Gera artefatos de release em Linux/macOS:
#   - wheel Python da plataforma (com .so/.dylib + gpurar-native embutidos)
#   - tarball da CLI nativa + bibliotecas do núcleo (gpurar-native-<versao>-<os>-<arch>.tar.gz)
#   - CHANGELOG.md e SHA256SUMS.txt (omitidos com SEM_META=1, ex.: CI agrega tudo)
# Uso: tools/gerar_release_unix.sh [versao] [pasta_saida]
set -euo pipefail

RAIZ="$(cd "$(dirname "$0")/.." && pwd)"
VERSAO="${1:-0.2.0}"
SAIDA_RAW="${2:-$RAIZ/dist/release/v$VERSAO}"
SAIDA="$SAIDA_RAW"
case "$SAIDA" in
    /*) ;;
    *) SAIDA="$RAIZ/$SAIDA_RAW" ;;
esac
rm -rf "$SAIDA"
mkdir -p "$SAIDA"

case "$(uname -s)" in
    Darwin) OS="macos"; EXT="dylib" ;;
    MINGW*|MSYS*|CYGWIN*) echo "use tools/gerar_release.ps1 no Windows" >&2; exit 1 ;;
    *) OS="linux"; EXT="so" ;;
esac
ARCH="$(uname -m)"
PY="${PYTHON:-python3}"

echo "== [1/4] núcleos nativos =="
if [ ! -f "$RAIZ/native/gpurar-native" ] || [ ! -f "$RAIZ/native/gpurar_core.$EXT" ]; then
    bash "$RAIZ/tools/build_native_unix.sh"
fi

echo "== [2/4] wheel Python =="
"$PY" -m pip wheel --no-build-isolation --no-deps "$RAIZ" -w "$SAIDA"

echo "== [3/4] CLI nativa (tar.gz) =="
STAGE="$(mktemp -d)"
BASE="gpurar-native-$VERSAO-$OS-$ARCH"
mkdir -p "$STAGE/$BASE"
cp "$RAIZ/native/gpurar-native" "$STAGE/$BASE/"
cp "$RAIZ/native/gpurar_core.$EXT" "$STAGE/$BASE/"
if [ -f "$RAIZ/native/gpurar_cuda.$EXT" ]; then
    cp "$RAIZ/native/gpurar_cuda.$EXT" "$STAGE/$BASE/"
fi
cat > "$STAGE/$BASE/LEIA-ME.txt" <<EOF
gpu-rar CLI nativa $VERSAO ($OS $ARCH, sem Python/torch)
==========================================================
./gpurar-native compress/decompress/deflate/inflate/zip/unzip --help
Requer: gpurar_core.$EXT (e gpurar_cuda.$EXT opcional para --motor cuda) nesta pasta.
EOF
tar -czf "$SAIDA/$BASE.tar.gz" -C "$STAGE" "$BASE"
rm -rf "$STAGE"

if [ "${SEM_META:-0}" != "1" ]; then
    echo "== [4/4] changelog e checksums =="
    DAY="$(date -u +%Y-%m-%d)"
    PREV="$(git -C "$RAIZ" describe --tags --abbrev=0 "v$VERSAO^" 2>/dev/null || true)"
    {
        echo "# gpu-rar v$VERSAO"
        echo
        echo "Data: $DAY"
        echo
        echo "## Mudanças"
        if [ -n "$PREV" ]; then
            git -C "$RAIZ" log --pretty=format:'- %s (%h)' "$PREV..HEAD"
        else
            git -C "$RAIZ" log --pretty=format:'- %s (%h)' -n 60
        fi
        echo
        echo
        echo "## Artefatos ($OS $ARCH)"
        (cd "$SAIDA" && for f in *; do
            [ -f "$f" ] || continue
            if [ "$f" = "SHA256SUMS.txt" ] || [ "$f" = "CHANGELOG.md" ]; then continue; fi
            echo "- $f"
        done)
    } > "$SAIDA/CHANGELOG.md"
    (cd "$SAIDA" && for f in *; do
        [ -f "$f" ] || continue
        if [ "$f" = "SHA256SUMS.txt" ]; then continue; fi
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$f"
        else
            shasum -a 256 "$f"
        fi
    done | sort -k2 > SHA256SUMS.txt)
fi
echo "release $OS/$ARCH pronta em: $SAIDA"
ls -lh "$SAIDA"
