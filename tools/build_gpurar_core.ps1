# Compila o núcleo nativo .gpurar (native/gpurar_core.cpp -> native/gpurar_core.dll)
# com MSVC (cl.exe) do ambiente vcvars64. Não depende de CUDA nem de Python.
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$fonte = Join-Path $raiz "native\gpurar_core.cpp"
$saida = Join-Path $raiz "native\gpurar_core.dll"
if (-not (Test-Path $fonte)) { throw "fonte nao encontrada: $fonte" }
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
# Fontes C vendorizados (compilados como C pelo cl; ver THIRD_PARTY_NOTICES.md).
$vendor = @(
    "third_party\lzfse\lzfse_decode.c", "third_party\lzfse\lzfse_decode_base.c",
    "third_party\lzfse\lzfse_encode.c", "third_party\lzfse\lzfse_encode_base.c",
    "third_party\lzfse\lzfse_fse.c", "third_party\lzfse\lzvn_decode_base.c",
    "third_party\lzfse\gpurar_lzvn_decode.c", "third_party\lzfse\lzvn_encode_base.c",
    "third_party\density\globals.c", "third_party\density\algorithms\algorithms.c",
    "third_party\density\algorithms\dictionaries.c",
    "third_party\density\algorithms\chameleon\core\chameleon_decode.c",
    "third_party\density\algorithms\chameleon\core\chameleon_encode.c",
    "third_party\density\algorithms\cheetah\core\cheetah_decode.c",
    "third_party\density\algorithms\cheetah\core\cheetah_encode.c",
    "third_party\density\algorithms\lion\core\lion_decode.c",
    "third_party\density\algorithms\lion\core\lion_encode.c",
    "third_party\density\algorithms\lion\forms\lion_form_model.c",
    "third_party\density\buffers\buffer.c", "third_party\density\structure\header.c",
    "third_party\lizard\lizard_compress.c", "third_party\lizard\lizard_decompress.c",
    "third_party\lizard\entropy\debug.c", "third_party\lizard\entropy\entropy_common.c",
    "third_party\lizard\entropy\fse_compress.c", "third_party\lizard\entropy\fse_decompress.c",
    "third_party\lizard\entropy\hist.c", "third_party\lizard\entropy\huf_compress.c",
    "third_party\lizard\entropy\huf_decompress.c"
)

# Fontes C++ vendorizados do LZHAM (dominio publico; ver THIRD_PARTY_NOTICES.md).
$lzham = @(
    "third_party\lzham\lzhamdecomp\lzham_assert.cpp",
    "third_party\lzham\lzhamdecomp\lzham_checksum.cpp",
    "third_party\lzham\lzhamdecomp\lzham_huffman_codes.cpp",
    "third_party\lzham\lzhamdecomp\lzham_lzdecomp.cpp",
    "third_party\lzham\lzhamdecomp\lzham_lzdecompbase.cpp",
    "third_party\lzham\lzhamdecomp\lzham_mem.cpp",
    "third_party\lzham\lzhamdecomp\lzham_platform.cpp",
    "third_party\lzham\lzhamdecomp\lzham_prefix_coding.cpp",
    "third_party\lzham\lzhamdecomp\lzham_symbol_codec.cpp",
    "third_party\lzham\lzhamdecomp\lzham_timer.cpp",
    "third_party\lzham\lzhamdecomp\lzham_vector.cpp",
    "third_party\lzham\lzhamcomp\lzham_lzbase.cpp",
    "third_party\lzham\lzhamcomp\lzham_lzcomp.cpp",
    "third_party\lzham\lzhamcomp\lzham_lzcomp_internal.cpp",
    "third_party\lzham\lzhamcomp\lzham_lzcomp_state.cpp",
    "third_party\lzham\lzhamcomp\lzham_match_accel.cpp",
    "third_party\lzham\lzhamcomp\lzham_pthreads_threading.cpp",
    "third_party\lzham\lzhamcomp\lzham_win32_threading.cpp",
    "third_party\lzham\lzhamlib\lzham_lib.cpp"
)

Push-Location (Join-Path $raiz "native")
try {
    # lz77_cpu.cpp entra junto para o parsing="otimo" (DP) no proprio core.
    & cl.exe /nologo /O2 /LD /EHsc /std:c++17 /DLZHAM_ANSI_CPLUSPLUS=1 `
        "/Ithird_party\lzham\include" "/Ithird_party\lzham\lzhamdecomp" "/Ithird_party\lzham\lzhamcomp" `
        "/Fe:gpurar_core.dll" "gpurar_core.cpp" "lz77_cpu.cpp" @vendor @lzham
    if ($LASTEXITCODE -ne 0) { throw "cl falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
    Remove-Item (Join-Path $raiz "native\gpurar_core.obj"),
               (Join-Path $raiz "native\gpurar_core.exp"),
               (Join-Path $raiz "native\lz77_cpu.obj") -Force -ErrorAction SilentlyContinue
    Get-ChildItem (Join-Path $raiz "native") -Filter "*.obj" -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
