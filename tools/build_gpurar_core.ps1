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
    "third_party\lizard\entropy\huf_decompress.c",
    "third_party\brotli\common\constants.c"
    "third_party\brotli\common\context.c"
    "third_party\brotli\common\dictionary.c"
    "third_party\brotli\common\platform.c"
    "third_party\brotli\common\shared_dictionary.c"
    "third_party\brotli\common\transform.c"
    "third_party\brotli\dec\bit_reader.c"
    "third_party\brotli\dec\decode.c"
    "third_party\brotli\dec\huffman.c"
    "third_party\brotli\dec\state.c"
    "third_party\brotli\enc\backward_references.c"
    "third_party\brotli\enc\backward_references_hq.c"
    "third_party\brotli\enc\bit_cost.c"
    "third_party\brotli\enc\block_splitter.c"
    "third_party\brotli\enc\brotli_bit_stream.c"
    "third_party\brotli\enc\cluster.c"
    "third_party\brotli\enc\command.c"
    "third_party\brotli\enc\compound_dictionary.c"
    "third_party\brotli\enc\compress_fragment.c"
    "third_party\brotli\enc\compress_fragment_two_pass.c"
    "third_party\brotli\enc\dictionary_hash.c"
    "third_party\brotli\enc\encode.c"
    "third_party\brotli\enc\encoder_dict.c"
    "third_party\brotli\enc\entropy_encode.c"
    "third_party\brotli\enc\fast_log.c"
    "third_party\brotli\enc\histogram.c"
    "third_party\brotli\enc\literal_cost.c"
    "third_party\brotli\enc\memory.c"
    "third_party\brotli\enc\metablock.c"
    "third_party\brotli\enc\static_dict.c"
    "third_party\brotli\enc\utf8_util.c"
    "third_party\bzip2\blocksort.c"
    "third_party\bzip2\bz_huffman.c"
    "third_party\bzip2\crctable.c"
    "third_party\bzip2\randtable.c"
    "third_party\bzip2\compress.c"
    "third_party\bzip2\decompress.c"
    "third_party\bzip2\bzlib.c"
    "third_party\lzma\LzmaEnc.c"
    "third_party\lzma\LzmaDec.c"
    "third_party\lzma\Lzma2Enc.c"
    "third_party\lzma\Lzma2Dec.c"
    "third_party\lzma\LzFind.c"
    "third_party\lzma\LzFindOpt.c"
    "third_party\lzma\Ppmd8.c"
    "third_party\lzma\Ppmd8Enc.c"
    "third_party\lzma\7zAlloc.c"
    "third_party\lzma\7zArcIn.c"
    "third_party\lzma\7zBuf.c"
    "third_party\lzma\7zBuf2.c"
    "third_party\lzma\7zDec.c"
    "third_party\lzma\7zStream.c"
    "third_party\lzma\7zFile.c"
    "third_party\lzma\Bcj2.c"
    "third_party\lzma\Ppmd7.c"
    "third_party\lzma\Ppmd7Dec.c"
    "third_party\lzma\Ppmd8Dec.c"
    "third_party\lzma\7zCrc.c"
    "third_party\lzma\7zCrcOpt.c"
    "third_party\lzma\Aes.c"
    "third_party\lzma\AesOpt.c"
    "third_party\lzma\7zAes.c"
    "third_party\lzma\CpuArch.c"
    "third_party\lzma\XzCrc64.c", "third_party\lzma\XzCrc64Opt.c"
    "third_party\lzma\Sha256.c"
    "third_party\lzma\Sha256Opt.c", "third_party\lzma\Bra.c",
    "third_party\lzma\Bra86.c", "third_party\lzma\Delta.c"
    "third_party\lhasa\lib\crc16.c",
    "third_party\lhasa\lib\ext_header.c",
    "third_party\lhasa\lib\lha_decoder.c",
    "third_party\lhasa\lib\lha_file_header.c",
    "third_party\lhasa\lib\lha_input_stream.c",
    "third_party\lhasa\lib\lha_basic_reader.c",
    "third_party\lhasa\lib\lha_endian.c",
    "third_party\lhasa\lib\lh1_decoder.c",
    "third_party\lhasa\lib\lh5_decoder.c",
    "third_party\lhasa\lib\lh6_decoder.c",
    "third_party\lhasa\lib\lh7_decoder.c",
    "third_party\lhasa\lib\lhx_decoder.c",
    "third_party\lhasa\lib\lk7_decoder.c",
    "third_party\lhasa\lib\lz5_decoder.c",
    "third_party\lhasa\lib\lzs_decoder.c",
    "third_party\lhasa\lib\null_decoder.c",
    "third_party\lhasa\lib\pm1_decoder.c",
    "third_party\lhasa\lib\pm2_decoder.c",
    "third_party\lhasa\lib\lha_arch_win32.c"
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
    "third_party\lzham\lzhamlib\lzham_lib.cpp",
    "third_party\zpaq\libzpaq.cpp"
)

Push-Location (Join-Path $raiz "native")
try {
    # lz77_cpu.cpp entra junto para o parsing="otimo" (DP) no proprio core.
    & cl.exe /nologo /O2 /LD /EHsc /std:c++17 /DLZHAM_ANSI_CPLUSPLUS=1 /DZ7_ST /DNOJIT /DZ7_PPMD_SUPPORT `
        "/Ithird_party\lzham\include" "/Ithird_party\lzham\lzhamdecomp" "/Ithird_party\lzham\lzhamcomp" `
        "/Ithird_party\brotli\include" "/Ithird_party\lhasa\lib" "/Ithird_party\lhasa\lib\public" `
        "/Fe:gpurar_core.dll" "gpurar_core.cpp" "lz77_cpu.cpp" @vendor @lzham advapi32.lib
    if ($LASTEXITCODE -ne 0) { throw "cl falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
    Remove-Item (Join-Path $raiz "native\gpurar_core.obj"),
               (Join-Path $raiz "native\gpurar_core.exp"),
               (Join-Path $raiz "native\lz77_cpu.obj") -Force -ErrorAction SilentlyContinue
    Get-ChildItem (Join-Path $raiz "native") -Filter "*.obj" -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
