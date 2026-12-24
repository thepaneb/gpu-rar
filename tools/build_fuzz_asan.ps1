# Compila e executa o alvo standalone ASan dos decoders nativos (Windows/MSVC).
# Gera native\fuzz_asan.exe com /fsanitize=address e roda um lote determinístico
# de entradas aleatórias + casos estruturados; qualquer erro de memória falha.
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [int]$Seed = 12648430,
    [int]$Iteracoes = 3000,
    [switch]$SoCompilar
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$nat = Join-Path $raiz "native"
$exe = Join-Path $nat "fuzz_asan.exe"
if (-not (Test-Path $Vcvars)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($inst) { $Vcvars = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat" }
    }
}
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
Push-Location $nat
try {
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
        "third_party\lzma\Ppmd8Dec.c"
        "third_party\lzma\7zCrc.c"
        "third_party\lzma\7zCrcOpt.c "third_party\lzma\Aes.c" "third_party\lzma\AesOpt.c" "third_party\lzma\7zAes.c""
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
    & cl.exe /nologo /O1 /EHsc /std:c++17 /MD /Zi /fsanitize=address /DGPURAR_FUZZ_STANDALONE /DLZHAM_ANSI_CPLUSPLUS=1 /DZ7_ST /DNOJIT `
        "/Ithird_party\lzham\include" "/Ithird_party\lzham\lzhamdecomp" "/Ithird_party\lzham\lzhamcomp" `
        "/Ithird_party\brotli\include" "/Ithird_party\lhasa\lib" "/Ithird_party\lhasa\lib\public" `
        "/Fe:fuzz_asan.exe" "fuzz_target.cpp" "lz77_cpu.cpp" @vendor @lzham advapi32.lib
    if ($LASTEXITCODE -ne 0) { throw "cl /fsanitize=address falhou ($LASTEXITCODE)" }
    if (-not $SoCompilar) {
        & $exe $Seed $Iteracoes
        if ($LASTEXITCODE -ne 0) { throw "fuzz_asan falhou ($LASTEXITCODE)" }
    }
} finally {
    Pop-Location
    Remove-Item (Join-Path $nat "fuzz_target.obj"), (Join-Path $nat "lz77_cpu.obj"),
               (Join-Path $nat "fuzz_asan.pdb"), (Join-Path $nat "fuzz_asan.ilk"),
               (Join-Path $nat "fuzz_asan.lib"), (Join-Path $nat "fuzz_asan.exp") -Force -ErrorAction SilentlyContinue
    Get-ChildItem $nat -Filter "*.obj" -File -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}
Write-Host ("fuzz ASan ok: {0}" -f $exe)
