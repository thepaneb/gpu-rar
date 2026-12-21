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
        "third_party\density\buffers\buffer.c", "third_party\density\structure\header.c"
    )
    & cl.exe /nologo /O1 /EHsc /std:c++17 /MD /Zi /fsanitize=address /DGPURAR_FUZZ_STANDALONE `
        "/Fe:fuzz_asan.exe" "fuzz_target.cpp" "lz77_cpu.cpp" @vendor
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
