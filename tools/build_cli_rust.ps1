# Compila a CLI nativa Rust (native/cli_rust -> native/gpurar-native.exe)
# e garante que o gpurar_core.dll (C++ puro, sem torch) foi gerado.
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$core = Join-Path $raiz "native\gpurar_core.dll"
if (-not (Test-Path $core)) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_gpurar_core.ps1") -Vcvars $Vcvars
    if ($LASTEXITCODE -ne 0) { throw "build_gpurar_core falhou" }
}
$manifest = Join-Path $raiz "native\cli_rust\Cargo.toml"
cargo build --release --offline --manifest-path $manifest
if ($LASTEXITCODE -ne 0) { throw "cargo build falhou ($LASTEXITCODE)" }
$exe = Join-Path $raiz "native\cli_rust\target\release\gpurar-native.exe"
$saida = Join-Path $raiz "native\gpurar-native.exe"
Copy-Item $exe $saida -Force
Write-Host ("gerado: {0} ({1} bytes) ao lado de {2}" -f $saida, (Get-Item $saida).Length, $core)
