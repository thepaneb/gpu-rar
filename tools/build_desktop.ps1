# Compila a GUI de produto Tauri v2 (desktop/src-tauri -> gpurar-desktop.exe)
# e monta dist\gpurar-desktop\ com o executável + CLI nativa + DLLs do núcleo.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File tools/build_desktop.ps1
#   (requer Rust/cargo; se a CLI/DLLs não existirem, chama os builds nativos)
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [switch]$SemCopiar
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$nat = Join-Path $raiz "native"

if (-not (Test-Path (Join-Path $nat "gpurar_core.dll"))) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_gpurar_core.ps1") -Vcvars $Vcvars
}
if (-not (Test-Path (Join-Path $nat "gpurar-native.exe"))) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_cli_rust.ps1") -Vcvars $Vcvars
}
# gpurar_cuda.dll é opcional (se o toolchain CUDA redist estiver disponível e ainda não compilado)
if (-not (Test-Path (Join-Path $nat "gpurar_cuda.dll"))) {
    try {
        & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_gpurar_cuda.ps1")
    } catch {
        Write-Host "aviso: gpurar_cuda.dll não compilada (GUI seguirá com o motor CPU)" -ForegroundColor Yellow
    }
}

# Recursos embutidos no bundle Tauri (resources/*): CLI nativa + DLLs do núcleo
$resDir = Join-Path $raiz "desktop\src-tauri\resources"
New-Item -ItemType Directory -Force $resDir | Out-Null
Get-ChildItem $resDir -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^gpurar-' -or $_.Extension -in '.dll', '.so', '.dylib' } |
    Remove-Item -Force -ErrorAction SilentlyContinue
foreach ($arq in @("gpurar-native.exe", "gpurar_core.dll", "gpurar_cuda.dll")) {
    $orig = Join-Path $nat $arq
    if (Test-Path $orig) { Copy-Item $orig (Join-Path $resDir $arq) -Force }
}

Write-Host "[desktop] cargo build --release ..."
cargo build --release --manifest-path (Join-Path $raiz "desktop\src-tauri\Cargo.toml")
if ($LASTEXITCODE -ne 0) { throw "cargo build falhou ($LASTEXITCODE)" }

$exe = Join-Path $raiz "desktop\src-tauri\target\release\gpurar-desktop.exe"
if (-not (Test-Path $exe)) { throw "executável não encontrado: $exe" }
if ($SemCopiar) {
    Write-Host ("gerado: {0} ({1} bytes)" -f $exe, (Get-Item $exe).Length)
    exit 0
}

$dest = Join-Path $raiz "dist\gpurar-desktop"
if (Test-Path $dest) { Remove-Item $dest -Recurse -Force }
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item $exe (Join-Path $dest "gpurar-desktop.exe") -Force
foreach ($arq in @("gpurar-native.exe", "gpurar_core.dll", "gpurar_cuda.dll")) {
    $orig = Join-Path $nat $arq
    if (Test-Path $orig) { Copy-Item $orig (Join-Path $dest $arq) -Force }
}
$readme = @'
gpu-rar desktop (Tauri v2)
==========================
Execute gpurar-desktop.exe.
- backend Rust fala com gpurar-native.exe (mesma pasta) + gpurar_core.dll/gpurar_cuda.dll
- fila, perfis, histórico, bandeja do sistema, drag-and-drop
- sem Python/torch; ~3.5 MB (GUI) + ~1.5 MB (núcleo nativo)
Requer Microsoft Edge WebView2 Runtime (nativo no Windows 10/11 atualizado).
'@
Set-Content -Path (Join-Path $dest "LEIA-ME.txt") -Value $readme -Encoding UTF8
$tam = (Get-ChildItem $dest -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("pronto: {0} ({1:N2} MB)" -f $dest, ($tam / 1MB))
