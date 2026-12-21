# Empacota o gpu-rar para Windows:
#   1. gera o wheel (gpu_rar-<versao>-py3-none-win_amd64.whl) com as DLLs nativas
#      (gpurar_core, gpurar_cuda, lz77_native, deflate_pack, inflate_native,
#      rans_native, lz77_cpu) e a CLI Rust gpurar-native.exe dentro de gpurar/native/;
#   2. monta uma pasta portatil (dist\gpurar-portatil) com runtime Python embutido
#      ("venv embutido" = runtime base + site-packages do .venv), wheel instalado,
#      DLLs nativas, CLI nativa (gpurar-native.exe) e launchers gpurar.cmd / gpurar-gui.cmd;
#   3. opcionalmente (-Zip) compacta a pasta em .zip.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1
#   powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1 -Zip
#   powershell -ExecutionPolicy Bypass -File tools/empacotar_windows.ps1 -SemDeps   # bundle leve
#   (SemDeps: nao copia torch/numpy/brotli; instale com o pip embutido ou use -SamDeps
#    em uma maquina que ja tenha as dependencias no .venv)
param(
    [string]$Destino = "dist\gpurar-portatil",
    [string]$BasePython = "",
    [switch]$SemDeps,
    [switch]$Zip
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$py = Join-Path $raiz ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$dist = Join-Path $raiz "dist"
New-Item -ItemType Directory -Force $dist | Out-Null

# 1) wheel com DLLs nativas
$whl = Get-ChildItem $dist -Filter "gpu_rar-*.whl" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "[1/4] gerando wheel (com DLLs nativas)..."
& $py -m pip wheel --no-build-isolation --no-deps $raiz -w $dist | Out-Host
if ($LASTEXITCODE -ne 0) { throw "pip wheel falhou ($LASTEXITCODE)" }
$whl = Get-ChildItem $dist -Filter "gpu_rar-*.whl" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1

# 2) descobre o runtime Python base (home do .venv\pyvenv.cfg)
if (-not $BasePython) {
    $cfg = Join-Path $raiz ".venv\pyvenv.cfg"
    if (Test-Path $cfg) {
        $linha = Get-Content $cfg | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
        if ($linha) { $BasePython = ($linha -split '=', 2)[1].Trim() }
    }
}
if (-not $BasePython -or -not (Test-Path (Join-Path $BasePython "python.exe"))) {
    throw "Python base nao encontrado; passe -BasePython <pasta com python.exe>"
}
if (-not [System.IO.Path]::IsPathRooted($Destino)) { $Destino = Join-Path $raiz $Destino }

# 3) monta pasta portatil
Write-Host "[2/4] montando $Destino ..."
if (Test-Path $Destino) { Remove-Item $Destino -Recurse -Force }
$pyDest = Join-Path $Destino "python"
New-Item -ItemType Directory -Force $pyDest | Out-Null
# runtime base: executaveis/DLLs do topo + DLLs + Lib + tcl (sem Doc/include/libs)
Get-ChildItem $BasePython -File | Where-Object {
    $_.Name -match '^(python|pythonw|python3|vcruntime|ucrtbase).*\.(exe|dll)$' -or $_.Name -eq 'LICENSE.txt'
} | Copy-Item -Destination $pyDest -Force
foreach ($sub in @("DLLs", "Lib", "tcl")) {
    $orig = Join-Path $BasePython $sub
    if (Test-Path $orig) {
        robocopy $orig (Join-Path $pyDest $sub) /E /MT:8 /R:1 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null
        if ($LASTEXITCODE -ge 8) { throw "robocopy $sub falhou ($LASTEXITCODE)" }
    }
}
$spDest = Join-Path $pyDest "Lib\site-packages"
if (Test-Path $spDest) { Remove-Item $spDest -Recurse -Force }
New-Item -ItemType Directory -Force $spDest | Out-Null
if (-not $SemDeps) {
    $spOrig = Join-Path $raiz ".venv\Lib\site-packages"
    if (-not (Test-Path $spOrig)) { throw "site-packages do .venv nao encontrado em $spOrig" }
    robocopy $spOrig $spDest /E /MT:8 /R:1 /W:1 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy site-packages falhou ($LASTEXITCODE)" }
}
# instala o wheel (que ja contem gpurar/native/*.dll) no site-packages portatil
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::ExtractToDirectory($whl.FullName, $spDest)
# tambem mantem uma copia visivel das DLLs em native/ ao lado dos launchers
$natDest = Join-Path $Destino "native"
New-Item -ItemType Directory -Force $natDest | Out-Null
Get-ChildItem (Join-Path $raiz "native") -Filter "*.dll" -File -ErrorAction SilentlyContinue |
    ForEach-Object { Copy-Item $_.FullName $natDest -Force }
# CLI nativa Rust (sem Python/torch): copiada para a raiz (com as DLLs em native\)
$cliNat = Join-Path $raiz "native\gpurar-native.exe"
if (Test-Path $cliNat) {
    Copy-Item $cliNat (Join-Path $Destino "gpurar-native.exe") -Force
} else {
    Write-Host "aviso: native\gpurar-native.exe ausente (rode tools\build_cli_rust.ps1)" -ForegroundColor Yellow
}
# copia o gpurar-native.exe tambem para native\ para rodar direto da pasta extraida
if (Test-Path $cliNat) { Copy-Item $cliNat (Join-Path $natDest "gpurar-native.exe") -Force }
# launchers
@'
@echo off
setlocal
"%~dp0python\python.exe" -s -m gpurar %*
'@ | Set-Content -Encoding ascii (Join-Path $Destino "gpurar.cmd")
@'
@echo off
setlocal
"%~dp0python\python.exe" -s -m gpurar gui %*
'@ | Set-Content -Encoding ascii (Join-Path $Destino "gpurar-gui.cmd")
@'
gpu-rar portatil
================
Execute:
  gpurar.cmd --help
  gpurar.cmd compress arquivo.bin
  gpurar.cmd deflate arquivo.bin -o arquivo.deflate --parsing otimo
  gpurar-gui.cmd

Runtime Python + site-packages embutidos em python\, DLLs nativas em
native\ (e tambem dentro de python\Lib\site-packages\gpurar\native\).
CLI nativa sem Python/torch: gpurar-native.exe (usa native\gpurar_core.dll e,
para .gpurar em arquivos grandes, native\gpurar_cuda.dll com --motor auto/cuda).
Requer GPU NVIDIA + driver apenas para --device cuda ou --motor cuda (o
caminho CPU funciona sem GPU).
'@ | Set-Content -Encoding utf8 (Join-Path $Destino "LEIA-ME.txt")

$tam = (Get-ChildItem $Destino -Recurse -File -Force | Measure-Object Length -Sum).Sum
Write-Host ("[3/4] pronto: $Destino ({0:N0} MB, wheel {1})" -f ($tam / 1MB), $whl.Name)
Write-Host "      versao: $(& (Join-Path $pyDest 'python.exe') -m gpurar --version)"

if ($Zip) {
    $zipPath = "$Destino.zip"
    Write-Host "[4/4] compactando em $zipPath ..."
    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($Destino, $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal, $true)
    Write-Host ("      {0} ({1:N0} MB)" -f $zipPath, ((Get-Item $zipPath).Length / 1MB))
}
