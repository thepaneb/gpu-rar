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
Push-Location (Join-Path $raiz "native")
try {
    # lz77_cpu.cpp entra junto para o parsing="otimo" (DP) no proprio core.
    & cl.exe /nologo /O2 /LD /EHsc /std:c++17 "/Fe:gpurar_core.dll" "gpurar_core.cpp" "lz77_cpu.cpp"
    if ($LASTEXITCODE -ne 0) { throw "cl falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
    Remove-Item (Join-Path $raiz "native\gpurar_core.obj"),
               (Join-Path $raiz "native\gpurar_core.exp"),
               (Join-Path $raiz "native\lz77_cpu.obj") -Force -ErrorAction SilentlyContinue
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
