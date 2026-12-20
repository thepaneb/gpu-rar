# Compila o LZ77 nativo de CPU (native/lz77_cpu.cpp -> native/lz77_cpu.dll)
# com o MSVC (cl.exe) do ambiente vcvars64.
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$fonte = Join-Path $raiz "native\lz77_cpu.cpp"
$saida = Join-Path $raiz "native\lz77_cpu.dll"
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
Push-Location (Join-Path $raiz "native")
try {
    & cl.exe /nologo /O2 /LD /EHsc /std:c++17 "/Fe:lz77_cpu.dll" "lz77_cpu.cpp"
    if ($LASTEXITCODE -ne 0) { throw "cl falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
    Remove-Item (Join-Path $raiz "native\lz77_cpu.obj"),
               (Join-Path $raiz "native\lz77_cpu.lib"),
               (Join-Path $raiz "native\lz77_cpu.exp") -Force -ErrorAction SilentlyContinue
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
