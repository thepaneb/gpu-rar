# Compila e roda o benchmark do nvCOMP (referência da NVIDIA).
# Gera results/nvcomp.csv com: algoritmo,arquivo,mib,compress_ms,decompress_ms,razao,ok
param(
    [string]$Nvcomp = "C:\Users\gilcl\AppData\Local\Temp\opencode\nvcomp\nvcomp-windows-x86_64-6.1.0.15_cuda13-archive",
    [string]$Cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [string]$Algoritmos = "lz4,snappy,ans,gdeflate",
    [string]$Dados = "results\nvcomp_input",
    [double]$ChunkMib = 1.0,
    [int]$Reps = 5
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $PSScriptRoot "nvcomp_bench.exe"

Write-Host "compilando nvcomp_bench.exe ..."
cmd /c "`"$Vcvars`" >NUL 2>&1 && cl /nologo /O2 /EHsc /std:c++17 `"$PSScriptRoot\nvcomp_bench.cpp`" /I`"$Nvcomp\include`" /I`"$Cuda\include`" /Fe:`"$exe`" /Fo:`"$PSScriptRoot\`" /link /LIBPATH:`"$Nvcomp\lib`" nvcomp.lib /LIBPATH:`"$Cuda\lib\x64`" cudart.lib"
if ($LASTEXITCODE -ne 0) { throw "falha na compilacao" }

Write-Host "rodando ($Algoritmos) ..."
$env:PATH = "$Nvcomp\bin;$Cuda\bin;$Cuda\bin\x64;" + $env:PATH
$dadosAbs = (Resolve-Path (Join-Path $raiz $Dados)).Path
$saida = Join-Path $raiz "results\nvcomp.csv"
& $exe $dadosAbs $Algoritmos $ChunkMib $Reps | Out-File -Encoding utf8 $saida
Write-Host "resultados em $saida"
