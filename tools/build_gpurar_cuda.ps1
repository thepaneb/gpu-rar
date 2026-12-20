# Compila o núcleo CUDA do .gpurar alg2 (native/gpurar_cuda.cu -> native/gpurar_cuda.dll)
# com o toolchain do CUDA redist extraído + CCCL/CUB (sem Python/torch).
param(
    [string]$CudaRedist = "C:\Users\gilcl\AppData\Local\Temp\opencode\cuda",
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [string]$Arch = "sm_86"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$nvcc = Join-Path $CudaRedist "cuda_nvcc-windows-x86_64-13.5.79-archive\bin\nvcc.exe"
$cudart = Join-Path $CudaRedist "cuda_cudart-windows-x86_64-13.5.76-archive"
$crt = Join-Path $CudaRedist "cuda_crt-windows-x86_64-13.5.79-archive"
$cccl = Join-Path $CudaRedist "cuda_cccl-windows-x86_64-13.2.86-archive"
$fonte = Join-Path $raiz "native\gpurar_cuda.cu"
$saida = Join-Path $raiz "native\gpurar_cuda.dll"
if (-not (Test-Path $nvcc)) { throw "nvcc nao encontrado em $nvcc" }
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
$env:PATH = (Split-Path $nvcc) + ";" + $env:PATH
Push-Location (Join-Path $raiz "native")
try {
    & $nvcc "-arch=$Arch" -O3 -shared -std=c++17 -Xcompiler "/MD,/EHsc,/Zc:preprocessor" $fonte `
        "-I$cudart\include" "-I$crt\include" "-I$cccl\include\cccl" "-I$cccl\include" `
        "-L$cudart\lib\x64" -lcudart -o $saida
    if ($LASTEXITCODE -ne 0) { throw "nvcc falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
