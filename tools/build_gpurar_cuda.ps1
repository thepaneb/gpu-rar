# Compila o núcleo CUDA do .gpurar + Deflate/ZIP nativo (sem Python/torch):
#   native/gpurar_cuda.cu   (alg1/alg2 CUDA + deflate/inflate GPU + QI Deflate)
#   native/lz77_native.cu   (LZ77 greedy/Pareto CUDA)
#   native/deflate_pack.cu  (tokens + bit-packing CUDA)
#   native/inflate_native.cu(inflate CUDA em lote/stream)
#   native/lz77_cpu.cpp     (DP ótimo de CPU para parsing="otimo")
# -> native/gpurar_cuda.dll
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
$nat = Join-Path $raiz "native"
$saida = Join-Path $nat "gpurar_cuda.dll"
if (-not (Test-Path $nvcc)) { throw "nvcc nao encontrado em $nvcc" }
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
$env:PATH = (Split-Path $nvcc) + ";" + $env:PATH
$fontes = @("gpurar_cuda.cu", "lz77_native.cu", "deflate_pack.cu", "inflate_native.cu", "lz77_cpu.cpp")
Push-Location $nat
try {
    & $nvcc "-arch=$Arch" -O3 -shared -std=c++17 -Xcompiler "/MD,/EHsc,/Zc:preprocessor" @fontes `
        "-I$cudart\include" "-I$crt\include" "-I$cccl\include\cccl" "-I$cccl\include" `
        "-L$cudart\lib\x64" -lcudart -o $saida
    if ($LASTEXITCODE -ne 0) { throw "nvcc falhou ($LASTEXITCODE)" }
} finally {
    Pop-Location
    Get-ChildItem $nat -Include "*.obj","*.lib","*.exp" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^(gpurar_cuda|lz77_native|deflate_pack|inflate_native|lz77_cpu)\.(obj|lib|exp)$' } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
