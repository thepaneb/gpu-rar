# Compila o inflate nativo (native/inflate_native.cu -> native/inflate_native.dll)
# com o toolchain do CUDA redist extraido (sem instalador/admin), igual ao rans.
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
$fonte = Join-Path $raiz "native\inflate_native.cu"
$saida = Join-Path $raiz "native\inflate_native.dll"
if (-not (Test-Path $nvcc)) { throw "nvcc nao encontrado em $nvcc" }
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
$env:PATH = (Split-Path $nvcc) + ";" + $env:PATH
& $nvcc "-arch=$Arch" -O3 -shared -Xcompiler /MD $fonte `
    "-I$cudart\include" "-I$crt\include" "-L$cudart\lib\x64" -lcudart -o $saida
if ($LASTEXITCODE -ne 0) { throw "nvcc falhou ($LASTEXITCODE)" }
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
