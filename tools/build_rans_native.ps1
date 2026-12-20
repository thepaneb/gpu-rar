# Compila o kernel rANS nativo (native/rans_native.cu -> native/rans_native.dll)
# usando o toolchain do CUDA redist extraido (sem instalador/admin):
#   cuda_nvcc (nvcc.exe) + libnvvm (nvvm/bin/cicc) + cuda_cudart (headers/lib)
#   + cuda_crt (headers) + Visual Studio (cl.exe via vcvars64.bat).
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
$fonte = Join-Path $raiz "native\rans_native.cu"
$saida = Join-Path $raiz "native\rans_native.dll"

if (-not (Test-Path $nvcc)) { throw "nvcc nao encontrado em $nvcc" }

# captura o ambiente do vcvars (cl.exe, libs do MSVC) na sessao atual
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
$env:PATH = (Split-Path $nvcc) + ";" + $env:PATH

& $nvcc "-arch=$Arch" -O3 -shared -Xcompiler /MD $fonte `
    "-I$cudart\include" "-I$crt\include" "-L$cudart\lib\x64" -lcudart -o $saida
if ($LASTEXITCODE -ne 0) { throw "nvcc falhou ($LASTEXITCODE)" }
Write-Host ("gerado: {0} ({1} bytes)" -f $saida, (Get-Item $saida).Length)
