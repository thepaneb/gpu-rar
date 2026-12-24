# Compila o extrator 7z faseado (native/un7z.c -> native/un7z.exe)
# Usa LZMA SDK (domínio público) vendorizado em native/third_party/lzma.
param(
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$native = Join-Path $raiz "native"
$fonte = Join-Path $native "un7z.c"
$saida = Join-Path $native "un7z.exe"
if (-not (Test-Path $fonte)) { throw "fonte nao encontrada: $fonte" }
$envs = cmd /c "`"$Vcvars`" >NUL 2>&1 && set"
if ($LASTEXITCODE -ne 0) { throw "vcvars64 falhou" }
foreach ($line in $envs) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
Push-Location $native
try {
    cl /nologo /O2 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /DZ7_PPMD_SUPPORT /I third_party/lzma un7z.c `
        third_party/lzma/7zAlloc.c third_party/lzma/7zArcIn.c third_party/lzma/7zBuf.c `
        third_party/lzma/7zBuf2.c third_party/lzma/7zCrc.c third_party/lzma/7zCrcOpt.c `
        third_party/lzma/Aes.c third_party/lzma/AesOpt.c third_party/lzma/7zAes.c `
        third_party/lzma/7zDec.c third_party/lzma/7zStream.c third_party/lzma/7zFile.c `
        third_party/lzma/Sha256.c third_party/lzma/Sha256Opt.c `
        third_party/lzma/Bcj2.c third_party/lzma/Bra.c third_party/lzma/Bra86.c `
        third_party/lzma/CpuArch.c third_party/lzma/Delta.c third_party/lzma/LzmaDec.c `
        third_party/lzma/Lzma2Dec.c third_party/lzma/Ppmd7.c third_party/lzma/Ppmd7Dec.c `
        /Fe:un7z.exe
    if ($LASTEXITCODE -ne 0) { throw "cl falhou" }
    Write-Output "ok: $saida"
} finally {
    Pop-Location
}
