# Compila os instaladores Inno Setup do gpu-rar.
#   -Tipo desktop  -> tools\gpurar-desktop.iss -> dist\gpurar-desktop-setup-<versao>.exe
#   -Tipo portatil -> tools\gpurar.iss         -> dist\gpurar-setup-<versao>.exe
# Procura ISCC.exe em: $env:ISCC_EXE, PATH, Program Files, pasta local
# (tools\_inno\ISCC.exe) e %TEMP%\opencode\innosetup7\ISCC.exe.
# Com -BaixarInno, baixa o instalador oficial do Inno Setup 7 para uma pasta
# temporária e instala silenciosamente /CURRENTUSER (sem admin/UAC).
param(
    [ValidateSet("desktop", "portatil")]
    [string]$Tipo = "desktop",
    [switch]$BaixarInno
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$iss = if ($Tipo -eq "desktop") { Join-Path $raiz "tools\gpurar-desktop.iss" } else { Join-Path $raiz "tools\gpurar.iss" }

function Achar-Iscc {
    $cands = @()
    if ($env:ISCC_EXE) { $cands += $env:ISCC_EXE }
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $cands += $cmd.Source }
    $cands += @(
        (Join-Path $raiz "tools\_inno\ISCC.exe"),
        (Join-Path $env:TEMP "opencode\innosetup7\ISCC.exe"),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 7\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 7\ISCC.exe"
    )
    foreach ($c in $cands) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

$iscc = Achar-Iscc
if (-not $iscc -and $BaixarInno) {
    $tmp = Join-Path $env:TEMP "opencode"
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $inst = Join-Path $tmp "innosetup-7.1.1-x64.exe"
    if (-not (Test-Path $inst)) {
        Write-Host "baixando Inno Setup 7.1.1..."
        Invoke-WebRequest -Uri "https://github.com/jrsoftware/issrc/releases/download/is-7_1_1/innosetup-7.1.1-x64.exe" -OutFile $inst -UseBasicParsing
    }
    $dir = Join-Path $tmp "innosetup7"
    if (-not (Test-Path (Join-Path $dir "ISCC.exe"))) {
        Write-Host "instalando Inno Setup em $dir (/CURRENTUSER, sem admin)..."
        $p = Start-Process -FilePath $inst -ArgumentList "/VERYSILENT","/SUPPRESSMSGBOXES","/NORESTART","/CURRENTUSER","/NOICONS","/DIR=`"$dir`"" -Wait -PassThru
        if ($p.ExitCode -ne 0) { throw "instalador do Inno Setup falhou (código $($p.ExitCode))" }
    }
    $iscc = Join-Path $dir "ISCC.exe"
}
if (-not $iscc) {
    throw "ISCC.exe (Inno Setup) não encontrado; instale o Inno Setup 6/7, defina ISCC_EXE ou use -BaixarInno"
}
if (-not (Test-Path $iss)) { throw "script .iss não encontrado: $iss" }
$srcDir = Join-Path $raiz "dist\gpurar-portatil"
if ($Tipo -eq "portatil" -and -not (Test-Path (Join-Path $srcDir "gpurar.cmd"))) {
    throw "monte antes dist\gpurar-portatil com tools\empacotar_windows.ps1"
}
if ($Tipo -eq "desktop" -and -not (Test-Path (Join-Path $raiz "dist\gpurar-desktop\gpurar-desktop.exe"))) {
    throw "monte antes dist\gpurar-desktop com tools\build_desktop.ps1"
}
Write-Host "[inno] $iscc -> $iss"
& $iscc $iss
if ($LASTEXITCODE -ne 0) { throw "ISCC falhou ($LASTEXITCODE)" }
Get-ChildItem (Join-Path $raiz "dist") -Filter "gpurar*setup-*.exe" | Sort-Object LastWriteTime -Descending |
    Select-Object -First 1 | ForEach-Object { Write-Host ("gerado: {0} ({1:N2} MB)" -f $_.FullName, ($_.Length / 1MB)) }
