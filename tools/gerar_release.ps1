# Gera os artefatos de release para Windows do gpu-rar em uma pasta:
#   - wheel Python específico da plataforma (com DLLs + gpurar-native.exe)
#   - pacote ZIP da CLI nativa (gpurar-native + core/cuda DLLs)
#   - pasta/ZIP gpurar-desktop (GUI Tauri v2 + CLI nativa + DLLs)
#   - bundles Tauri NSIS e MSI (npx @tauri-apps/cli)
#   - instalador Inno Setup (tools/gpurar-desktop.iss)
#   - CHANGELOG.md e SHA256SUMS.txt
#   - assinatura Authenticode opcional (tools/assinar_windows.ps1, se env
#     WINDOWS_CERT_PFX_BASE64/WINDOWS_CERT_PASSWORD estiverem definidos)
#
# Uso local:
#   powershell -ExecutionPolicy Bypass -File tools/gerar_release.ps1
#   powershell -ExecutionPolicy Bypass -File tools/gerar_release.ps1 -PularTauri -PularInno
param(
    [string]$Versao = "0.2.0",
    [string]$Tag = "v0.2.0",
    [string]$Saida = "dist\release\v0.2.0",
    [string]$Vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
    [switch]$PularTauri,
    [switch]$PularInno,
    [switch]$BaixarInno,
    [switch]$SemMeta,
    [switch]$ComPortatil
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($Saida)) { $Saida = Join-Path $raiz $Saida }
if (Test-Path $Saida) { Remove-Item $Saida -Recurse -Force }
New-Item -ItemType Directory -Force $Saida | Out-Null
$nat = Join-Path $raiz "native"
$py = Join-Path $raiz ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

Write-Host "== [1/7] núcleos nativos (C++/Rust) =="
if (-not (Test-Path (Join-Path $nat "gpurar_core.dll"))) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_gpurar_core.ps1") -Vcvars $Vcvars
}
if (-not (Test-Path (Join-Path $nat "gpurar-native.exe"))) {
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_cli_rust.ps1") -Vcvars $Vcvars
}
$temCuda = Test-Path (Join-Path $nat "gpurar_cuda.dll")
if (-not $temCuda) { Write-Host "aviso: native\gpurar_cuda.dll ausente (release sairá apenas com motor CPU)" -ForegroundColor Yellow }

Write-Host "== [2/7] wheel Python =="
& $py -m pip wheel --no-build-isolation --no-deps $raiz -w $Saida | Out-Host
if ($LASTEXITCODE -ne 0) { throw "pip wheel falhou ($LASTEXITCODE)" }

Write-Host "== [3/7] CLI nativa (zip) =="
$stage = Join-Path $Saida "_stage_cli"
New-Item -ItemType Directory -Force $stage | Out-Null
foreach ($arq in @("gpurar-native.exe", "gpurar_core.dll", "gpurar_cuda.dll")) {
    $orig = Join-Path $nat $arq
    if (Test-Path $orig) { Copy-Item $orig (Join-Path $stage $arq) -Force }
}
@"
gpu-rar CLI nativa $Versao (Windows x64, sem Python/torch)
==========================================================
gpurar-native.exe compress/decompress/deflate/inflate/zip/unzip --help
Requer: gpurar_core.dll (e gpurar_cuda.dll opcional para --motor cuda) nesta pasta.
"@ | Set-Content -Path (Join-Path $stage "LEIA-ME.txt") -Encoding UTF8
$zipCli = Join-Path $Saida "gpurar-native-$Versao-win-x64.zip"
Compress-Archive -Path (Join-Path $stage "*") -DestinationPath $zipCli -CompressionLevel Optimal
Remove-Item $stage -Recurse -Force

Write-Host "== [4/7] desktop (Tauri v2 + CLI/DLLs) =="
& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "build_desktop.ps1") -Vcvars $Vcvars
$deskDir = Join-Path $raiz "dist\gpurar-desktop"
$zipDesk = Join-Path $Saida "gpurar-desktop-$Versao-win-x64.zip"
Compress-Archive -Path (Join-Path $deskDir "*") -DestinationPath $zipDesk -CompressionLevel Optimal

Write-Host "== [5/7] bundles Tauri (NSIS/MSI) e Inno Setup =="
if (-not $PularTauri) {
    $npx = Get-Command npx -ErrorAction SilentlyContinue
    if ($npx) {
        Push-Location (Join-Path $raiz "desktop")
        try {
            & $npx.Source --yes "@tauri-apps/cli@2.13.1" build --bundles nsis,msi | Out-Host
            $rc = $LASTEXITCODE
        } finally { Pop-Location }
        if ($rc -eq 0) {
            $bdir = Join-Path $raiz "desktop\src-tauri\target\release\bundle"
            foreach ($pat in @("nsis\gpu-rar_${Versao}_x64-setup.exe", "msi\gpu-rar_${Versao}_x64_*.msi")) {
                Get-ChildItem (Join-Path $bdir $pat) -ErrorAction SilentlyContinue |
                    ForEach-Object { Copy-Item $_.FullName (Join-Path $Saida $_.Name) -Force }
            }
        } else {
            Write-Host "aviso: tauri build falhou (rc=$rc) — seguindo sem bundles NSIS/MSI" -ForegroundColor Yellow
        }
    } else {
        Write-Host "aviso: npx não encontrado — seguindo sem bundles NSIS/MSI" -ForegroundColor Yellow
    }
} else { Write-Host "Tauri bundles pulados (-PularTauri)" }
if (-not $PularInno) {
    try {
        $argsInno = @("-ExecutionPolicy","Bypass","-File",(Join-Path $PSScriptRoot "compilar_instalador.ps1"),"-Tipo","desktop")
        if ($BaixarInno) { $argsInno += "-BaixarInno" }
        & powershell @argsInno
        $setup = Join-Path $raiz "dist\gpurar-desktop-setup-$Versao.exe"
        if (Test-Path $setup) { Copy-Item $setup (Join-Path $Saida "gpurar-desktop-setup-$Versao.exe") -Force }
    } catch {
        Write-Host "aviso: instalador Inno Setup não compilado: $($_.Exception.Message)" -ForegroundColor Yellow
    }
} else { Write-Host "Inno Setup pulado (-PularInno)" }

if ($ComPortatil) {
    Write-Host "== portátil Python (-SemDeps) + instalador Inno Setup =="
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "empacotar_windows.ps1") -SemDeps
    if ($LASTEXITCODE -ne 0) { throw "empacotar_windows falhou ($LASTEXITCODE)" }
    $argsPort = @("-ExecutionPolicy","Bypass","-File",(Join-Path $PSScriptRoot "compilar_instalador.ps1"),"-Tipo","portatil")
    if ($BaixarInno) { $argsPort += "-BaixarInno" }
    & powershell @argsPort
    $setupPort = Join-Path $raiz "dist\gpurar-setup-$Versao.exe"
    if (Test-Path $setupPort) {
        Copy-Item $setupPort (Join-Path $Saida "gpurar-setup-$Versao.exe") -Force
    } else {
        Write-Host "aviso: instalador do portátil (gpurar-setup-$Versao.exe) não gerado" -ForegroundColor Yellow
    }
}

Write-Host "== [6/7] assinatura (opcional) =="
if ($env:WINDOWS_CERT_PFX_BASE64 -and $env:WINDOWS_CERT_PASSWORD) {
    $pe = Get-ChildItem $Saida -File | Where-Object { $_.Extension -in ".exe", ".msi" } | ForEach-Object { $_.FullName }
    if ($pe) {
        & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "assinar_windows.ps1") -Arquivos $pe
    }
} else { Write-Host "[assinatura] template ignorado (sem certificado no ambiente)" }

Write-Host "== [7/7] changelog e checksums =="
if (-not $SemMeta) {
    $data = Get-Date -Format "yyyy-MM-dd"
    $prev = $null
    try { $prev = (& git -C $raiz describe --tags --abbrev=0 "$Tag^" 2>$null) } catch {}
    if ($prev) { $log = & git -C $raiz log --pretty=format:"- %s (%h)" "$prev..HEAD" }
    else { $log = & git -C $raiz log --pretty=format:"- %s (%h)" -n 60 }
    $linhas = @("# gpu-rar $Tag", "", "Data: $data", "", "## Mudanças", "")
    $linhas += ($log -split "`r?`n")
    $linhas += @("", "## Artefatos (Windows)", "")
    Get-ChildItem $Saida -File | Sort-Object Name | Where-Object { $_.Name -ne "CHANGELOG.md" -and $_.Name -ne "SHA256SUMS.txt" } |
        ForEach-Object { $linhas += ("- {0} ({1:N2} MB)" -f $_.Name, ($_.Length / 1MB)) }
    $linhas | Set-Content -Path (Join-Path $Saida "CHANGELOG.md") -Encoding UTF8
    $sums = Get-ChildItem $Saida -File | Sort-Object Name | Where-Object { $_.Name -ne "SHA256SUMS.txt" } |
        ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name }
    $sums | Set-Content -Path (Join-Path $Saida "SHA256SUMS.txt") -Encoding ASCII
}
Write-Host ("release Windows pronta em: {0}" -f $Saida)
Get-ChildItem $Saida -File | Sort-Object Name | ForEach-Object { "  {0,-48} {1,10:N2} MB" -f $_.Name, ($_.Length / 1MB) }
