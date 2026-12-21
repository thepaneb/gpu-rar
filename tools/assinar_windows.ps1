# Template de assinatura de código Windows (Authenticode) para os artefatos
# da release. Só assina se o certificado estiver configurado via ambiente:
#   WINDOWS_CERT_PFX_BASE64  = .pfx em base64
#   WINDOWS_CERT_PASSWORD    = senha do .pfx
# Sem certificado, não faz nada (saída 0) — releases sem assinatura continuam.
param(
    [string[]]$Arquivos = @(),
    [string]$PfxBase64 = $env:WINDOWS_CERT_PFX_BASE64,
    [string]$Senha = $env:WINDOWS_CERT_PASSWORD,
    [string]$Timestamp = "http://timestamp.digicert.com"
)
$ErrorActionPreference = "Stop"
if (-not $PfxBase64 -or -not $Senha) {
    Write-Host "[assinatura] certificado Windows não configurado (template ignorado)"
    exit 0
}
if (-not $Arquivos -or $Arquivos.Count -eq 0) { Write-Host "[assinatura] nenhum arquivo informado"; exit 0 }

function Achar-SignTool {
    $cmd = Get-Command signtool -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $kits = @("${env:ProgramFiles(x86)}\Windows Kits\10\bin", "${env:ProgramFiles}\Windows Kits\10\bin")
    foreach ($k in $kits) {
        if (Test-Path $k) {
            $exe = Get-ChildItem $k -Recurse -Filter signtool.exe -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -match '\\x64\\signtool\.exe$' } |
                Sort-Object FullName -Descending | Select-Object -First 1
            if ($exe) { return $exe.FullName }
        }
    }
    return $null
}
$signtool = Achar-SignTool
if (-not $signtool) { throw "signtool.exe não encontrado (instale o Windows SDK)" }

$pfx = Join-Path $env:TEMP ("gpurar_sign_{0}.pfx" -f [guid]::NewGuid().ToString("N"))
[IO.File]::WriteAllBytes($pfx, [Convert]::FromBase64String($PfxBase64))
$senhaSegura = ConvertTo-SecureString $Senha -AsPlainText -Force
$cert = Import-PfxCertificate -FilePath $pfx -CertStoreLocation Cert:\CurrentUser\My -Password $senhaSegura
try {
    foreach ($f in $Arquivos) {
        if (-not (Test-Path $f)) { continue }
        Write-Host "[assinatura] $signtool sign $f"
        & $signtool sign /sha1 $cert.Thumbprint /fd SHA256 /tr $Timestamp /td SHA256 $f
        if ($LASTEXITCODE -ne 0) { throw "signtool falhou em $f ($LASTEXITCODE)" }
    }
} finally {
    Remove-Item $pfx -Force -ErrorAction SilentlyContinue
    Remove-Item ("Cert:\CurrentUser\My\" + $cert.Thumbprint) -Force -ErrorAction SilentlyContinue
}
