# Valida o pipeline de assinatura Authenticode (tools/assinar_windows.ps1) de
# ponta a ponta usando um certificado self-signed TEMPORARIO (CurrentUser\My),
# sem precisar de certificado de CA real nem secrets. Não altera a raiz de
# certificados confiáveis (evita qualquer prompt do Windows); verifica que o
# arquivo ficou assinado e que o SignerCertificate é o certificado de teste.
# Uso: powershell -ExecutionPolicy Bypass -File tools\testar_assinatura.ps1
param(
    [string]$Arquivo = "",
    [string]$Senha = "gpurar-teste-local"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
$tmp = Join-Path $env:TEMP ("gpurar_sign_test_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $tmp | Out-Null
$cert = $null
$oldB64 = $env:WINDOWS_CERT_PFX_BASE64
$oldPwd = $env:WINDOWS_CERT_PASSWORD
try {
    if (-not $Arquivo) {
        $cand = Join-Path $raiz "dist\gpurar-desktop\gpurar-desktop.exe"
        if (-not (Test-Path $cand)) { $cand = Join-Path $raiz "native\gpurar-native.exe" }
        if (-not (Test-Path $cand)) { throw "nenhum executável para assinar; rode tools/build_desktop.ps1" }
        $Arquivo = Join-Path $tmp "alvo_assinado.exe"
        Copy-Item $cand $Arquivo -Force
    } else {
        $Arquivo = (Resolve-Path $Arquivo).Path
    }
    Write-Host "[1/4] gerando certificado self-signed temporário (CurrentUser\My)..."
    $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=gpu-rar teste local" `
        -CertStoreLocation Cert:\CurrentUser\My -KeyExportPolicy Exportable `
        -NotAfter (Get-Date).AddDays(2) -KeyLength 2048
    $pwd = ConvertTo-SecureString $Senha -AsPlainText -Force
    $pfx = Join-Path $tmp "teste.pfx"
    Export-PfxCertificate -Cert $cert -FilePath $pfx -Password $pwd -Force | Out-Null
    $env:WINDOWS_CERT_PFX_BASE64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($pfx))
    $env:WINDOWS_CERT_PASSWORD = $Senha

    Write-Host "[2/4] assinando cópia de teste com tools/assinar_windows.ps1..."
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "assinar_windows.ps1") -Arquivos $Arquivo
    if ($LASTEXITCODE -ne 0) { throw "assinar_windows.ps1 falhou ($LASTEXITCODE)" }

    Write-Host "[3/4] verificando Authenticode..."
    $sig = Get-AuthenticodeSignature -FilePath $Arquivo
    if (-not $sig.SignerCertificate) { throw "arquivo não ficou assinado" }
    if ($sig.SignerCertificate.Subject -notmatch "gpu-rar") {
        throw "signer inesperado: $($sig.SignerCertificate.Subject)"
    }
    if ($sig.Status -eq "NotSigned") { throw "Status NotSigned" }
    if ($sig.SignerCertificate.Thumbprint -ne $cert.Thumbprint) {
        throw "thumbprint do signer difere do certificado de teste"
    }
    Write-Host "[4/4] assinatura ok: $Arquivo"
    Write-Host ("  Subject={0}" -f $sig.SignerCertificate.Subject)
    Write-Host ("  Thumbprint={0}" -f $sig.SignerCertificate.Thumbprint)
    Write-Host ("  Status={0} (self-signed: fora da raiz confiável; esperado UnknownError/NotTrusted)" -f $sig.Status)
} finally {
    if ($null -eq $oldB64) { Remove-Item Env:WINDOWS_CERT_PFX_BASE64 -ErrorAction SilentlyContinue }
    else { $env:WINDOWS_CERT_PFX_BASE64 = $oldB64 }
    if ($null -eq $oldPwd) { Remove-Item Env:WINDOWS_CERT_PASSWORD -ErrorAction SilentlyContinue }
    else { $env:WINDOWS_CERT_PASSWORD = $oldPwd }
    if ($cert) {
        Remove-Item ("Cert:\CurrentUser\My\" + $cert.Thumbprint) -Force -ErrorAction SilentlyContinue
    }
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
