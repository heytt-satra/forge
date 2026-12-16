$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (!(Test-Path -LiteralPath 'build/gateway') -or !(Test-Path -LiteralPath 'build/forge') -or !(Test-Path -LiteralPath 'dashboard/dist/index.html')) {
    throw 'Build the Linux artifacts first using make gateway and npm ci followed by npm run build in dashboard.'
}
Write-Host 'Forge runs at http://127.0.0.1:8787. Press Ctrl+C to stop this process.'
wsl.exe -d Ubuntu -e ./build/gateway
exit $LASTEXITCODE
