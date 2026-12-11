$ErrorActionPreference = 'Stop'

$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Set up the Python virtual environment using the README, then run this script again.'
}

$wifiAdapters = [System.Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces() |
    Where-Object { $_.OperationalStatus -eq 'Up' -and $_.NetworkInterfaceType -eq 'Wireless80211' }

$wifiAddress = $null
foreach ($adapter in $wifiAdapters) {
    $addresses = $adapter.GetIPProperties().UnicastAddresses.Address
    $wifiAddress = $addresses |
        Where-Object { $_.AddressFamily -eq 'InterNetwork' -and $_.IPAddressToString -match '^(10\.|172\.(1[6-9]|2[0-9]|3[01])\.|192\.168\.)' } |
        Select-Object -First 1
    if ($wifiAddress) {
        break
    }
}

if (-not $wifiAddress) {
    throw 'No private Wi-Fi IPv4 address was found. Connect the laptop to Wi-Fi and run this script again.'
}

Write-Host 'For the campus demo, connect the laptop and the lecturer''s phone to UL Guest.'
Write-Host 'On the phone, enter the URL on the "Running on" line below.'

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -m flask --app app run --host $wifiAddress.IPAddressToString --port 5000 --no-debug --no-debugger --no-reload
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
