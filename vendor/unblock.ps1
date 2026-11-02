# Removes the Windows "downloaded from the internet" mark from vendor DLLs so .NET can load them.
# Usage: .\vendor\unblock.ps1
Get-ChildItem -Path $PSScriptRoot -Recurse -File | Unblock-File
Write-Host "Unblocked files under $PSScriptRoot"
