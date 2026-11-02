<#
.SYNOPSIS
Runs all tests (including integration and vendor tests) with pytest and reports the results,
including tests skipped because vendor DLLs/SDKs are unavailable.
.PARAMETER UnitOnly
Skip integration and vendor tests (same as CI's unit job).
.PARAMETER PytestArgs
Extra arguments passed to pytest.
.EXAMPLE
.\run_tests.ps1
.\run_tests.ps1 -UnitOnly
.\run_tests.ps1 -k factory
#>
[CmdletBinding()]
param(
    [switch]$UnitOnly,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PytestArgs
)

Set-Location $PSScriptRoot

# -rs lists skip reasons; a unique basetemp avoids failures when the shared pytest-of-<user> dir is inaccessible.
$baseTemp = Join-Path ([IO.Path]::GetTempPath()) ("unidec-pytest-" + [guid]::NewGuid().ToString("N"))
$args = @("-m", "pytest", "-ra", "-rs", "--basetemp", $baseTemp)
if ($UnitOnly) { $args += @("-m", "not integration and not vendor") }
if ($PytestArgs) { $args += $PytestArgs }

Write-Host "Running: python $($args -join ' ')" -ForegroundColor Cyan
$sw = [Diagnostics.Stopwatch]::StartNew()
$output = & python @args 2>&1 | ForEach-Object { "$_" }
$code = $LASTEXITCODE
$sw.Stop()
$output | ForEach-Object { Write-Host $_ }

$skipped = @($output | Where-Object { $_ -match '^SKIPPED \[' })
Write-Host ""
Write-Host "==== Skipped tests (vendor DLLs / SDKs unavailable) ====" -ForegroundColor Yellow
if ($skipped.Count -eq 0) {
    Write-Host "None"
} else {
    $skipped | ForEach-Object { Write-Host $_ -ForegroundColor Yellow }
}

Write-Host ""
$summary = $output | Where-Object { $_ -match '^=+ .*(passed|failed|skipped|error).* in [\d.]+s' } | Select-Object -Last 1
if ($summary) { Write-Host ($summary -replace '^=+\s*|\s*=+$', '') }
if ($code -eq 0) {
    Write-Host "RESULT: PASSED ($($skipped.Count) skipped)" -ForegroundColor Green
} else {
    Write-Host "RESULT: FAILED (pytest exit code $code, $($skipped.Count) skipped)" -ForegroundColor Red
}
Write-Host ("Elapsed: {0:N1}s" -f $sw.Elapsed.TotalSeconds)

Remove-Item $baseTemp -Recurse -Force -ErrorAction SilentlyContinue
exit $code
