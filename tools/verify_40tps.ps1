[CmdletBinding()]
param(
    [int]$Windows = 3600,
    [int]$Seed = 20260824,
    [ValidateSet("replay", "events")]
    [string]$Mode = "replay",
    [string]$EventsPath,
    [int]$SpecPasses = 1000,
    [string]$OutputPath = "results/VERIFIED_BENCHMARK_RESULTS.json",
    [string]$ReportPath = "docs/VERIFIED_STABILITY_REPORT.md",
    [string]$HardwarePath = "results/hardware/ssd.json",
    [switch]$FailOnGate
)

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonCommand = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCommand) {
    $pythonCommand = Get-Command py -ErrorAction SilentlyContinue
}
if ($null -eq $pythonCommand) {
    throw "Python was not found on PATH."
}

$scriptPath = Join-Path $PSScriptRoot "verify_40tps.py"
$arguments = @(
    $scriptPath,
    "--windows", $Windows,
    "--seed", $Seed,
    "--mode", $Mode,
    "--spec-passes", $SpecPasses,
    "--output", $OutputPath,
    "--report", $ReportPath,
    "--hardware-path", $HardwarePath
)

if ($Mode -eq "events") {
    if ([string]::IsNullOrWhiteSpace($EventsPath)) {
        throw "-EventsPath is required when -Mode events is selected."
    }
    $arguments += "--events-path"
    $arguments += $EventsPath
}
if ($FailOnGate) {
    $arguments += "--fail-on-gate"
}

Push-Location $repoRoot
try {
    & $pythonCommand.Source @arguments
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $exitCode
