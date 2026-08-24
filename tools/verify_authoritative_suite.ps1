[CmdletBinding()]
param(
    [string]$EnginePath = "",
    [string]$ModelPath = "",
    [int]$Windows = 3600,
    [int]$TokensPerWorkload = 450,
    [int]$Context = 2048,
    [int]$Threads = 8,
    [int]$CacheMb = 1500,
    [int]$Ubatch = 128,
    [ValidateRange(1, 8)]
    [int]$IoThreads = 4,
    [int]$GpuLayers = 0,
    [ValidateSet("mmap", "warm", "anon")]
    [string]$DenseWeights = "anon",
    [string]$OutputDirectory = "results\real_runs",
    [switch]$Diagnostics
)

$ErrorActionPreference = "Stop"
if ($Windows -lt 8 -or $Windows % 8 -ne 0) {
    throw "Windows must be divisible by 8 and at least 8."
}
if ($TokensPerWorkload -lt [int]($Windows / 8)) {
    throw "TokensPerWorkload must cover at least one event per requested window."
}

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$output = Join-Path $root $OutputDirectory
New-Item -ItemType Directory -Path $output -Force | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$combinedEvents = Join-Path $output "authoritative-$stamp.events.jsonl"
$eventWriter = [System.IO.StreamWriter]::new($combinedEvents, $false, [System.Text.Encoding]::UTF8)
$workloads = @("chat", "prose", "code", "math", "json", "tool_call", "long_context", "random_topic")

try {
    foreach ($workload in $workloads) {
        $started = Get-Date
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "run_authoritative_benchmark.ps1") `
            -EnginePath $EnginePath -ModelPath $ModelPath -Workload $workload `
            -Tokens $TokensPerWorkload -Context $Context -Threads $Threads `
            -CacheMb $CacheMb -Ubatch $Ubatch -IoThreads $IoThreads -GpuLayers $GpuLayers `
            -DenseWeights $DenseWeights `
            -OutputDirectory $OutputDirectory `
            -Diagnostics:$Diagnostics
        if ($LASTEXITCODE -ne 0) {
            throw "Workload '$workload' failed with exit code $LASTEXITCODE."
        }

        $eventFile = Get-ChildItem $output -Filter "$workload-*.events.jsonl" |
            Where-Object LastWriteTime -ge $started |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($null -eq $eventFile) {
            throw "Workload '$workload' completed without an event file."
        }
        foreach ($line in [System.IO.File]::ReadLines($eventFile.FullName)) {
            $eventWriter.WriteLine($line)
        }
    }
}
finally {
    $eventWriter.Dispose()
}

Push-Location $root
try {
    python tools/verify_40tps.py --mode events --windows $Windows `
        --events-path $combinedEvents `
        --output results/VERIFIED_BENCHMARK_RESULTS.json `
        --report docs/VERIFIED_STABILITY_REPORT.md `
        --hardware-path results/hardware/ssd.json --fail-on-gate
}
finally {
    Pop-Location
}
