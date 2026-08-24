[CmdletBinding()]
param(
    [string]$EnginePath = "",
    [string]$ModelPath = "",
    [ValidateSet("chat", "prose", "code", "math", "json", "tool_call", "long_context", "random_topic")]
    [string]$Workload = "chat",
    [int]$Tokens = 512,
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

if ([string]::IsNullOrWhiteSpace($EnginePath)) {
    $engineCandidates = @(
        "C:\Users\zacha\BigMoeOnEdge\build-hip\bin\bmoe-cli.exe",
        "C:\Users\zacha\BigMoeOnEdge\build\cli\bmoe-cli.exe"
    )
    $EnginePath = $engineCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($EnginePath)) {
        throw "No BMOE HIP or regular engine binary was found. Pass -EnginePath explicitly."
    }
}

if (-not (Test-Path -LiteralPath $EnginePath -PathType Leaf)) {
    throw "Engine not found: $EnginePath"
}
if ([string]::IsNullOrWhiteSpace($ModelPath)) {
    $modelCandidates = @(
        "D:\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf",
        "C:\Users\zacha\repos\Dreamflash\models\DeepSeek-V4-Flash-REAP-IQ2XXS-w2Q2K-AProjQ8-OutQ8-chat-v2.gguf"
    )
    $ModelPath = $modelCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        throw "The authoritative REAP GGUF was not found. Pass -ModelPath explicitly."
    }
}
if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
    throw "Model not found: $ModelPath"
}
if ($Tokens -lt 1 -or $Context -lt 1 -or $Threads -lt 1 -or $CacheMb -lt 0 -or $GpuLayers -lt 0) {
    throw "Tokens, Context, Threads, and GpuLayers must be positive where applicable; CacheMb may be zero."
}
$effectiveUbatch = [Math]::Min($Ubatch, $Context)

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$output = Join-Path $root $OutputDirectory
New-Item -ItemType Directory -Path $output -Force | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$prefix = Join-Path $output "$Workload-$stamp"
$stdoutPath = "$prefix.stdout.log"
$stderrPath = "$prefix.stderr.log"
$csvPath = "$prefix.metrics.csv"
$eventsPath = "$prefix.events.jsonl"
$ioTracePath = "$prefix.io.csv"
$prompt = switch ($Workload) {
    "chat" { "Explain why a cache can improve response time, then ask one concise follow-up question." }
    "prose" { "Write an original scene in which a lighthouse keeper hears a second ocean inside the fog." }
    "code" { "Implement a bounded LRU cache in Python and C++, then add a regression test for eviction order." }
    "math" { "Solve a constrained optimization problem step by step and check the result independently." }
    "json" { "Return a validated JSON object matching a nested schema with explicit null and enum handling." }
    "tool_call" { "Inspect a repository, select the safest command, execute it, and summarize the result as an action trace." }
    "long_context" { "Continue a 100K-token technical manuscript while preserving entities, notation, and unresolved references." }
    "random_topic" { "Explain an unpredictable sequence of unrelated topics without collapsing the requested factual structure." }
}
$quotedPrompt = '"' + $prompt.Replace('"', '\"') + '"'

# This is deliberately target-only. No draft, MTP, n-gram, expert-drop, or
# n-expert-used override is permitted in the authoritative baseline command.
$engineArgs = @(
    "-m", $ModelPath,
    "-p", $quotedPrompt,
    "-n", $Tokens,
    "-c", $Context,
    "-t", $Threads,
    "--ubatch", $effectiveUbatch,
    "--moe-stream",
    "--cache-mb", $CacheMb,
    "--io-threads", $IoThreads,
    "--dense-weights", $DenseWeights,
    "--no-think",
    "--temp", "0",
    "--seed", "1",
    "--progress",
    "--csv", $csvPath
)
if ($GpuLayers -gt 0) {
    $engineArgs += @("--n-gpu-layers", $GpuLayers)
}
if ($Diagnostics) {
    $engineArgs += @("--io-trace", $ioTracePath)
}

Push-Location $root
$previousPath = $env:PATH
$engineDirectory = Split-Path -Parent (Resolve-Path -LiteralPath $EnginePath)
$rocmDirectory = "C:\Program Files\AMD\ROCm\7.1\bin"
if (Test-Path -LiteralPath $rocmDirectory -PathType Container) {
    $env:PATH = "$rocmDirectory;$engineDirectory;$previousPath"
} else {
    $env:PATH = "$engineDirectory;$previousPath"
}
try {
    $process = Start-Process -FilePath $EnginePath -ArgumentList $engineArgs -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru -Wait
    if ($process.ExitCode -ne 0) {
        throw "Authoritative engine exited with code $($process.ExitCode). See $stderrPath"
    }
    python tools/authoritative_events.py --progress $stdoutPath --workload $Workload --output $eventsPath
    Write-Output "target-only run produced $eventsPath"
    Write-Output "stdout: $stdoutPath"
    Write-Output "metrics: $csvPath"
    if ($Diagnostics) { Write-Output "io trace: $ioTracePath" }
}
finally {
    $env:PATH = $previousPath
    Pop-Location
}
