<#
.SYNOPSIS
Works slowly through the queue of models to compare, a little at a time.

.DESCRIPTION
One run looks for a few new uploads, then sets several workers going at once. Each
worker takes its own share of the queue and keeps its own record, because a record is a
chain of seals and two writers at once would break it.

Everything it writes stays under this repository. Nothing is downloaded: both sides of
each comparison are read a sample at a time, so a run costs tens of megabytes a pair.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File research\roll.ps1 -Workers 3 -Budget 6
#>
[CmdletBinding()]
param(
    # How many workers run at once. Each comparison is mostly waiting on the network, so
    # rather more of these than there are cores is the right shape. 0 picks from the cores.
    [int]$Workers = 0,
    # Most comparisons each worker makes in one run.
    [int]$Budget = 6,
    # How many new uploads to look for before the workers start.
    [int]$Discover = 6,
    # The program that compares weights.
    [string]$Tool,
    # Where the queue, the records and the log are kept.
    [string]$Evidence
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if ($Workers -le 0) {
    $cores = [Environment]::ProcessorCount
    # Comparisons block on the library far more than they work, so this sits above the
    # core count on purpose; it is held down to keep the machine usable meanwhile.
    $Workers = [Math]::Max(2, [Math]::Min(8, [int]($cores / 2)))
}
if (-not $Tool) { $Tool = Join-Path $repo 'dist-local\synapse-local.exe' }
if (-not $Evidence) { $Evidence = Join-Path $repo 'evidence' }
$crawl = Join-Path $PSScriptRoot 'crawl.py'
$queue = Join-Path $Evidence 'queue.jsonl'
$log = Join-Path $Evidence 'roll.log'

New-Item -ItemType Directory -Force -Path $Evidence | Out-Null

function Write-Note($text) {
    $line = "{0}  {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
    Add-Content -Path $log -Value $line -Encoding utf8
    Write-Output $line
}

if (-not (Test-Path $Tool)) {
    Write-Note "no program at $Tool; nothing done"
    exit 1
}

$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) {
    Write-Note 'no python on the path; nothing done'
    exit 1
}

Write-Note "run starting: $Workers workers, $Budget each, looking for $Discover new"

# Look for new pairs first, so the workers have something to share out.
if ($Discover -gt 0) {
    try {
        $found = & $python -I $crawl --tool $Tool --record (Join-Path $Evidence 'crawl-0.jsonl') `
            --queue $queue --discover $Discover --pause 4
        Write-Note ("discovery: " + ($found -join '; '))
    } catch {
        Write-Note "discovery did not finish: $($_.Exception.Message)"
    }
}

# Then set the workers going, each on its own share and its own record.
$running = @()
for ($at = 0; $at -lt $Workers; $at++) {
    $record = Join-Path $Evidence ("crawl-{0}.jsonl" -f $at)
    $arguments = @(
        '-I', $crawl, '--tool', $Tool, '--record', $record, '--queue', $queue,
        '--worker', $at, '--workers', $Workers, '--budget', $Budget, '--pause', '4'
    )
    $out = Join-Path $Evidence ("worker-{0}.out" -f $at)
    $running += Start-Process -FilePath $python -ArgumentList $arguments `
        -RedirectStandardOutput $out -RedirectStandardError ($out + '.err') `
        -NoNewWindow -PassThru
}

# An hour is far longer than a run should need; it is here so a stuck worker cannot
# keep the next run from starting.
if ($running.Count -gt 0) {
    Wait-Process -Id ($running | ForEach-Object { $_.Id }) -Timeout 3600 -ErrorAction SilentlyContinue
}
foreach ($one in $running) {
    if (-not $one.HasExited) {
        Write-Note "worker $($one.Id) was still going after an hour; stopping it"
        Stop-Process -Id $one.Id -Force -ErrorAction SilentlyContinue
    }
}

$held = 0
Get-ChildItem -Path $Evidence -Filter 'crawl-*.jsonl' -ErrorAction SilentlyContinue | ForEach-Object {
    $lines = (Get-Content $_.FullName | Measure-Object -Line).Lines
    $held += $lines
    $sealed = & $Tool sealed $_.FullName
    Write-Note ("  {0}: {1} records; {2}" -f $_.Name, $lines, ($sealed -join '; '))
}
Write-Note "run done: $held records in all"
