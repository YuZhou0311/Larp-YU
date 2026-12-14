param(
    [switch]$SyncReports, [switch]$TraceQueues, [switch]$QueueHandoff, [switch]$Measure, [switch]$Replay, [switch]$Intro, [switch]$Dred,
    [switch]$Prime, [switch]$PrimeOnly, [switch]$SkipPrime, [switch]$NormalPriority, [switch]$FoliagePair, [switch]$StaticSlots, [switch]$PsoPriority
)
$ErrorActionPreference = 'Stop'
# Normalize SGR sequences even for logs from a color-enabled terminal.
function Get-YuLogText {
    param([string]$Line)
    return ($Line -replace '\x1b\[[0-9;:]*m', '')
}

function Test-YuPreloadComplete {
    param([string]$Path)
    $complete = $false
    foreach ($raw in [IO.File]::ReadLines($Path)) {
        if (!$raw.Contains('preload done, leaving')) { continue }
        $text = Get-YuLogText $raw
        $complete = $text -cmatch 'preload done, leaving\s+.*\bblobs_not_written=0(?=\s|$)'
    }
    return $complete
}

function Test-YuReplayWindow {
    param ([string]$Path, [datetime]$Start, [int]$Delay)
    $first = $Start.ToUniversalTime().AddSeconds(56 + $Delay)
    $last = $Start.ToUniversalTime().AddSeconds(175 + $Delay)
    $inputSeen = $false
    $featureSeen = $false
    $graphSeen = $false
    $lightingSeen = $false
    $sizeSeen = $false
    $nisSeen = $false
    $ended = $false
    $coverage = $first
    # Validate the finite replay log after shutdown. PowerShell 5 keeps
    # ReadLines' iterator open on early return for an invalid run.
    foreach ($raw in [IO.File]::ReadAllLines($Path)) {
        $line = Get-YuLogText $raw
        if ($line.Contains('input script: played on pad slot 0')) { $inputSeen = $true }
        if ($line.Contains('render graph: compiled native passes guides=4 nis=true batches=3')) { $graphSeen = $true }
        if ($line.Contains('shader replaced hash="34fb51b8a0312e82" stage="compute"')) { $lightingSeen = $true }
        if ($line.Contains('render=1920x1080 output=3840x2160')) { $sizeSeen = $true }
        if ($line -match 'NVIDIA Image Scaling.*\bstrength=0\.2000') { $nisSeen = $true }
        if ($line.Contains('title: ending (suspended)')) { $ended = $true }
        if ($line -match 'DLSS SR upscales|falling back to DLSS SR|to="DLSS SR"|DLSS: a call failed') { return $false }
        if ($line.Contains('DLSS: feature made')) {
            if ($line -cnotmatch '^(\S+).*DLSS: feature made render=1920x1088 output=3840x2160 perf_quality=0 preset="F" .*ray_reconstruction=true\b') { return $false }
            if ([DateTimeOffset]::Parse($Matches[1]).UtcDateTime -le $first) { $featureSeen = $true }
            continue
        }
        if ($line -notmatch '^(\S+).*title present intervals \(us\): \[([0-9, ]+)\]') { continue }
        $end = [DateTimeOffset]::Parse($Matches[1]).UtcDateTime
        if ($end -lt $first -or $coverage -ge $last) { continue }
        $us = [int64]0
        foreach ($v in $Matches[2].Split(',')) { $us += [int64]$v }
        # Logging and Present have independent timestamps. Allow 100 ms
        # of logging skew, never a missing batch (normally five seconds).
        if ($end.AddTicks(-10 * $us) -gt $coverage.AddMilliseconds(100)) { return $false }
        $coverage = $end
    }
    return ($inputSeen -and $featureSeen -and $graphSeen -and $lightingSeen -and
        $sizeSeen -and $nisSeen -and $ended -and $coverage -ge $last)
}

$bin = $PSScriptRoot
$here = Split-Path -Parent $bin
$edition = Join-Path $here 'graph'
$exe = Join-Path $edition 'bin\larp.exe'
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }
$title = Join-Path (Get-Content -LiteralPath (Join-Path $here 'game-dir.txt') -TotalCount 1).Trim() 'game_scarlett_master.exe'
if (!(Test-Path -LiteralPath $title -PathType Leaf)) { throw "Title not found at $title" }
if ($SkipPrime -and ($Prime -or $PrimeOnly)) { throw 'Choose only one pipeline preparation mode.' }
# Keep the existing stream budget. This profile never lowers it.
$budget = 'default'
$ini = Join-Path $here 'options.ini'
if (Test-Path -LiteralPath $ini) {
    foreach ($line in Get-Content -LiteralPath $ini) {
        if ($line -match '^\s*stream_budget\s*=\s*([^;#\s]+)') { $budget = $Matches[1] }
    }
}
if ($budget -notmatch '^(default|[1-9][0-9]{0,6})$') { throw "Invalid stream_budget in $ini" }
Get-ChildItem env:LARP_* | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:LARP_CACHE_DIR = 'D:\GTA\CNF\Larp-test\cache'
$env:LARP_DATA_DIR = Join-Path $here 'data'
$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
$env:LARP_DS_TRIGGERS = '1'
$env:LARP_PROMPTS = 'auto'
$env:LARP_RESOLUTION = '3840x2160'
$env:LARP_DISPLAY_MODE = 'borderless'
$env:LARP_BORDERLESS_EXACT = '1'
$env:LARP_UPSCALER = 'dlss'
$env:LARP_UPSCALER_SCALE = 'performance'
$env:LARP_RR = 'on'
$env:LARP_RR_PRESET = 'f'
$env:LARP_REFLEX = 'off'
$env:LARP_REFLEX_SLEEP = 'auto'
$env:LARP_FRAME_GENERATION = 'off'
$env:LARP_FRAME_GENERATOR = 'dlss'
$env:LARP_FRAME_RATE = '60'
$env:LARP_PRESENT_FPS = '38'
$env:LARP_RENDER_GRAPH = '1'
# Creation keys from the road stall and the toll plaza. Keys are hints
# for entries in the local catalog. They contain no compiled shader data.
$known = @(
    '79153f6951be40339dae8f529cd3aaa8'
    '94241a429ad60a5202af3674646a91c6'
    'c0c655eeb77a8d1241754cb88d1acfe0'
)
$hintFile = Join-Path $edition 'logs\slow-pipelines.txt'
$recent = @()
if (Test-Path -LiteralPath $hintFile) {
    $recent = @(Get-Content -LiteralPath $hintFile -TotalCount 32 -ErrorAction SilentlyContinue |
        Where-Object { $_ -cmatch '^[a-f0-9]{32}$' })
}
$env:LARP_PSO_PREFETCH = (@($known + $recent | Select-Object -Unique -First 32) -join ' ')
$env:LARP_STATIC_VIEW_METADATA = '0'
$env:LARP_HIGH_GRAPHICS_QUEUE = '1'
$env:LARP_ASYNC_PRESENT = '1'
$env:LARP_FG_PRESENT_QUEUE = '0'
$env:LARP_SUBRENDER_WORKERS = '7'
$env:LARP_DSTORAGE_WORKERS = '4'
$env:LARP_DSTORAGE_REUSE_MB = '512'
$env:LARP_LIMIT_DRIVER_WORKERS = '1'
$env:LARP_KEEP_RT_INDICES = '1'
$env:LARP_OPT_RECORD_PRIORITY = '1'

# Redirected logs are parsed by this launcher, independent of the caller's console.
$env:NO_COLOR = '1'
$env:LARP_LOG = 'info'
$env:LARP_STALL_S = '3'
if ($StaticSlots) { $env:LARP_STATIC_SLOTS = '1' }
if ($PsoPriority) { $env:LARP_PSO_GUIDE = 'priority' }
if ($FoliagePair) {
    $env:LARP_FOLIAGE_PAIR = '1'
    Write-Host 'Linked foliage trial enabled. Missing or unmatched pairs use original stages.'
}
if ($Dred) { $env:LARP_D3D12_DRED = '1' }
$arguments = @('run', ('"' + $title + '"'), '--execute', '--console', 'series-x')
if ($budget -ne 'default') { $arguments += @('--stream-budget', $budget) }
$arguments += '--'
if (!$Intro) { $arguments += '-skipToIIS' }
$logRoot = Join-Path $edition 'logs'
New-Item -ItemType Directory -Force -Path $env:LARP_CACHE_DIR,$env:LARP_DATA_DIR,$logRoot | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
Write-Host "Series X | 3840x2160 | DLSS Performance | RR F | FG off | cap $env:LARP_PRESENT_FPS | streaming $budget"

# This marker controls a separate launch only. LARP validates the driver,
# adapter and PIX identity of its own cached pipelines independently.
function Get-GraphExecutableHash([string]$Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $file = [System.IO.File]::OpenRead($Path)
        try { return ([BitConverter]::ToString($sha.ComputeHash($file))).Replace('-', '') }
        finally { $file.Dispose() }
    } finally { $sha.Dispose() }
}
$signature = $null
$marker = Join-Path $logRoot $(if ($FoliagePair) { 'paired-warm.txt' } else { 'warm.txt' })
if (!$SkipPrime) {
    for ($pass = 0; $pass -lt 2; $pass++) {
        try {
            $gpus = @(Get-CimInstance -ClassName Win32_VideoController -OperationTimeoutSec 8 |
            Where-Object { $_.AdapterCompatibility -match 'NVIDIA' } |
            ForEach-Object { "$($_.Name) / $($_.DriverVersion)" } | Sort-Object)
            if ($gpus.Count) {
                $programs = @('34fb51b8a0312e82.compute', '64ea0f3428db6a24.pixel', '6539386abadf88c7.pixel')
                $digests = foreach ($program in $programs) {
                    Get-GraphExecutableHash (Join-Path $edition "bin\shader-replace\$program.dxil")
                }
                $signature = "slots=$StaticSlots / priority=$PsoPriority / $exe / $(Get-GraphExecutableHash $exe) / $($digests -join ',') / $($gpus -join ',')"
            }
            if ($signature) { break }
        } catch {
            if ($pass -eq 1) { Write-Warning "Adapter query failed. $($_.Exception.Message)" }
        }
        if ($pass -eq 0) { Start-Sleep -Milliseconds 300 }
    }
    if (!$signature) { Write-Warning 'Driver identity unavailable. Use -Prime to prepare the pipeline cache explicitly.' }
}
$warm = ($signature -and (Test-Path -LiteralPath $marker) -and
    ((Get-Content -LiteralPath $marker -Raw -Encoding UTF8).Trim() -ceq $signature))
$oldDisplay = 0
try {
    if (!('YuPerf.Display' -as [type])) {
        Add-Type -Name Display -Namespace YuPerf -MemberDefinition '[System.Runtime.InteropServices.DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    }
    $oldDisplay = [YuPerf.Display]::SetThreadExecutionState(2147483650)
} catch { Write-Warning "Could not keep the display active. $($_.Exception.Message)" }

try {
    if ($Prime -or $PrimeOnly -or ($signature -and !$warm -and !$Dred)) {
        Write-Host 'Preparing pipelines before play. The first window will close automatically.'
        $prep = Join-Path $logRoot ("warm-" + $stamp)
        New-Item -ItemType Directory -Path $prep | Out-Null
        $original = $env:LARP_DATA_DIR
        Copy-Item -LiteralPath $original -Destination $prep -Recurse
        $env:LARP_DATA_DIR = Join-Path $prep 'data'
        $env:LARP_PRELOAD = 'drawn'
        try {
            $one = Start-Process -FilePath $exe -WorkingDirectory $here -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput "$prep\stdout.log" -RedirectStandardError "$prep\warm.log"
            $null = $one.Handle
            $one.WaitForExit()
            if ($one.ExitCode -ne 0) { throw "Pipeline preparation exited with $($one.ExitCode). See $prep\warm.log" }
            if (!(Test-YuPreloadComplete -Path "$prep\warm.log")) {
                Write-Warning "Preparation did not complete. See $prep\warm.log"
                exit 1
            }
            if ($signature -and !$Dred) { Set-Content -LiteralPath $marker -Value $signature -Encoding UTF8 }
        } finally {
            Remove-Item Env:LARP_PRELOAD -ErrorAction SilentlyContinue
            $env:LARP_DATA_DIR = $original
        }
        if ($PrimeOnly) { exit 0 }
    }
    if ($Measure -or $Replay) { $env:LARP_PRESENT_INTERVALS = '1' }
    $logs = Join-Path $logRoot $stamp
    if ($Replay) { $logs = Join-Path $edition ('runs\' + $stamp) }
    New-Item -ItemType Directory -Path $logs | Out-Null
    if ($Replay) {
        Copy-Item -LiteralPath $env:LARP_DATA_DIR -Destination $logs -Recurse
        $env:LARP_DATA_DIR = Join-Path $logs 'data'
        $env:LARP_INPUT_SCRIPT = Join-Path $here 'motion-performance.txt'
        $env:LARP_TEST_SUSPEND = '1'
        $env:LARP_INPUT_LIVE = Join-Path $logs 'finish.txt'
        $duration = 185000
        if ($Dred) {
            $later = Join-Path $logs 'motion-delayed.txt'
            Get-Content -LiteralPath $env:LARP_INPUT_SCRIPT | ForEach-Object {
                if ($_ -match '^([0-9]+)s (.*)$') { ([int]$Matches[1] + 68).ToString() + 's ' + $Matches[2] }
                else { $_ }
            } | Set-Content -Encoding ascii -LiteralPath $later
            $env:LARP_INPUT_SCRIPT = $later
            $duration += 68000
        }
        $env:LARP_CONTROLS = 'pad'
    } else { $env:LARP_TRAINER = '1' }
    if (!$SyncReports) { $env:LARP_ASYNC_FRAME_LOG = '1' }
    if ($TraceQueues) {
        $env:LARP_FRAME_TRACE = Join-Path $logs 'flow.csv'
        $env:LARP_CARD_TIMES = '1'
        $env:LARP_PRESENT_INTERVALS = '1'
    }
    if ($QueueHandoff) { $env:LARP_QUEUE_HANDOFF = '1' }
    $log = Join-Path $logs 'play.log'
    Write-Host "Run log $log"
    $p = Start-Process -FilePath $exe -WorkingDirectory $here -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput "$logs\stdout.log" -RedirectStandardError $log
    $null = $p.Handle
    $started = $p.StartTime
    $started.ToUniversalTime().ToString('o') | Set-Content -Encoding ascii -LiteralPath "$logs\start.txt"
    if (!$NormalPriority) {
        # Give preload and its background-worker placement time to finish.
        while (!$p.WaitForExit(700) -and (Get-Date) -lt $started.AddSeconds(120)) {
            if (Select-String -LiteralPath $log -SimpleMatch 'every queued one is made' -Quiet) {
                try { $p.PriorityClass = 'AboveNormal' } catch { Write-Warning $_.Exception.Message }
                break
            }
        }
    }
    if (!$p.HasExited) { Write-Host "Game process priority $($p.PriorityClass)" }
    if ($Replay) {
        $left = [Math]::Max(0, [int]($duration - ((Get-Date) - $started).TotalMilliseconds))
        if (!$p.WaitForExit($left)) {
            [IO.File]::WriteAllText($env:LARP_INPUT_LIVE, "# suspend-test" + [char]10 + "# end" + [char]10)
            if (!$p.WaitForExit(30000)) {
                Write-Warning 'Replay did not acknowledge suspend. Waiting for player shutdown.'
            }
        }
    }
    $p.WaitForExit()
    $rc = $p.ExitCode
    # The on-disk blob cache remains scoped by the renderer. Keep only
    # the most recent creation keys for priority on the next normal boot.
    if ($rc -eq 0) {
        try {
            $slow = @(foreach ($line in [IO.File]::ReadLines($log)) {
                if ($line -match 'pipeline: (?:slow worker in play|a draw or dispatch waited for its pipeline in play).*?\bpso=([a-f0-9]{32})\b') {
                    $Matches[1]
                }
            })
            if ($slow.Count) {
                [Array]::Reverse($slow)
                $slow + $recent | Select-Object -Unique -First 32 | Set-Content -LiteralPath $hintFile -Encoding ascii
            }
        } catch {
            Write-Warning "Cannot retain pipeline priority hints. $($_.Exception.Message)"
        }
    }
    if ($Replay -and $rc -eq 0) {
        $delay = 0
        if ($Dred) { $delay = 68 }
        if (!(Test-YuReplayWindow -Path $log -Start $started -Delay $delay)) {
            Write-Warning 'Replay invalid. Check input, 4K RR F, graph, GI, NIS, Present intervals and shutdown. Results excluded.'
            $rc = 2
        } else {
            Write-Host 'Replay verified. Graph, GI, 4K DLSS Performance RR F and Present intervals confirmed.'
        }
    }
} finally {
    if ($oldDisplay -ne 0) { $null = [YuPerf.Display]::SetThreadExecutionState($oldDisplay) }
}
Write-Host "Exit $rc"
exit $rc
