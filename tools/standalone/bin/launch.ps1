# Both console modes share the same copy of the game settings, saves and cache.
param([switch]$SeriesS, [switch]$Intro, [switch]$NativeCompute, [switch]$AdaptiveMips, [switch]$Performance4K)
if ($Performance4K -and $SeriesS) { throw "The 4K performance profile requires Series X." }
$ErrorActionPreference = 'Stop'
$bin = $PSScriptRoot
$here = Split-Path -Parent $bin
$exe = Join-Path $bin 'larp.exe'
$console = if ($SeriesS) { 'series-s' } else { 'series-x' }
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing $exe" }
$gameFile = Join-Path $here 'game-dir.txt'
$gameDir = ''
if (Test-Path -LiteralPath $gameFile -PathType Leaf) {
    $gameDir = ([string](Get-Content -LiteralPath $gameFile -Encoding UTF8 -TotalCount 1)).Trim().Trim('"')
}
if (!$gameDir -or !(Test-Path -LiteralPath ([IO.Path]::Combine($gameDir, 'game_scarlett_master.exe')) -PathType Leaf -ErrorAction SilentlyContinue)) {
    $gameDir = ([string](Read-Host 'Game folder containing game_scarlett_master.exe')).Trim().Trim('"')
    if (!$gameDir) { throw 'No game folder selected.' }
    if (!(Test-Path -LiteralPath ([IO.Path]::Combine($gameDir, 'game_scarlett_master.exe')) -PathType Leaf)) {
        throw 'Game executable not found. Check the folder and start again.'
    }
    $gameDir = (Resolve-Path -LiteralPath $gameDir).ProviderPath
    Set-Content -LiteralPath $gameFile -Encoding UTF8 -Value $gameDir
}
$title = Join-Path $gameDir 'game_scarlett_master.exe'

# An old options.ini may contain frame_rate. F10 owns this value now.
$budget = 'default'
$ini = Join-Path $here 'options.ini'
if (Test-Path -LiteralPath $ini) {
    foreach ($line in Get-Content -LiteralPath $ini) {
        if ($line -match '^\s*stream_budget\s*=\s*([^;#\s]+)\s*(?:[;#].*)?$') {
            $budget = $Matches[1]
        }
    }
}
if ($budget -notmatch '^(default|[1-9][0-9]{0,6})$') { throw "Invalid stream_budget in $ini" }

# A setting with an environment override is read-only in the menu. Keep
# graphics and input choices in the user's files, including the RR switch.
$originalPriority = $env:LARP_SUBMIT_PRIORITY -eq '0'
$originalMips = $env:LARP_ASYNC_MIP_UPLOADS -eq '0'
$keepLimit = ([string]$env:LARP_KEPT_MIPS_MB).Trim()
Get-ChildItem Env:LARP_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
$env:LARP_CACHE_DIR = Join-Path $here 'cache'
$env:LARP_DATA_DIR = Join-Path $here 'data'
$env:LARP_DLSS_PATH = Join-Path $bin 'dlss'
$env:LARP_FSR_PATH = Join-Path $bin 'fsr'
# The P5 in USB HID mode exposes a joystick with no built-in SDL gamepad
# mapping. Keep the native XInput / PlayStation path for other devices.
$padDir = Join-Path $bin 'p5'
if (Test-Path -LiteralPath (Join-Path $padDir 'SDL3.dll') -PathType Leaf) {
    $p5 = $null
    try {
        $p5 = Get-CimInstance -ClassName Win32_PnPEntity -OperationTimeoutSec 3 -Filter "PNPClass='HIDClass' AND DeviceID LIKE '%VID_36E6&PID_3005%'" |
            Where-Object { $_.Present -and $_.DeviceID -like 'HID\VID_36E6&PID_3005\*' } |
            Select-Object -First 1
    } catch { Write-Warning "Could not query USB gamepads. $($_.Exception.Message)" }
    if ($p5) {
        $env:LARP_SDL_PATH = $padDir
        $mapping = '0300b03ee63600000530000000000000,Gamepad P5,a:b0,b:b1,x:b3,y:b4,back:b10,guide:b12,start:b11,leftstick:b13,rightstick:b14,leftshoulder:b6,rightshoulder:b7,dpup:h0.1,dpright:h0.2,dpdown:h0.4,dpleft:h0.8,leftx:a0,lefty:a1,rightx:a3,righty:a4,lefttrigger:b8,righttrigger:b9,platform:Windows,'
        $env:SDL_GAMECONTROLLERCONFIG = ($mapping + [char]10 + $env:SDL_GAMECONTROLLERCONFIG).TrimEnd()
        Write-Host 'Gamepad P5 | SDL'
    }
}

$env:LARP_TRAINER = '1'
$env:LARP_BORDERLESS_EXACT = '1'
$env:LARP_RENDER_GRAPH = '1'
$env:LARP_STATIC_VIEW_METADATA = '0'
$env:LARP_HIGH_GRAPHICS_QUEUE = '1'
# Async presentation needs a period. Use the maximum base rate in the
# menu so all three in-game caps work. Generated frames bypass this limit.
$env:LARP_ASYNC_PRESENT = '1'
$env:LARP_PRESENT_FPS = '60'
$env:LARP_FG_PRESENT_QUEUE = '0'
$env:LARP_SUBRENDER_WORKERS = '7'
if ($Performance4K) {
    # Session-only overrides. Leave saved settings and streaming budgets alone.
    $NativeCompute = $true
    $AdaptiveMips = $true
    $env:LARP_RESOLUTION = '3840x2160'
    $env:LARP_DISPLAY_MODE = 'borderless'
    $env:LARP_FRAME_RATE = '60'
    $env:LARP_UPSCALER = 'dlss'
    $env:LARP_UPSCALER_SCALE = 'performance'
    $env:LARP_RR = 'on'
    $env:LARP_RR_PRESET = 'f'
    $env:LARP_FRAME_GENERATION = 'off'
    $env:LARP_FRAME_GENERATOR = 'dlss'
    $env:LARP_DSTORAGE_CACHE_GB = '10'
    $env:LARP_QUAD_VARIANT_WAIT = '1'
    Write-Host 'Series X | 3840x2160 | DLSS Performance | RR F | Frame Generation Off'
}
if ($NativeCompute) {
    # With more than five workers the title cannot keep its async contexts.
    $env:LARP_SUBRENDER_WORKERS = '5'
    $env:LARP_NATIVE_COMPUTE = '1'
    # Only unpublished destinations and immutable sources can overlap.
    if (!$originalMips) {
        $env:LARP_ASYNC_MIP_UPLOADS = '1'
        # Extra inactive textures use local memory. An explicit cap wins.
        if ($AdaptiveMips) {
            if ($keepLimit -match '^[0-9]+$') { $env:LARP_KEPT_MIPS_MB = $keepLimit }
            else { $env:LARP_ADAPTIVE_MIPS = '1' }
        }
    }
}
$env:LARP_DSTORAGE_WORKERS = '4'
$env:LARP_DSTORAGE_REUSE_MB = '512'
$env:LARP_LIMIT_DRIVER_WORKERS = '1'
$env:LARP_KEEP_RT_INDICES = '1'
$env:LARP_OPT_RECORD_PRIORITY = '1'
# Keep the FIFO consumer at the same priority as the recording workers.
# Set LARP_SUBMIT_PRIORITY=0 before launching to retain the original priority.
if (!$originalPriority) { $env:LARP_SUBMIT_PRIORITY = '1' }
$env:LARP_ASYNC_FRAME_LOG = '1'
$env:LARP_LOG = 'info'
$env:NO_COLOR = '1'

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force -Path $env:LARP_CACHE_DIR,$env:LARP_DATA_DIR,$logs | Out-Null
$log = Join-Path $logs 'play.log'
$output = Join-Path $logs 'stdout.log'
$hintFile = Join-Path $logs 'slow-pipelines.txt'
$known = @(
    '79153f6951be40339dae8f529cd3aaa8'
    '94241a429ad60a5202af3674646a91c6'
    'c0c655eeb77a8d1241754cb88d1acfe0'
)
$recent = @()
if (Test-Path -LiteralPath $hintFile) {
    $recent = @(Get-Content -LiteralPath $hintFile -TotalCount 32 -ErrorAction SilentlyContinue |
        Where-Object { $_ -cmatch '^[a-f0-9]{32}$' })
}
$env:LARP_PSO_PREFETCH = (@($known + $recent | Select-Object -Unique -First 32) -join ' ')

$arguments = @('run', ('"' + $title + '"'), '--execute', '--console', $console)
if ($budget -ne 'default') { $arguments += @('--stream-budget', $budget) }
$arguments += '--'
if (!$Intro) { $arguments += '-skipToIIS' }
Write-Host "$console | F10 Settings | F9 Performance"
Write-Host "Log $log"
$p = Start-Process -FilePath $exe -WorkingDirectory $here -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput $output -RedirectStandardError $log
$null = $p.Handle
$until = $p.StartTime.AddSeconds(120)
while (!$p.WaitForExit(700) -and (Get-Date) -lt $until) {
    if (Select-String -LiteralPath $log -SimpleMatch 'every queued one is made' -Quiet -ErrorAction SilentlyContinue) {
        try { $p.PriorityClass = 'AboveNormal' } catch { Write-Warning $_.Exception.Message }
        break
    }
}
$p.WaitForExit()
$rc = $p.ExitCode
if ($rc -eq 0) {
    try {
        $slow = @(foreach ($line in [IO.File]::ReadLines($log)) {
            if ($line -match 'pipeline: (?:slow worker in play|a draw or dispatch waited for its pipeline in play).*?\bpso=([a-f0-9]{32})\b') {
                $Matches[1]
            }
        })
        if ($slow.Count) {
            [Array]::Reverse($slow)
            $slow + $recent | Select-Object -Unique -First 32 | Set-Content -LiteralPath $hintFile -Encoding ASCII
        }
    } catch { Write-Warning "Could not save pipeline hints. $($_.Exception.Message)" }
}
exit $rc
