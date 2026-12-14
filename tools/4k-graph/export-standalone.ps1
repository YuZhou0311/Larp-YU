# Export the Larp-test launchers into a new staging directory. The existing
# runtime supplies bin\launch.ps1, the SDKs, game-dir.txt and options.ini.
param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference = 'Stop'
$launcher = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'bin\launch-graph.ps1'))
$launcher = $launcher.Replace('$edition = Join-Path $here ''graph''', '$edition = $here')
$launcher = $launcher.Replace('$env:LARP_CACHE_DIR = ''D:\GTA\CNF\Larp-test\cache''',
                              '$env:LARP_CACHE_DIR = Join-Path $here ''cache''')
if (!$launcher.Contains('$edition = $here') -or
    !$launcher.Contains('$env:LARP_CACHE_DIR = Join-Path $here ''cache''')) {
    throw 'The standalone installation requires a local executable and cache.'
}
$errors = $null
$null = [Management.Automation.Language.Parser]::ParseInput($launcher, [ref]$null, [ref]$errors)
if ($errors) { throw $errors[0] }
$entry = [IO.File]::ReadAllText((Join-Path $PSScriptRoot '4K-Performance-Graph.cmd'))
$entry = $entry.Replace('the graph logs', 'logs in Larp-test') -replace '\r?\n', "`r`n"
$root = (New-Item -ItemType Directory -Path $Destination).FullName
$bin = (New-Item -ItemType Directory -Path (Join-Path $root 'bin')).FullName
[IO.File]::WriteAllText((Join-Path $bin 'launch-graph.ps1'), $launcher, [Text.UTF8Encoding]::new($true))
foreach ($name in 'series-x.cmd', '4K-Performance-Graph.cmd') {
    [IO.File]::WriteAllText((Join-Path $root $name), $entry, [Text.Encoding]::ASCII)
}
foreach ($name in 'series-x-custom.cmd', 'motion-performance.txt') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $root
}
