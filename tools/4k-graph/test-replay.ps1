# Check an existing, successful Graph replay and reject altered copies.
# Import only the two validators so this test cannot start a game.
param([Parameter(Mandatory=$true)][string]$Run)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'bin\launch-graph.ps1'
$errors = $null
$tree = [System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$null, [ref]$errors)
if ($errors) { throw $errors[0] }
foreach ($fn in $tree.FindAll({
    param($ast)
    $ast -is [System.Management.Automation.Language.FunctionDefinitionAst] -and
        $ast.Name -in @('Test-YuReplayWindow','Get-YuLogText')
}, $true)) {
    Set-Item -Path "Function:$($fn.Name)" -Value $fn.Body.GetScriptBlock()
}
$start = [DateTimeOffset]::Parse((Get-Content -LiteralPath "$Run/start.txt" -First 1)).UtcDateTime
$log = (Resolve-Path -LiteralPath "$Run/play.log").ProviderPath
if (!(Test-YuReplayWindow -Path $log -Start $start -Delay 0)) { throw 'Original replay invalid' }
$text = [IO.File]::ReadAllText($log)
$temp = [IO.Path]::GetTempFileName()
try {
    foreach ($field in @('preset="F"', 'compiled native passes', '34fb51b8a0312e82', 'render=1920x1080',
                          'NVIDIA Image Scaling', 'title: ending', 'title present intervals', 'input script: played')) {
        [IO.File]::WriteAllText($temp, $text.Replace($field, 'invalid'))
        if (Test-YuReplayWindow -Path $temp -Start $start -Delay 0) { throw "Did not reject missing $field" }
    }
    [IO.File]::WriteAllText($temp, $text + "DLSS SR upscales this frame")
    if (Test-YuReplayWindow -Path $temp -Start $start -Delay 0) { throw 'Did not reject SR fallback' }
} finally {
    Remove-Item -LiteralPath $temp
}
Write-Host 'Graph replay passed, 9 invalid variants rejected.'
