param([int]$PollSeconds = 60)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($PollSeconds -lt 10) { throw 'PollSeconds must be at least 10.' }
$log = Join-Path $PSScriptRoot 'rl_runs\reward_study_d_wait.log'
$lockPath = Join-Path $PSScriptRoot 'rl_runs\reward_study_d_wait.lock'
$lock = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite, [System.IO.FileShare]::None)
function Log($message) {
    Add-Content -LiteralPath $log -Value "$(Get-Date -Format o) $message" -Encoding utf8
}
function CompletedRun($name) {
    $dir = Join-Path $PSScriptRoot "rl_runs\reward_study_${name}_2520000000"
    $historyPath = Join-Path $dir 'history.json'
    if (-not (Test-Path -LiteralPath $historyPath)) { return $false }
    $history = @(Get-Content -LiteralPath $historyPath -Raw | ConvertFrom-Json)
    if (@($history | Where-Object { $_.metrics.rejected }).Count) { throw "Rejected update in $dir" }
    return $history.Count -eq 40 -and (Test-Path -LiteralPath (Join-Path $dir 'update_0040.pth'))
}
function CompletedEvaluation($label, $parent) {
    $dir = Join-Path $PSScriptRoot "diagnostics\reward_study_3_C_vs_$label"
    $progress = Join-Path $dir 'progress.json'
    $manifest = Join-Path $dir 'manifest.json'
    $report = Join-Path $dir 'report.json'
    if (-not ((Test-Path -LiteralPath $progress) -and (Test-Path -LiteralPath $manifest) -and (Test-Path -LiteralPath $report))) { return $false }
    $p = Get-Content -LiteralPath $progress -Raw | ConvertFrom-Json
    if ($p.completed -ne 512 -or $p.total -ne 512) { return $false }
    $m = Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json
    $candidate = Join-Path $PSScriptRoot 'rl_runs\reward_study_adaptive_2520000000\update_0040.pth'
    $reference = Join-Path $PSScriptRoot "rl_runs\reward_study_${parent}_2520000000\update_0040.pth"
    if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash -ne $m.checkpoints.candidate.sha256 -or
        (Get-FileHash -LiteralPath $reference -Algorithm SHA256).Hash -ne $m.checkpoints.parent.sha256) {
        throw "Evaluation $label checkpoint hashes do not match the third study."
    }
    return $true
}
try {
    Log 'Watcher started; waiting for A/B/C and both 512-game evaluations.'
    while ($true) {
        if ((CompletedRun 'terminal') -and (CompletedRun 'mixed') -and (CompletedRun 'adaptive') -and
            (CompletedEvaluation 'A' 'terminal') -and (CompletedEvaluation 'B' 'mixed')) { break }
        Start-Sleep -Seconds $PollSeconds
    }
    $out = 'rl_runs/reward_study_d_2520000000'
    if (Test-Path -LiteralPath $out) { throw "D output already exists: $out; no duplicate training launched." }
    $python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
    Log 'All prerequisites complete. Starting D training.'
    & $python -u train_reward_gate_d.py --output $out --seed-base 2520000000 --updates 40 --hours 10 *>> $log
    if ($LASTEXITCODE -ne 0) { throw "D training exited with code $LASTEXITCODE." }
    $history = @(Get-Content -LiteralPath "$out/history.json" -Raw | ConvertFrom-Json)
    if ($history.Count -ne 40) { throw "D stopped at $($history.Count)/40 updates; inspect or resume." }
    Log 'D training completed 40/40 updates.'
} catch {
    Log "STOPPED: $_"
    exit 1
} finally {
    $lock.Dispose()
}
