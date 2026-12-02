param([ValidateSet(1,2,3)][int]$Repeat = 1)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$trainSeed = @(2500000000L, 2510000000L, 2520000000L)[$Repeat - 1]
$evalSeed = @(3100000000L, 3200000000L, 3300000000L)[$Repeat - 1]

function Train-Arm($mode, $folder) {
    $state = Join-Path $folder 'latest_state.pt'
    $options = @()
    if (Test-Path $state) { $options += '--resume' }
    & $python -u train_v6_external_timed.py --advantage $mode --seed-base $trainSeed --updates 40 --hours 10 --output $folder @options
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $folder" }
    $history = Get-Content (Join-Path $folder 'history.json') -Raw | ConvertFrom-Json
    if ($history.Count -ne 40 -or $history[-1].metrics.rejected) { throw "Incomplete update 40: $folder" }
}

$terminal = 'rl_runs/v6_terminal_ab640'
$mixed = 'rl_runs/v6_external_timed10h_seed2500000000'
if ($Repeat -gt 1) {
    $terminal = "rl_runs/reward_study_terminal_$trainSeed"
    $mixed = "rl_runs/reward_study_mixed_$trainSeed"
    Train-Arm terminal $terminal
    Train-Arm mixed $mixed
}
$adaptive = "rl_runs/reward_study_adaptive_$trainSeed"
Train-Arm adaptive $adaptive
foreach ($pair in @(@('B', $mixed), @('A', $terminal))) {
    $out = "diagnostics/reward_study_${Repeat}_C_vs_$($pair[0])"
    $options = @()
    if (Test-Path "$out/manifest.json") { $options += '--resume' }
    & $python -u evaluate_v6_general.py --checkpoint "$adaptive/update_0040.pth" --parent "$($pair[1])/update_0040.pth" --reward-ab-tables --seed-base $evalSeed --seeds 128 --workers 2 --output $out @options
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $out" }
}
