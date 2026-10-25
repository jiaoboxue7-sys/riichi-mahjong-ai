# v4 训练流水线：一条命令一步，全部由你执行（本脚本只做校验和记录）
# 用法示例：
#   .\run_v4.ps1 -Stage status
#   .\run_v4.ps1 -Stage install-cuda
#   .\run_v4.ps1 -Stage preflight
#   .\run_v4.ps1 -Stage A
#   .\run_v4.ps1 -Stage B
#   .\run_v4.ps1 -Stage compare
#   .\run_v4.ps1 -Stage screen
#   .\run_v4.ps1 -Stage A -DryRun     # 只打印将执行的命令

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('status', 'install-cuda', 'preflight', 'baseline', 'A', 'B', 'compare', 'screen')]
    [string]$Stage,

    [int]$Epochs = 32,
    [int]$Clusters = 64,
    [ValidateSet('cpu', 'cuda')]
    [string]$Device = 'cuda',
    [string]$Python = 'python',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location $PSScriptRoot

$Data = 'tenhou_data_v2'
$V3 = 'tenhou_imitation_v3'
$RunA = 'tenhou_imitation_v4_A'
$RunB = 'tenhou_imitation_v4_B'
$Baseline = 'v4_baseline'

function Invoke-Python {
    param([string[]]$PyArgs, [string]$Name)
    $shown = ($PyArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    Write-Host "`n>>> $Python $shown" -ForegroundColor Cyan
    if ($DryRun) { Write-Host '(dry run: not executed)' -ForegroundColor DarkGray; return }
    $dir = Join-Path $PSScriptRoot 'logs'
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $log = Join-Path $dir ('{0}_{1}.log' -f $Name, (Get-Date -Format 'yyyyMMdd-HHmmss'))
    & $Python @PyArgs 2>&1 | Tee-Object -FilePath $log
    if ($LASTEXITCODE -ne 0) { throw "python exited with $LASTEXITCODE; log: $log" }
    Write-Host "log: $log" -ForegroundColor DarkGray
}

function Show-Status {
    Write-Host '== torch ==' -ForegroundColor Yellow
    & $Python -c "import torch; print(torch.__version__); print('cuda_available', torch.cuda.is_available()); print('cuda', torch.version.cuda); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"
    Write-Host '== runs ==' -ForegroundColor Yellow
    foreach ($d in @($V3, $RunA, $RunB, $Baseline)) {
        $state = if (Test-Path $d) { 'exists' } else { 'absent' }
        Write-Host ("{0,-26} {1}" -f $d, $state)
    }
    $free = (Get-PSDrive -Name ($PSScriptRoot.Substring(0, 1))).Free / 1GB
    Write-Host ("free disk: {0:N1} GB" -f $free)
    Write-Host '== dataset ==' -ForegroundColor Yellow
    if (Test-Path "$Data/dataset_manifest.json") {
        & $Python -c "import json; m=json.load(open(r'$Data/dataset_manifest.json')); s=m['summary']; print({k:(v['games'], v['samples']) for k,v in s.items()})"
    } else { Write-Host "missing $Data/dataset_manifest.json" -ForegroundColor Red }
}

switch ($Stage) {
    'status' { Show-Status }

    'install-cuda' {
        Write-Host 'Replacing the CPU build with the CUDA 13.0 build of the same version.' -ForegroundColor Yellow
        Invoke-Python -Name 'install_cuda' -PyArgs @(
            '-m', 'pip', 'install',
            '--index-url', 'https://download.pytorch.org/whl/cu130',
            'torch==2.14.1+cu130'
        )
        Invoke-Python -Name 'verify_cuda' -PyArgs @(
            '-c', "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
        )
        Write-Host 'Now re-run the unit tests before any long job:' -ForegroundColor Yellow
        Write-Host '  python -m unittest tests.test_full_policy tests.test_tenhou_imitation' -ForegroundColor Gray
    }

    'preflight' {
        Invoke-Python -Name 'preflight_B' -PyArgs @(
            'preflight_v4.py', '--device', $Device, '--width', '128', '--layers', '2', '--heads', '4'
        )
        if ($Device -eq 'cuda') {
            Invoke-Python -Name 'preflight_A' -PyArgs @(
                'preflight_v4.py', '--device', $Device, '--width', '32', '--layers', '1', '--heads', '4'
            )
        }
    }

    'baseline' {
        if (Test-Path "$Baseline/predictions_test.npz") {
            Write-Host "$Baseline/predictions_test.npz already exists; delete it to redo." -ForegroundColor Yellow
        }
        else {
            Invoke-Python -Name 'baseline_v3_test' -PyArgs @(
                'dump_predictions.py',
                '--checkpoint', "$V3/best.pth",
                '--data', $Data,
                '--split', 'test',
                '--output', "$Baseline/predictions_test.npz",
                '--device', $Device,
                '--threads', '10'
            )
        }
    }

    'A' {
        if (Test-Path "$RunA/best.pth") { throw "$RunA already has weights; training refuses to overwrite" }
        Invoke-Python -Name 'train_A' -PyArgs @(
            'train_tenhou_imitation.py',
            '--data', $Data, '--output', $RunA,
            '--width', '32', '--layers', '1', '--heads', '4',
            '--epochs', "$Epochs", '--lr', '0.0003',
            '--schedule', 'cosine', '--warmup-frac', '0.05',
            '--device', $Device, '--threads', '10',
            '--seed', '20261020', '--dump-predictions'
        )
    }

    'B' {
        if (Test-Path "$RunB/best.pth") { throw "$RunB already has weights; training refuses to overwrite" }
        Invoke-Python -Name 'train_B' -PyArgs @(
            'train_tenhou_imitation.py',
            '--data', $Data, '--output', $RunB,
            '--width', '128', '--layers', '2', '--heads', '4',
            '--epochs', "$Epochs", '--lr', '0.0003',
            '--schedule', 'cosine', '--warmup-frac', '0.05',
            '--device', $Device, '--threads', '10',
            '--seed', '20261020', '--dump-predictions'
        )
    }

    'compare' {
        Invoke-Python -Name 'compare_validation_AB' -PyArgs @(
            'compare_runs.py', '--a', $RunA, '--b', $RunB, '--split', 'validation',
            '--output', 'v4_comparison_validation_AB.json'
        )
        Invoke-Python -Name 'compare_test_B_vs_v3' -PyArgs @(
            'compare_runs.py', '--a', $Baseline, '--b', $RunB, '--split', 'test',
            '--output', 'v4_comparison_test_B_vs_v3.json'
        )
    }

    'screen' {
        Invoke-Python -Name 'screen_B_vs_v3' -PyArgs @(
            'screen_match.py',
            '--candidate', "$RunB/best.pth",
            '--opponent', "$V3/best.pth",
            '--clusters', "$Clusters", '--seats', '4',
            '--output', 'v4_screening_B_vs_v3.json',
            '--threads', '10'
        )
    }
}
