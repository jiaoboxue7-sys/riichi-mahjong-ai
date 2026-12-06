[CmdletBinding()]
param(
    [ValidateSet('A', 'B', 'C', 'D')]
    [string[]]$Arms = @('D'),

    [ValidateSet('20261030', '20261031', '20261101')]
    [int[]]$Seeds = @(20261030),

    [switch]$PlanOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$RepositoryRoot = 'C:\pytorch_majang'
$TrainingEntry = Join-Path $RepositoryRoot 'train_v6.py'
$DataRoot = Join-Path $RepositoryRoot 'tenhou_data_v2'
$OutputRoot = Join-Path $RepositoryRoot 'v6_20261030'

if (-not (Test-Path -LiteralPath $TrainingEntry -PathType Leaf)) {
    throw "Missing trainer: $TrainingEntry"
}
if (@($Arms | Select-Object -Unique).Count -ne $Arms.Count -or
    @($Seeds | Select-Object -Unique).Count -ne $Seeds.Count) {
    throw 'Duplicate arms or seeds are not allowed.'
}

$ExpectedManifest = '7742b579c83b0599e108901189d8682e27900cfc065e317e01ae0fa33569b582'
$ActualManifest = (Get-FileHash -LiteralPath (Join-Path $DataRoot 'dataset_manifest.json') -Algorithm SHA256).Hash
if ($ActualManifest -ne $ExpectedManifest) {
    throw 'Dataset manifest SHA256 mismatch.'
}

$Configurations = @{
    A = @{ Width = 128; Layers = 4; Heads = 4; Recipe = 'old' }
    B = @{ Width = 128; Layers = 4; Heads = 4; Recipe = 'new' }
    C = @{ Width = 256; Layers = 8; Heads = 8; Recipe = 'old' }
    D = @{ Width = 256; Layers = 8; Heads = 8; Recipe = 'new' }
}

# Finish the first seed's requested arms before moving to another seed.
$Jobs = @(
    foreach ($TrainingSeed in $Seeds) {
        foreach ($Arm in $Arms) {
            $Configuration = $Configurations[$Arm]
            $RunDirectory = Join-Path $OutputRoot "${Arm}_${TrainingSeed}"
            if (Test-Path -LiteralPath $RunDirectory) {
                throw "Output already exists; refusing overwrite or implicit resume: $RunDirectory"
            }
            [pscustomobject]@{
                Arm = $Arm; Seed = $TrainingSeed; Recipe = $Configuration.Recipe
                Width = $Configuration.Width; Layers = $Configuration.Layers
                Heads = $Configuration.Heads; Epochs = 40; Output = $RunDirectory
            }
        }
    }
)

$Jobs | Format-Table Arm, Seed, Recipe, Width, Layers, Heads, Epochs, Output -AutoSize
if ($PlanOnly) {
    Write-Host 'Plan only: no training, evaluation, or output directories created.'
    return
}

$PythonExecutable = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$EnvironmentCheck = @'
import env_adapter
import numpy as np
import torch
if str(torch.__version__) != '2.14.1+cu130' or np.__version__ != '2.5.3':
    raise SystemExit('Expected torch 2.14.1+cu130 and numpy 2.5.3')
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable')
name = torch.cuda.get_device_name(0)
if '4060 Laptop' not in name:
    raise SystemExit('Expected RTX 4060 Laptop GPU; found ' + name)
print('Environment ready:', torch.__version__, np.__version__, name, flush=True)
'@

Push-Location -LiteralPath $RepositoryRoot
try {
    & $PythonExecutable -c $EnvironmentCheck
    if ($LASTEXITCODE -ne 0) { throw 'Environment check failed; no training started.' }

    foreach ($Job in $Jobs) {
        Write-Host "Starting arm=$($Job.Arm), seed=$($Job.Seed), epochs=40"
        $TrainingArguments = @(
            '-u', $TrainingEntry,
            '--arm', $Job.Arm, '--seed', [string]$Job.Seed,
            '--recipe', $Job.Recipe, '--width', [string]$Job.Width,
            '--layers', [string]$Job.Layers, '--heads', [string]$Job.Heads,
            '--data', $DataRoot, '--device', 'cuda',
            '--micro-size', '128', '--cache-mib', '512'
        )
        & $PythonExecutable @TrainingArguments
        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: arm=$($Job.Arm), seed=$($Job.Seed). Existing output preserved; no automatic retry."
        }
        $ReportPath = Join-Path $Job.Output 'report.json'
        $Report = Get-Content -LiteralPath $ReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $Report.training_complete) { throw "Incomplete training report: $ReportPath" }
        Write-Host ("Completed: discard tile accuracy={0:P2}; guardrails={1}; report={2}" -f
            $Report.evaluation.discard_tile.value, $Report.guardrails.passed, $ReportPath)
    }
}
finally {
    Pop-Location
}
