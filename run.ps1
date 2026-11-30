param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
& $Python (Join-Path $PSScriptRoot 'code/test_algorithms.py')
if ($LASTEXITCODE -ne 0) { throw 'Algorithm checks failed.' }
& $Python (Join-Path $PSScriptRoot 'code/run_all.py') --out (Join-Path $PSScriptRoot 'results/reproduced')
if ($LASTEXITCODE -ne 0) { throw 'Experiment run failed.' }
