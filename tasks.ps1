# EnergyMind - task runner for Windows (no `make` required).
# Mirrors the Makefile targets. Usage:  .\tasks.ps1 <task>
#
#   .\tasks.ps1 install
#   .\tasks.ps1 config-check
#   .\tasks.ps1 test
#   .\tasks.ps1 lint
#
# The interpreter is auto-detected: it prefers $env:PYTHON, then .\.venv, then
# any interpreter registered with the Windows `py` launcher, then `python` on
# PATH - choosing the first one that can actually `import energymind`.
param(
    [Parameter(Position = 0)]
    [ValidateSet(
        "help", "install", "config-check", "data", "inject", "bench", "figures", "demo",
        "ablation", "test", "test-all", "lint", "fmt", "env-up", "env-down", "clean"
    )]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"

function Get-PythonCandidates {
    $c = [System.Collections.Generic.List[string]]::new()
    if ($env:PYTHON) { $c.Add($env:PYTHON) }
    $venv = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (Test-Path $venv) { $c.Add($venv) }
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($line in (& py -0p 2>$null)) {
            if ($line -match '^\s*-V:\S+\s+\*?\s*(.+python\.exe)\s*$') {
                $c.Add($Matches[1].Trim())
            }
        }
    }
    $c.Add("python")
    return $c
}

function Test-HasPackage {
    param([string]$Exe)
    try {
        & $Exe -c "import energymind" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Resolve-Python {
    $existing = Get-PythonCandidates |
        Where-Object { $_ -eq "python" -or (Test-Path $_) } |
        Select-Object -Unique
    foreach ($exe in $existing) {
        if (Test-HasPackage $exe) { return $exe }
    }
    # Nothing has the package yet (e.g. before `install`): use the first valid one.
    return ($existing | Select-Object -First 1)
}

$python = Resolve-Python
Write-Host "python: $python" -ForegroundColor DarkGray

function Invoke-Py { param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Args) & $python @Args }

switch ($Task) {
    "help" {
        @"
EnergyMind tasks:
  install       pip install -e .[dev]
  config-check  validate all configs/*.yaml
  data          Steps 1-4: load, clean + quality mask, splits
  inject        Steps 5-7: anomaly dataset + labels, features + NILM
  bench         Step 8: 3-seed benchmark -> results/benchmark/runs.jsonl
  figures       benchmark figures (results/figures/benchmark/)
  demo          Steps 9-12: alerts -> agents -> f -> tiers -> audit log
  ablation      rule-based agent ablation rows (results/agents/m7_ablation.json)
  test          fast unit tests (no raw data needed)
  test-all      every test, including the slow real-data ones
  lint          ruff check + format check
  fmt           ruff autofix + format
  env-up        docker compose up -d (Qdrant + optional Postgres audit log)
  env-down      docker compose down
  clean         remove build/test caches
"@
    }
    "install" { Invoke-Py -m pip install -e ".[dev]" }
    "config-check" { Invoke-Py -m energymind.config }
    "env-up" { docker compose up -d }
    "env-down" { docker compose down }
    "data" {
        Invoke-Py -m energymind.io
        Invoke-Py -m energymind.clean
        Invoke-Py -m energymind.splits
    }
    "inject" {
        Invoke-Py -m energymind.inject --prevalence 0.05 --seed 1
        Invoke-Py -m energymind.features
    }
    "bench" { Invoke-Py -W ignore -m energymind.benchmark --prevalence 0.05 --seeds 1 2 3 }
    "figures" { Invoke-Py -W ignore -m energymind.benchmark_plots --prevalence 0.05 --seed 1 }
    "demo" {
        Invoke-Py -W ignore -m energymind.pipeline --case-source alerts --output-json results/decision/m8_decision.json
        Invoke-Py -W ignore -m energymind.pipeline --case-source events --output-json results/decision/m8_decision_events.json
    }
    "ablation" { Invoke-Py scripts/m7_ablation.py --modes rule --cases 20 }
    "test" { Invoke-Py -m pytest }
    "test-all" { Invoke-Py -m pytest -m "slow or not slow" }
    "lint" {
        Invoke-Py -m ruff check src tests
        Invoke-Py -m ruff format --check src tests
    }
    "fmt" {
        Invoke-Py -m ruff check --fix src tests
        Invoke-Py -m ruff format src tests
    }
    "clean" {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue `
            build, dist, .pytest_cache, .ruff_cache, .coverage, htmlcov
    }
}
