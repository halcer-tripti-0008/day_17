param(
    [Parameter(Position = 0)]
    [ValidateSet("tests", "experiment", "pretrained", "smoke", "api", "all")]
    [string]$Task = "tests"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-NativePython {
    try {
        & python -c "import numpy, fastapi, pydantic, pytest" *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$useWsl = -not (Test-NativePython)
$python = if ($useWsl) { "python3" } else { "python" }

$command = switch ($Task) {
    "tests"      { "$python -m pytest" }
    "experiment" { "$python scripts/run_experiment.py" }
    "pretrained" { "$python scripts/run_pretrained.py" }
    "smoke"      { "$python scripts/smoke_api.py" }
    "api"        { "$python -m uvicorn attn_lab.api:app --reload --port 8000 --app-dir src" }
    "all"        { "$python scripts/run_experiment.py && $python scripts/smoke_api.py && $python scripts/run_pretrained.py && $python -m pytest" }
}

if ($useWsl) {
    Write-Host "Native NumPy/FastAPI are unavailable; running in WSL Ubuntu."
    $drive = $root.Substring(0, 1).ToLower()
    $rest = ($root.Substring(2) -replace "\\", "/")
    $wslRoot = "/mnt/$drive$rest"
    wsl -d Ubuntu -- bash -lc "cd '$wslRoot' && $command"
} else {
    Invoke-Expression $command
}
