<#
.SYNOPSIS
    PAEKA startup script - PowerShell 7 compatible
    Starts: Ollama + PAEKA API via uvicorn

.DESCRIPTION
    Bugs fixed vs previous version:
      FIX-1  OneDrive guard was a hard exit. Now a warning so you can still
             run while migrating. Data corruption risk is real but startup
             should not be blocked during a transition period.

      FIX-3  ollama list returns a PS7 string array, one element per line.
             The -notmatch operator on an array returns non-matching elements
             (always some, e.g. the header line) making the condition always
             truthy. Fixed by piping through Where-Object for a line-level
             contains check.

    [MIGRATION] Qdrant startup (old STEP 1) and the Granian launch
    workaround (old FIX-4) are both removed. Vector storage now lives
    inside the same embedded Postgres instance as everything else
    (backend/shared/database.py + backend/retrieval/pg_store.py, via
    pgembed) -- pgembed starts and stops that Postgres process itself from
    inside the Python process, so there is nothing for this script to
    launch or health-check separately anymore. uvicorn doesn't have
    Granian's uv-subprocess signal-propagation quirk on Windows, so the
    old FIX-4 direct-.exe-invocation workaround is no longer needed either.

.EXAMPLE
    pwsh .\scripts\start_fixed.ps1
    pwsh .\scripts\start_fixed.ps1 -SkipOllama
#>

param(
    [switch] $SkipOllama,
    [int]    $ApiPort = 8000
)

Set-Location (Split-Path -Parent $PSScriptRoot)

# ---------------------------------------------------------------------------
# Load .env
# ---------------------------------------------------------------------------
if (Test-Path '.env') {
    Get-Content '.env' | ForEach-Object {
        if ($_ -match '^([^#=][^=]*)=(.*)$') {
            $k = $Matches[1].Trim()
            $v = $Matches[2].Trim()
            [System.Environment]::SetEnvironmentVariable($k, $v, 'Process')
        }
    }
} else {
    Write-Warning '.env not found. Copy .env.example to .env and configure it.'
}

# ---------------------------------------------------------------------------
# FIX-1: OneDrive warning (was hard exit)
# OneDrive file locks can corrupt an open Postgres data directory (WAL
# files stay open continuously) just as badly as they could the old
# SQLite/Qdrant files. This is a WARNING not a hard stop - move to
# C:\paeka when you can.
# ---------------------------------------------------------------------------
if ($PWD.Path -match 'OneDrive') {
    Write-Warning "Running from OneDrive path: $($PWD.Path)"
    Write-Warning 'File locks from OneDrive sync can corrupt the embedded Postgres data directory.'
    Write-Warning 'Move the project to C:\paeka before long-term use.'
}

# ---------------------------------------------------------------------------
# Helper: poll HTTP until 200 or timeout
# ---------------------------------------------------------------------------
function Wait-Http {
    param(
        [string] $Uri,
        [string] $Name,
        [int]    $MaxAttempts  = 30,
        [int]    $SleepSeconds = 3
    )
    for ($i = 1; $i -le $MaxAttempts; $i++) {
        try {
            $r = Invoke-WebRequest -Uri $Uri -Method Get -TimeoutSec 3 `
                 -ErrorAction Stop -SkipHttpErrorCheck
            if ($r.StatusCode -eq 200) {
                Write-Host "  [OK] $Name ready at $Uri"
                return $true
            }
        } catch { }
        Write-Host "  Waiting for $Name... ($i / $MaxAttempts)"
        Start-Sleep -Seconds $SleepSeconds
    }
    Write-Warning "$Name not ready after $($MaxAttempts * $SleepSeconds)s"
    return $false
}

Write-Host ''
Write-Host 'PAEKA - Personal AI Engineering and Knowledge Assistant'
Write-Host '========================================================='
Write-Host ''

# ---------------------------------------------------------------------------
# STEP 1: Ollama
# ---------------------------------------------------------------------------
if (-not $SkipOllama) {
    Write-Host '[1/2] Checking Ollama...'

    if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
        Write-Error 'ollama not found on PATH. Install from: https://ollama.com/download/windows'
        exit 1
    }

    $ollamaUp = $false
    try {
        $r = Invoke-WebRequest -Uri 'http://localhost:11434/api/tags' `
             -Method Get -TimeoutSec 3 -ErrorAction Stop -SkipHttpErrorCheck
        if ($r.StatusCode -eq 200) { $ollamaUp = $true }
    } catch { }

    if ($ollamaUp) {
        Write-Host '  [OK] Ollama already running at http://localhost:11434'
    } else {
        Write-Host '  Starting Ollama server...'
        # Ollama is a signed Windows installer app, Start-Process works fine
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Minimized
        $ready = Wait-Http -Uri 'http://localhost:11434/api/tags' `
                            -Name 'Ollama' -MaxAttempts 15 -SleepSeconds 2
        if (-not $ready) {
            Write-Error 'Ollama did not start. Run: ollama serve'
            exit 1
        }
    }

    # FIX-3: ollama list returns a string array in PS7.
    # -notmatch on an array returns non-matching elements, not a boolean.
    # The header line "NAME  ID  SIZE  MODIFIED" never matches any model name,
    # so the old check always evaluated as truthy (warning always shown).
    # Fix: pipe through Where-Object for a proper per-line contains check.
    $modelName  = if ($env:PAEKA_LLM__MODEL) { $env:PAEKA_LLM__MODEL } else { 'paeka-qwen' }
    Write-Host "  Checking model: $modelName"
    $modelFound = ollama list 2>$null | Where-Object { $_ -match [regex]::Escape($modelName) }
    if (-not $modelFound) {
        Write-Warning "Model '$modelName' not found in Ollama."
        Write-Warning "Import your GGUF: ollama create $modelName -f models\qwen\Modelfile"
        Write-Warning "Or pull from hub:  ollama pull qwen3:9b"
        Write-Warning '(PAEKA will start but LLM calls will fail until a model is loaded)'
    } else {
        Write-Host "  [OK] Model '$modelName' is available"
    }
}

# ---------------------------------------------------------------------------
# STEP 2: PAEKA API via uvicorn
# ---------------------------------------------------------------------------
Write-Host ''
Write-Host '[2/2] Starting PAEKA API...'

# database\pg is the pgembed data directory (see backend/shared/config.py
# DatabaseSettings.pg_data_dir) -- pgembed.get_server() creates/initdb's it
# on first connect if missing, this just ensures the parent path exists.
New-Item -ItemType Directory -Force -Path 'database\pg'   | Out-Null
New-Item -ItemType Directory -Force -Path 'data\uploads'  | Out-Null
New-Item -ItemType Directory -Force -Path 'logs'          | Out-Null

Write-Host ''
Write-Host '========================================================='
Write-Host "  PAEKA API  : http://localhost:$ApiPort"
Write-Host "  OpenAI URL : http://localhost:$ApiPort/v1"
Write-Host "  Health     : http://localhost:$ApiPort/api/health"
Write-Host '  Press Ctrl+C to stop'
Write-Host '========================================================='
Write-Host ''

uv run uvicorn main:app --host 0.0.0.0 --port $ApiPort --workers 1

Write-Host ''
Write-Host 'PAEKA stopped.'
