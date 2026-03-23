param(
    [string]$RunName = "paper_two_stage_3060_e100",
    [int]$IntervalSec = 5,
    [switch]$Once
)

$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Get-TrainProcess {
    Get-CimInstance Win32_Process |
        Where-Object {
            $_.Name -eq "python.exe" -and
            $_.CommandLine -like "*tcn_pos_all_precluster.py*" -and
            $_.CommandLine -like "*--run_name $RunName*"
        } |
        Select-Object -First 1
}

function Show-Header {
    Write-Host "=== Training Monitor ==="
    Write-Host ("Time: " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss"))
    Write-Host ("Run : " + $RunName)
    Write-Host ""
}

function Show-Process {
    $procInfo = Get-TrainProcess
    if (-not $procInfo) {
        Write-Host "Process: NOT RUNNING" -ForegroundColor Yellow
        return $null
    }

    $p = Get-Process -Id $procInfo.ProcessId
    Write-Host ("Process: RUNNING (PID " + $procInfo.ProcessId + ")") -ForegroundColor Green
    Write-Host ("CPU(s): " + [math]::Round($p.CPU, 2) + " | WS(MB): " + [math]::Round($p.WorkingSet64 / 1MB, 1))
    return $procInfo.ProcessId
}

function Show-GPU {
    $gpu = & nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits
    if ($gpu) {
        $parts = $gpu.Split(",") | ForEach-Object { $_.Trim() }
        if ($parts.Count -ge 5) {
            Write-Host ("GPU : util " + $parts[0] + "% | mem " + $parts[1] + "/" + $parts[2] + " MiB | temp " + $parts[3] + "C | power " + $parts[4] + "W")
        } else {
            Write-Host ("GPU : " + $gpu)
        }
    } else {
        Write-Host "GPU : nvidia-smi unavailable"
    }
}

function Show-Artifacts {
    $jsonPath = Join-Path $Root ("saved_models\\runs\\" + $RunName + ".json")
    $latestPath = Join-Path $Root ("saved_models\\" + $RunName + "_latest.pth")
    $bestPath = Join-Path $Root ("saved_models\\" + $RunName + "_best.pth")

    Write-Host ""
    Write-Host "Artifacts:"
    Write-Host ("- latest: " + (Test-Path $latestPath) + " | " + (if (Test-Path $latestPath) { (Get-Item $latestPath).LastWriteTime } else { "N/A" }))
    Write-Host ("- best  : " + (Test-Path $bestPath) + " | " + (if (Test-Path $bestPath) { (Get-Item $bestPath).LastWriteTime } else { "N/A" }))
    Write-Host ("- json  : " + (Test-Path $jsonPath) + " | " + (if (Test-Path $jsonPath) { (Get-Item $jsonPath).LastWriteTime } else { "N/A" }))

    if (Test-Path $jsonPath) {
        try {
            $j = Get-Content $jsonPath -Raw | ConvertFrom-Json
            $epochs = @($j.epochs)
            $count = $epochs.Count
            if ($count -gt 0) {
                $last = $epochs[$count - 1]
                Write-Host ""
                Write-Host "Metrics:"
                Write-Host ("- epochs_count: " + $count + " | last_epoch: " + $last.epoch)
                Write-Host ("- last valid  : acc=" + [math]::Round([double]$last.valid.accuracy, 4) + ", f1m=" + [math]::Round([double]$last.valid.f1_macro, 4) + ", loss=" + [math]::Round([double]$last.valid.loss, 4))
                Write-Host ("- last scene3 : acc=" + [math]::Round([double]$last.test_scene3_mini.accuracy, 4) + ", f1m=" + [math]::Round([double]$last.test_scene3_mini.f1_macro, 4) + ", loss=" + [math]::Round([double]$last.test_scene3_mini.loss, 4))
            }
        } catch {
            Write-Host "Metrics: failed to parse run json"
        }
    }
}

function Show-Logs {
    $errLog = Get-ChildItem (Join-Path $Root "logs") -Filter ("*" + $RunName + "*.err.log") | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    $outLog = Get-ChildItem (Join-Path $Root "logs") -Filter ("*" + $RunName + "*.out.log") | Sort-Object LastWriteTime -Descending | Select-Object -First 1

    Write-Host ""
    Write-Host "Latest Logs:"
    if ($errLog) {
        Write-Host ("- err: " + $errLog.FullName)
        Get-Content $errLog.FullName -Tail 6
    } else {
        Write-Host "- err: N/A"
    }

    if ($outLog) {
        Write-Host ("- out: " + $outLog.FullName)
        Get-Content $outLog.FullName -Tail 6
    } else {
        Write-Host "- out: N/A"
    }
}

do {
    if (-not $Once) {
        Clear-Host
    }
    Show-Header
    [void](Show-Process)
    Show-GPU
    Show-Artifacts
    Show-Logs

    if ($Once) { break }
    Start-Sleep -Seconds $IntervalSec
} while ($true)
