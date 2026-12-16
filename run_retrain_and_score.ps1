<#
.SYNOPSIS
  Pixel Judge 一键重训 + 生成测试打分（RTX Windows / PowerShell）

.DESCRIPTION
  把重训日的手工流程收成一条命令：
    环境检查 -> 回归测试 -> --smoke -> 满轮训练 -> 八条候选打分
  全部输出同时写进 results-<时间>.txt，跑完把这个文件贴回对话即可，
  不用逐条复制八行 score 输出。

  任何一步失败（退出码非 0）立即停下，并指出停在哪一步，
  不会带着坏状态继续跑满 100 轮。

.PARAMETER Epochs
  满轮训练轮数，默认 100。

.PARAMETER SkipTrain
  只打分不训练（已有新检查点时用）。

.PARAMETER SkipTests
  跳过回归测试（不推荐，重训日建议保留）。

.EXAMPLE
  .\run_retrain_and_score.ps1
  .\run_retrain_and_score.ps1 -SkipTrain
  .\run_retrain_and_score.ps1 -Epochs 100

.NOTES
  前置条件（和以前一样）：
    - 在仓库根目录运行（能看到 training\ 和 data\）
    - data\samples 已是最新数据包解压后的状态
    - data\generated 下有 idle-cand1 / walk-cand1..3 / jump-cand1..4（用合并包解压即齐）
      （缺哪条打分就跳过哪条并在汇总里标注，不中断）
#>
param(
    [int]$Epochs = 100,
    [switch]$SkipTrain,
    [switch]$SkipTests
)

$ErrorActionPreference = "Continue"
$stamp = Get-Date -Format "yyyyMMdd-HHmm"
$log = "results-$stamp.txt"

function Write-Step($msg) {
    $line = "`n===== $msg ====="
    Write-Host $line -ForegroundColor Cyan
    Add-Content -Path $log -Value $line
}

function Invoke-Step($name, [scriptblock]$cmd) {
    Write-Step $name
    & $cmd 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        $msg = "停在「$name」：退出码 $LASTEXITCODE。把 $log 贴回对话，我看报错定位。"
        Write-Host $msg -ForegroundColor Red
        Add-Content -Path $log -Value $msg
        exit 1
    }
}

# --- 0. 位置检查 -------------------------------------------------------------
if (-not (Test-Path "training\train_judge.py")) {
    Write-Host "没找到 training\train_judge.py —— 请在仓库根目录运行这个脚本。" -ForegroundColor Red
    exit 1
}
"Pixel Judge 一键重训+打分  $stamp  Epochs=$Epochs SkipTrain=$SkipTrain" | Out-File $log -Encoding utf8

# --- 1. 环境检查 -------------------------------------------------------------
Invoke-Step "1/5 环境检查 check_env" { py training\check_env.py }

# --- 2. 回归测试 -------------------------------------------------------------
if (-not $SkipTests) {
    Invoke-Step "2/5 回归测试 test_frame_order"    { py training\test_frame_order.py }
    Invoke-Step "2/5 回归测试 test_frame_prep"     { py training\test_frame_prep.py }
    Invoke-Step "2/5 回归测试 test_score_candidate" { py training\test_score_candidate.py }
    Invoke-Step "2/5 回归测试 test_corruptions"    { py training\test_corruptions.py }
    if (Test-Path "data\test_prep_generated.py") {
        Invoke-Step "2/5 回归测试 test_prep_generated" { py data\test_prep_generated.py }
    }
} else {
    Write-Step "2/5 回归测试（已跳过）"
}

# --- 3. 训练 -----------------------------------------------------------------
if (-not $SkipTrain) {
    Invoke-Step "3/5 smoke（1 个 batch 验证流程）" {
        py training\train_judge.py --data-dir data\samples --smoke
    }
    Invoke-Step "4/5 满轮训练 $Epochs 轮" {
        py training\train_judge.py --data-dir data\samples --epochs $Epochs `
            --batch-size 16 --max-frames 16 --eval-every 5
    }
} else {
    Write-Step "3-4/5 训练（已跳过，只打分）"
}

# --- 5. 八条候选打分 ----------------------------------------------------------
$candidates = @(
    @{ Dir = "idle-cand1"; Action = "idle"; Fps = 8  },
    @{ Dir = "walk-cand1"; Action = "walk"; Fps = 10 },
    @{ Dir = "walk-cand2"; Action = "walk"; Fps = 10 },
    @{ Dir = "walk-cand3"; Action = "walk"; Fps = 10 },
    @{ Dir = "jump-cand1"; Action = "jump"; Fps = 12 },
    @{ Dir = "jump-cand2"; Action = "jump"; Fps = 12 },
    @{ Dir = "jump-cand3"; Action = "jump"; Fps = 12 },
    @{ Dir = "jump-cand4"; Action = "jump"; Fps = 12 }
)

Write-Step "5/5 生成测试打分（八条）"
foreach ($c in $candidates) {
    $frames = "data\generated\$($c.Dir)"
    if (-not (Test-Path $frames)) {
        $msg = "跳过 $($c.Dir)：没找到 $frames（候选包还没解压到 data\generated？）"
        Write-Host $msg -ForegroundColor Yellow
        Add-Content -Path $log -Value $msg
        continue
    }
    Write-Host "`n--- $($c.Dir) ($($c.Action)) ---" -ForegroundColor Green
    Add-Content -Path $log -Value "`n--- $($c.Dir) ($($c.Action)) ---"
    py training\score.py --model training\judge_v1.pt --frames $frames `
        --action $c.Action --fps $c.Fps 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        $msg = "警告：$($c.Dir) 打分失败（退出码 $LASTEXITCODE），继续下一条，报错已记入日志。"
        Write-Host $msg -ForegroundColor Yellow
        Add-Content -Path $log -Value $msg
    }
}

# --- 汇总 --------------------------------------------------------------------
Write-Step "汇总：对照人眼盲标看排序"
$summary = @"
人眼盲标（打分前定好）：
  walk 应排 cand3 > cand2 > cand1
  jump 应排 cand4 ≳ cand3 > cand2 > cand1（cand4/cand3 是镜像对照：cand4 一致性对、视角差，cand3 反过来；排反看哪个维度决定）
  idle-cand1 应高分
  jump-cand3 最差帧应指第 6 帧（围巾断裂）或第 5 帧（腿含糊）
  jump-cand4 最差帧应指第 5 帧（最接近正面）或第 4 帧（双臂横展）
训练自查看三个数：loop_break（上一轮 56/60）、诊断归因（上一轮 1/5 对）、好坏原始分均值。

全部输出在 $log，把这个文件贴回对话即可。
"@
Write-Host $summary
Add-Content -Path $log -Value $summary
Write-Host "`n完成。日志：$log" -ForegroundColor Cyan
