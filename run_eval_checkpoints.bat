@echo off
REM ==========================================================================
REM One-click eval (FIM mode): baseline + SFT checkpoints (500/1000/1500 steps)
REM Run in a cmd where the `llm` env is activated:
REM   D:
REM   cd D:\code\llm
REM   run_eval_checkpoints.bat
REM
REM Approach A: eval uses fill-in-the-middle (--mode fim) pure code completion,
REM so baseline and SFT are compared fairly (no instruction-format confound).
REM See the troubleshooting log, issue 16.
REM
REM Notes:
REM   - 4-bit model load + 164 generations ~10-20 min per run on 3060 12GB;
REM     4 runs serial ~1 hour. Background run:
REM       start /min cmd /c "run_eval_checkpoints.bat > eval.log 2>&1"
REM   - Eval is inference only. Outputs are _fim-prefixed so the old chat-mode
REM     files (code_samples_*.jsonl) are preserved for comparison.
REM   - Each run's pass@1 is appended to outputs\eval_summary_fim.txt and printed.
REM ==========================================================================

cd /d %~dp0

set HF_ENDPOINT=https://hf-mirror.com
if not defined HF_HOME set HF_HOME=D:\hfcache

set SUMMARY=outputs\eval_summary_fim.txt
copy /y nul %SUMMARY% >nul

call :run_one "[1/4] Baseline (no adapter)" none outputs\code_samples_fim_baseline.jsonl
call :run_one "[2/4] SFT checkpoint-500" outputs\sft_coder7b\checkpoint-500 outputs\code_samples_fim_ckpt500.jsonl
call :run_one "[3/4] SFT checkpoint-1000" outputs\sft_coder7b\checkpoint-1000 outputs\code_samples_fim_ckpt1000.jsonl
call :run_one "[4/4] SFT checkpoint-1500 (= lora)" outputs\sft_coder7b\checkpoint-1500 outputs\code_samples_fim_ckpt1500.jsonl

echo.
echo ==================== Summary (pass@1, FIM mode) ====================
type %SUMMARY%
echo Done. Per-task detail in each *.scored.jsonl; summary in %SUMMARY%
del outputs\_tmp.txt >nul 2>&1
goto :eof


:run_one
set "label=%~1"
set "adapter=%~2"
set "out=%~3"
echo ===== %label% =====
if "%adapter%"=="none" (
  python src\eval\eval_code.py --mode fim --out %out%
) else (
  python src\eval\eval_code.py --mode fim --adapter %adapter% --out %out%
)
>>%SUMMARY% echo %label%
python src\eval\score_code.py %out% > outputs\_tmp.txt
type outputs\_tmp.txt
type outputs\_tmp.txt >> %SUMMARY%
>>%SUMMARY% echo.
goto :eof
