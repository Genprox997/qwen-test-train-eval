@echo off
REM ==========================================================================
REM One-click eval (FIM mode) for the 1.5B experiment:
REM   [1/3] 1.5B base model FIM baseline (anchor)
REM   [2/3] your trained 8k checkpoint-500
REM   [3/3] your trained 8k LoRA  (outputs\sft_15b_magicoder_8k\lora)
REM
REM Run in a cmd where the `llm` env is activated:
REM   D:
REM   cd D:\code\llm
REM   run_eval_15b_fim.bat
REM
REM Approach A: eval uses fill-in-the-middle (--mode fim) pure code completion,
REM so baseline and SFT are compared fairly (no instruction-format confound).
REM
REM Notes:
REM   - BASE is pinned to the 1.5B checkpoint explicitly; do NOT reuse the 7B
REM     baseline (70.73% was 7B, NOT comparable to 1.5B).
REM   - 4-bit model load + 164 generations ~10-20 min per run on 3060 12GB;
REM     background run:
REM       start /min cmd /c "run_eval_15b_fim.bat > eval_15b.log 2>&1"
REM   - Steps [2/3] and [3/3] are skipped with a hint if not trained yet.
REM   - Each run's pass@1 is appended to outputs\eval_summary_15b_fim.txt.
REM ==========================================================================

cd /d %~dp0

set HF_ENDPOINT=https://hf-mirror.com
if not defined HF_HOME set HF_HOME=D:\hfcache

set BASE=D:\hfcache\Qwen2.5-Coder-1.5B-Instruct
set CKPT500=outputs\sft_15b_magicoder_8k\checkpoint-500
set ADAPTER=outputs\sft_15b_magicoder_8k\lora
set SUMMARY=outputs\eval_summary_15b_fim.txt
copy /y nul %SUMMARY% >nul

REM [1/3] 1.5B FIM baseline (anchor; run once and reuse across experiments)
call :run_one "[1/3] 1.5B FIM baseline" none outputs\code_samples_fim_baseline_15b.jsonl

REM [2/3] trained 8k checkpoint-500
if not exist %CKPT500% (
  echo [skip] checkpoint not found: %CKPT500%
  echo         train first: python src\train\sft_qlora.py --protocol fim --max_samples 8000 --output_dir outputs\sft_15b_magicoder_8k
) else (
  call :run_one "[2/3] SFT 1.5B 8k ckpt-500" %CKPT500% outputs\code_samples_fim_sft_15b_8k_ckpt500.jsonl
)

REM [3/3] trained 8k LoRA (final)
if not exist %ADAPTER% (
  echo [skip] adapter not found: %ADAPTER%
  echo         train first: python src\train\sft_qlora.py --protocol fim --max_samples 8000 --output_dir outputs\sft_15b_magicoder_8k
) else (
  call :run_one "[3/3] SFT 1.5B 8k LoRA" %ADAPTER% outputs\code_samples_fim_sft_15b_8k.jsonl
)

:summary
echo.
echo ==================== Summary (pass@1, FIM mode, 1.5B) ====================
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
  python src\eval\eval_code.py --mode fim --base %BASE% --out %out%
) else (
  python src\eval\eval_code.py --mode fim --base %BASE% --adapter %adapter% --out %out%
)
>>%SUMMARY% echo %label%
python src\eval\score_code.py %out% > outputs\_tmp.txt
type outputs\_tmp.txt
type outputs\_tmp.txt >> %SUMMARY%
>>%SUMMARY% echo.
goto :eof
