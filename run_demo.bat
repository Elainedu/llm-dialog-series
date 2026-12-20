@echo off
setlocal
cd /d "%~dp0"

echo 選擇模式:
echo   1. pretrained  - 原始預訓練模型 (07)
echo   2. sft         - 全量微調 YeungNLP 2epochs (05/08)
echo   3. sft2        - 全量微調 Langboat 5+5epochs (05)
echo   4. qlora       - QLoRA merged (04)
echo.
set /p MODE="輸入模式 (預設 sft): "
if "%MODE%"=="" set MODE=sft

echo [START] python demo.py --mode %MODE%
python demo.py --mode %MODE%
endlocal
