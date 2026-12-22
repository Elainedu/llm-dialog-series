@echo off
setlocal
cd /d "%~dp0"

echo 選擇模式:
echo   1. pretrained  - 原始預訓練模型 (07)
echo   2. sft         - 全量微調 Langboat 2epochs (05/08)
echo   3. sft2        - 全量微調 Langboat 5+5epochs (05)
echo   4. qlora       - QLoRA merged (04)
echo   5. qlora_adapter - QLoRA base + adapter (04)
echo.
set /p MODE="輸入模式名稱或編號 (預設 sft): "
if "%MODE%"=="" set MODE=sft
if "%MODE%"=="1" set MODE=pretrained
if "%MODE%"=="2" set MODE=sft
if "%MODE%"=="3" set MODE=sft2
if "%MODE%"=="4" set MODE=qlora
if "%MODE%"=="5" set MODE=qlora_adapter

echo [START] python demo.py --mode %MODE%
python demo.py --mode %MODE%
endlocal
