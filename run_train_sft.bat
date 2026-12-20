@echo off
setlocal
cd /d "%~dp0"

echo [INFO] 全量 SFT 微調 (50k)...
python train_sft.py --epochs 3 --output-dir models/sft
if errorlevel 1 ( echo [ERROR] 訓練失敗 & exit /b 1 )

echo [OK] 完成，模型存至 models/sft
endlocal
