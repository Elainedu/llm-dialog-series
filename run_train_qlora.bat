@echo off
setlocal
cd /d "%~dp0"

echo [INFO] QLoRA 微調 (100k)...
python train_qlora.py ^
    --target-modules query_key_value ^
    --lora-r 8 ^
    --lora-alpha 32 ^
    --lr 5e-5 ^
    --epochs 1 ^
    --adapter-out models/qlora-adapter ^
    --merged-out models/qlora-merged ^
    --merge-after-train
if errorlevel 1 ( echo [ERROR] 訓練失敗 & exit /b 1 )

echo [OK] 完成，adapter 存至 models/qlora-adapter，merged 存至 models/qlora-merged
endlocal
