@echo off
REM ============================================================================
REM BAOCR Enhanced Training Script - Click to Run!
REM ============================================================================
REM
REM This script trains the V2 model with all accuracy improvements:
REM   - V2 architecture (Pre-LayerNorm, SE blocks, GELU)
REM   - Focal CTC Loss (focuses on hard examples)
REM   - Cosine annealing LR scheduler
REM   - Strong augmentation (morphological, perspective, cutout)
REM   - 6x English upsampling
REM   - Mixed precision (AMP) for RTX 4070 Super
REM   - Gradient accumulation (effective batch size = 32)
REM
REM To resume from interruption: just run this script again!
REM ============================================================================

cd /d "%~dp0"

echo ============================================================================
echo  BAOCR V2 Enhanced Training
echo ============================================================================
echo.
echo Configuration:
echo   - Model: HybridHTR_STN_Transformer_V2
echo   - Loss: Focal CTC (gamma=2.0)
echo   - Scheduler: Cosine Annealing with Warm Restarts
echo   - Batch Size: 16 (effective 32 with grad accum)
echo   - English Upsampling: 6x
echo   - Mixed Precision: Enabled (AMP)
echo.
echo Resume: If training was interrupted, it will auto-resume from last checkpoint.
echo.
echo ============================================================================
echo.

python training/train_hybrid_v2_enhanced.py ^
    --data_dir "stupid_again/manifests_combined" ^
    --vocab_path "stupid_again/manifests_combined/vocab_grapheme.json" ^
    --output_name "rec_v2_enhanced" ^
    --model_variant v2 ^
    --batch_size 16 ^
    --grad_accum 2 ^
    --epochs 50 ^
    --lr 3e-4 ^
    --loss focal ^
    --scheduler cosine ^
    --english_upsample 6.0 ^
    --strong_augment ^
    --amp ^
    --num_workers 4 ^
    --resume auto

echo.
echo ============================================================================
echo Training complete! Check logs at:
echo   stupid_again/manifests_combined/runs/rec_v2_enhanced/
echo ============================================================================
pause
