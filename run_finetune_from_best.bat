@echo off
REM ============================================================================
REM BAOCR Fine-tune from Current Best Model (83.21%)
REM ============================================================================
REM
REM This script fine-tunes FROM your current best model (83.21% accuracy)
REM using improved training techniques with lower learning rate.
REM
REM IMPORTANT: Uses V1 model architecture to match existing checkpoint!
REM ============================================================================

cd /d "%~dp0"

echo ============================================================================
echo  BAOCR Fine-tune from Best Model (83.21%%)
echo ============================================================================
echo.
echo This will:
echo   1. Start from your current best model (model_best_cer.pt)
echo   2. Use V1 model (same architecture as your 83.21%% model)
echo   3. Apply Focal CTC loss (focus on hard examples)
echo   4. Use 6x English upsampling
echo   5. Fine-tune with lower LR (1e-5) for 30 epochs
echo.
echo ============================================================================
echo.

python training/train_hybrid_v2_enhanced.py ^
    --data_dir "stupid_again/manifests_combined" ^
    --vocab_path "stupid_again/manifests_combined/vocab_grapheme.json" ^
    --output_name "rec_finetune_v3" ^
    --model_variant v1 ^
    --batch_size 16 ^
    --grad_accum 2 ^
    --epochs 30 ^
    --lr 1e-5 ^
    --loss focal ^
    --scheduler cosine ^
    --cosine_t0 5 ^
    --english_upsample 6.0 ^
    --strong_augment ^
    --amp ^
    --num_workers 0 ^
    --resume "stupid_again/manifests_combined/runs/rec_hybrid2_grapheme_finetune_english/model_best_cer.pt"

echo.
echo ============================================================================
echo Fine-tuning complete! Check logs at:
echo   stupid_again/manifests_combined/runs/rec_v2_finetune/
echo ============================================================================
pause
