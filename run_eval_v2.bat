@echo off
REM ============================================================================
REM BAOCR Evaluation Script
REM ============================================================================
REM Run this after training to evaluate the new model.
REM ============================================================================

cd /d "%~dp0"

echo ============================================================================
echo  Evaluating V2 Enhanced Model
echo ============================================================================

python evaluation/evaluate_recognition_grapheme.py ^
    --model_path "stupid_again/manifests_combined/runs/rec_v2_enhanced/model_best_cer.pt" ^
    --test_data "stupid_again/manifests_combined/recognition_test.json" ^
    --vocab_path "stupid_again/manifests_combined/vocab_grapheme.json" ^
    --output_dir "stupid_again/manifests_combined/runs/rec_v2_enhanced/eval_test" ^
    --model_type hybrid_2_me_v2 ^
    --decode greedy ^
    --skip_empty_gt

echo.
echo ============================================================================
echo Evaluation complete!
echo Results saved to: stupid_again/manifests_combined/runs/rec_v2_enhanced/eval_test/
echo ============================================================================
pause
