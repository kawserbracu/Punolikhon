# Hybrid OCR Pipeline (Detection + Recognition)

## Scope
- Datasets: **d1–d6 + raw**
- Preprocessing variants: **original + org2 + clahe** (combined for training/eval)
- Architecture: **Hybrid detection + Hybrid recognition**
- GPU training used throughout

---

## Data Preparation
- Converted images to JPG where needed and normalized paths.
- Converted per-image annotations (d5/d6 formats) to **Label Studio JSON**.
- Combined manifests across variants into:
  - `stupid_again/manifests_combined/detection_{train,val,test}.json`
  - `stupid_again/manifests_combined/recognition_{train,val,test}.json`

---

## Hybrid Detection (DB-style)
**Model:** MobileNetV3‑Small + ResNet bottlenecks + MultiheadAttention + skip connections
- Code: `models/detection_mnv3seg.py`
- Training: `training/train_detection_db_custom.py` (`--backbone hybrid`)
- Eval: `evaluation/evaluate_custom_db.py` (`--backbone hybrid`)

### Results (combined test, 183 images)
- mAP@0.5: **0.7438**
- Precision@0.5: **0.8966**
- Recall@0.5: **0.7955**
- F1@0.5: **0.8431**
- mAP@0.75: **0.0234**

Metrics file:
- `stupid_again/manifests_combined/runs/det_hybrid_combined/detection_eval_custom.json`

---

## Hybrid Recognition (STN + Transformer)
**Model:** STN + MobileNetV3‑Small + ResNet bottlenecks + Transformer Encoder
- Code: `hybrid_model/hybrid_stn_transformer.py`
- Training: `training/train_hybrid_recognition.py`
- Eval: `evaluation/evaluate_recognition.py` (`--model_type hybrid`)

### Results (combined test, 13,152 samples)
- Word Accuracy: **0.1141**
- Character Accuracy: **0.0804**
- CER_mean: **0.8519**
- WER_mean: **0.8520**
- CER_bengali: **0.9349**
- CER_english: **0.4036**

Metrics file:
- `stupid_again/manifests_combined/runs/rec_hybrid_combined_v2/recognition_eval.json`

---

## Commands (for reproducibility)
**Train Detection (Hybrid):**
```
python training/train_detection_db_custom.py --data_dir "<...>\\stupid_again\\manifests_combined" --backbone hybrid --output_name det_hybrid_combined --batch_size 4
```

**Evaluate Detection:**
```
python evaluation/evaluate_custom_db.py --model "<...>\\det_hybrid_combined\\model_best.pt" --backbone hybrid --test_data "<...>\\manifests_combined\\detection_test.json" --output_dir "<...>\\det_hybrid_combined" --mask_threshold 0.35
```

**Train Recognition (Hybrid):**
```
python training/train_hybrid_recognition.py --data_dir "<...>\\stupid_again\\manifests_combined" --vocab_path "<...>\\vocab.json" --output_name rec_hybrid_combined_v2 --batch_size 8 --num_workers 0
```

**Evaluate Recognition:**
```
python evaluation/evaluate_recognition.py --model_path "<...>\\rec_hybrid_combined_v2\\model_best.pt" --test_data "<...>\\recognition_test.json" --vocab_path "<...>\\vocab.json" --output_dir "<...>\\rec_hybrid_combined_v2" --model_type hybrid
```
