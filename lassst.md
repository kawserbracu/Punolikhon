# BAOCR Central Paths

This file defines the canonical dataset/model/output paths used by training, evaluation, and inference scripts.

Update the values in the JSON below to match your machine. All paths may be absolute or relative to the project root.

```json
{
  "project_root": "c:/Users/T2510600/Downloads/BAOCR",

  "data_root": "stupid_again/manifests_combined",
  "vocab_grapheme": "stupid_again/manifests_combined/vocab_grapheme.json",

  "runs_root": "stupid_again/manifests_combined/runs",

  "detection": {
    "train_json": "stupid_again/manifests_combined/detection_train.json",
    "val_json": "stupid_again/manifests_combined/detection_val.json",
    "test_json": "stupid_again/manifests_combined/detection_test.json",
    "test_labeled_json": "stupid_again/manifests_combined/detection_test_labeled_only.json",
    "model_checkpoint": "stupid_again/manifests_combined/runs/det_hybrid_combined/checkpoint_best.pt",
    "mask_threshold": 0.35,
    "backbone": "hybrid"
  },

  "recognition": {
    "train_json": "stupid_again/manifests_combined/recognition_train.json",
    "val_json": "stupid_again/manifests_combined/recognition_val.json",
    "test_json": "stupid_again/manifests_combined/recognition_test.json",
    "model_checkpoint": "stupid_again/manifests_combined/runs/rec_v2_enhanced/model_best_cer.pt",
    "model_type": "hybrid_2_me",
    "decode": "greedy",
    "beam_width": 1
  },

  "e2e": {
    "images_dir": "stupid_again/splits/d1/images",
    "output_dir": "stupid_again/manifests_combined/runs/last_test"
  }
}
```
