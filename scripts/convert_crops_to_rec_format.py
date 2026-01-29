"""
Convert E2E crop manifest to recognition test format compatible with evaluate_recognition_grapheme.py
"""
import json
from pathlib import Path

# Load crop manifest from Stage 1
manifest = json.load(open('stupid_again/manifests_combined/runs/last_test/e2e_crops/crop_manifest.json', encoding='utf-8'))
crops = manifest['crops']

print(f"Converting {len(crops)} crops to recognition format...")

# Convert to recognition format
rec_items = []
for c in crops:
    rec_items.append({
        'crop_path': c['crop_path'],
        'word_text': c['gt_text']
    })

# Save
out_path = Path('stupid_again/manifests_combined/runs/last_test/e2e_crops/recognition_test_e2e.json')
out_path.write_text(json.dumps({'items': rec_items}, ensure_ascii=False, indent=2), encoding='utf-8')
print(f"Saved to {out_path}")
print(f"Total items: {len(rec_items)}")
