import json
import re

# Get a sample from detection test
det = json.load(open('stupid_again/manifests_combined/detection_test.json', 'r', encoding='utf-8'))
det_items = det.get('items', [])

# Get sample from recognition test
rec = json.load(open('stupid_again/manifests_combined/recognition_test.json', 'r', encoding='utf-8'))
rec_items = rec if isinstance(rec, list) else rec.get('items', [])

print('Finding matches between detection boxes and recognition crops...')

# Build a map from (image_id, word_idx) -> rec item
rec_map = {}
for it in rec_items:
    crop = it.get('crop_path', '')
    m = re.search(r'([a-f0-9\-]+)_word(\d+)\.jpg', crop)
    if m:
        img_id = m.group(1)
        word_idx = int(m.group(2)) - 1
        rec_map[(img_id, word_idx)] = it

print(f'Recognition map has {len(rec_map)} entries')

# Check detection test
matches = 0
mismatches = 0
for det_item in det_items[:10]:
    img_path = det_item.get('img_path', '')
    m = re.search(r'([a-f0-9\-]+)\.jpg', img_path)
    if not m:
        continue
    img_id = m.group(1)
    labels = det_item.get('labels', [])
    for wi, label in enumerate(labels):
        key = (img_id, wi)
        if key in rec_map:
            rec_label = rec_map[key].get('word_text', '')
            if label == rec_label:
                matches += 1
            else:
                mismatches += 1
                if mismatches <= 3:
                    print(f'MISMATCH: det="{label[:30]}" vs rec="{rec_label[:30]}"')

print(f'Matches: {matches}, Mismatches: {mismatches}')
