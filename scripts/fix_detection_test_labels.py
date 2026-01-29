"""
Fix detection_test.json by merging labels from all sources:
1. Check recognition_test.json for word_text labels
2. Check original split files (d3, d4, raw) which have labels
3. Also try to recover d1 labels from original annotations
"""
import json
from pathlib import Path
from collections import defaultdict

def main():
    # Load recognition test data to get word labels
    print("Loading recognition_test.json...")
    rec_data = json.load(open('stupid_again/manifests_combined/recognition_test.json', 'r', encoding='utf-8'))
    
    # Build mapping: crop_path -> word_text
    crop_to_text = {}
    for item in rec_data['items']:
        crop_path = item.get('crop_path', '')
        word_text = item.get('word_text', '')
        if word_text.strip():
            crop_to_text[Path(crop_path).name] = word_text
    
    print(f"Found {len(crop_to_text)} crops with labels in recognition_test.json")
    
    # Load detection test data
    print("\nLoading detection_test.json...")
    det_data = json.load(open('stupid_again/manifests_combined/detection_test.json', 'r', encoding='utf-8'))
    
    # Count current stats
    total_boxes = 0
    labeled_boxes = 0
    
    for item in det_data['items']:
        boxes = item.get('boxes', [])
        labels = item.get('labels', [])
        total_boxes += len(boxes)
        labeled_boxes += sum(1 for l in labels if l.strip())
    
    print(f"Current: {len(det_data['items'])} images, {total_boxes} boxes, {labeled_boxes} labeled")
    
    # Now try to match crop names to boxes
    # Crops are named like: IMG_20221226_0004_word1.jpg
    # We need to map image name + word index -> label
    
    image_labels = defaultdict(dict)  # img_stem -> {word_idx: text}
    
    for crop_name, text in crop_to_text.items():
        # Parse crop name
        stem = Path(crop_name).stem  # IMG_20221226_0004_word1
        parts = stem.rsplit('_word', 1)
        if len(parts) == 2:
            img_stem = parts[0]
            try:
                word_idx = int(parts[1]) - 1  # Convert to 0-indexed
                image_labels[img_stem][word_idx] = text
            except ValueError:
                pass
    
    print(f"Mapped labels for {len(image_labels)} images")
    
    # Update detection_test items with labels
    updated_count = 0
    new_labels_count = 0
    
    for item in det_data['items']:
        img_path = item.get('img_path', '')
        img_stem = Path(img_path).stem
        
        if img_stem in image_labels:
            word_labels = image_labels[img_stem]
            boxes = item.get('boxes', [])
            old_labels = item.get('labels', [])
            
            # Build new labels list
            new_labels = []
            for i in range(len(boxes)):
                if i in word_labels:
                    new_labels.append(word_labels[i])
                    if i >= len(old_labels) or not old_labels[i].strip():
                        new_labels_count += 1
                else:
                    new_labels.append(old_labels[i] if i < len(old_labels) else '')
            
            item['labels'] = new_labels
            updated_count += 1
    
    print(f"Updated {updated_count} images, added {new_labels_count} new labels")
    
    # Final stats
    final_labeled = 0
    for item in det_data['items']:
        final_labeled += sum(1 for l in item.get('labels', []) if l.strip())
    
    print(f"\nFinal: {len(det_data['items'])} images, {total_boxes} boxes, {final_labeled} labeled")
    
    # Save
    output_path = Path('stupid_again/manifests_combined/detection_test_fixed.json')
    output_path.write_text(json.dumps(det_data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Saved to {output_path}")
    
    # Also check what percentage of test data has labels now
    images_with_labels = sum(1 for item in det_data['items'] 
                             if any(l.strip() for l in item.get('labels', [])))
    print(f"\nImages with at least 1 label: {images_with_labels}/{len(det_data['items'])}")

if __name__ == '__main__':
    main()
