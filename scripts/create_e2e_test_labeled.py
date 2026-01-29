"""
Filter detection_test.json to only include images with non-empty text labels.
Creates a new detection_test_labeled.json for proper E2E evaluation.
"""
import json
from pathlib import Path

def main():
    # Load the detection test data
    det_test_path = Path("stupid_again/manifests_combined/detection_test.json")
    rec_test_path = Path("stupid_again/manifests_combined/recognition_test.json")
    
    print("Loading detection test data...")
    det_data = json.loads(det_test_path.read_text(encoding='utf-8'))
    
    print("Loading recognition test data...")
    rec_data = json.loads(rec_test_path.read_text(encoding='utf-8'))
    
    # Build a mapping from crop_path to word_text
    crop_to_text = {}
    for item in rec_data['items']:
        crop_path = item.get('crop_path', '')
        word_text = item.get('word_text', '')
        if word_text.strip():
            crop_to_text[crop_path] = word_text
    
    print(f"Found {len(crop_to_text)} crops with non-empty text labels")
    
    # Now map back to images - extract image ID from crop path
    # Crop paths look like: .../crops/IMG_20221226_0004_word1.jpg
    # We need to find which images have labeled words
    image_word_labels = {}  # img_path -> {word_idx: text}
    
    for crop_path, word_text in crop_to_text.items():
        # Extract the base image name
        crop_file = Path(crop_path).stem  # e.g., IMG_20221226_0004_word1
        parts = crop_file.rsplit('_word', 1)
        if len(parts) == 2:
            img_base = parts[0]  # e.g., IMG_20221226_0004
            word_idx = int(parts[1]) - 1  # Convert to 0-indexed
            
            if img_base not in image_word_labels:
                image_word_labels[img_base] = {}
            image_word_labels[img_base][word_idx] = word_text
    
    print(f"Found {len(image_word_labels)} unique images with labeled words")
    
    # Filter detection items and add labels
    filtered_items = []
    total_words_with_labels = 0
    
    for item in det_data['items']:
        img_path = item.get('img_path', '')
        img_stem = Path(img_path).stem
        
        if img_stem in image_word_labels:
            word_labels = image_word_labels[img_stem]
            boxes = item.get('boxes', [])
            labels = item.get('labels', [])
            
            # Update labels with actual text
            new_labels = []
            labeled_count = 0
            for i in range(len(boxes)):
                if i in word_labels:
                    new_labels.append(word_labels[i])
                    labeled_count += 1
                else:
                    new_labels.append(labels[i] if i < len(labels) else '')
            
            if labeled_count > 0:
                new_item = item.copy()
                new_item['labels'] = new_labels
                filtered_items.append(new_item)
                total_words_with_labels += labeled_count
    
    print(f"\nFiltered to {len(filtered_items)} images with {total_words_with_labels} labeled words")
    
    # Save the filtered data
    output_path = Path("stupid_again/manifests_combined/detection_test_labeled.json")
    output_data = {'items': filtered_items}
    output_path.write_text(json.dumps(output_data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Saved to {output_path}")
    
    # Print sample
    if filtered_items:
        sample = filtered_items[0]
        print(f"\nSample image: {Path(sample['img_path']).name}")
        print(f"  Boxes: {len(sample['boxes'])}")
        non_empty = [l for l in sample['labels'] if l.strip()]
        print(f"  Non-empty labels: {len(non_empty)}")
        if non_empty:
            print(f"  Sample labels: {non_empty[:5]}")

if __name__ == '__main__':
    main()
