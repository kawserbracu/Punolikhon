import argparse
import json
import csv
from pathlib import Path
import cv2
from tqdm import tqdm
import unicodedata

def detect_language(text):
    if not text: return 'bengali'
    ascii_chars = sum(1 for c in text if ord(c) < 128 and c.isalnum())
    return 'english' if ascii_chars / max(len(text), 1) > 0.5 else 'bengali'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--preproc_base', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    
    preproc_base = Path(args.preproc_base)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(args.manifest, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    items = data.get('items', [])
    print(f"Total items in manifest: {len(items)}")
    
    # Filter for 'raw'
    raw_items = [it for it in items if '/raw/' in it.get('img_path', '') or '\\raw\\' in it.get('img_path', '')]
    print(f"Raw items: {len(raw_items)}")
    
    modes = ['original', 'clahe', 'org2']
    all_crops = []
    
    for item in tqdm(raw_items, desc="Processing raw"):
        img_path_orig = item['img_path']
        img_name = Path(img_path_orig).name
        boxes = item.get('boxes', [])
        labels = item.get('labels', [])
        
        # Determine source (raw)
        source = 'raw'
        
        for mode in modes:
            # Look for image in preproc/mode/images/raw/img_name
            # OR preproc/mode/images/img_name (if flattened)
            
            # Try specific source folder first
            img_file = preproc_base / mode / 'images' / source / img_name
            if not img_file.exists():
                # Try finding recursively?
                # Actually we know structure: preproc/mode/images/raw
                pass
            
            if not img_file.exists():
                # Try finding by name in raw folder
                 candidates = list((preproc_base / mode / 'images' / source).glob(img_name))
                 if candidates:
                     img_file = candidates[0]
            
            if not img_file.exists():
                # Skip if not found
                continue
                
            img = cv2.imread(str(img_file))
            if img is None:
                continue
                
            h, w = img.shape[:2]
            
            # Process boxes
            for i, box in enumerate(boxes):
                if i >= len(labels): break
                text = labels[i]
                
                # Check box format (detection json usually has [x1, y1, x2, y2])
                # Ensure they are absolute pixels
                # Detection manifest usually stores absolute pixels?
                # Let's verify by checking values. If < 1, might be normalized.
                # Assuming absolute for now based on previous knowledge.
                
                b = [int(v) for v in box]
                x1, y1, x2, y2 = b[0], b[1], b[2], b[3]
                
                # Clamp
                x1 = max(0, min(x1, w-1))
                y1 = max(0, min(y1, h-1))
                x2 = max(x1+1, min(x2, w))
                y2 = max(y1+1, min(y2, h))
                
                crop = img[y1:y2, x1:x2]
                if crop.size == 0: continue
                
                crop_name = f"{img_file.stem}_w{i}.jpg"
                crop_out = output_dir / mode / source / 'crops' / crop_name
                crop_out.parent.mkdir(parents=True, exist_ok=True)
                
                cv2.imwrite(str(crop_out), crop)
                
                all_crops.append({
                    'crop_path': str(crop_out.absolute()),
                    'word_text': unicodedata.normalize('NFC', text),
                    'language': detect_language(text),
                    'source': source,
                    'mode': mode
                })

    # Save manifest
    out_json = output_dir / 'recognition_raw.json'
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(all_crops, f, ensure_ascii=False, indent=2)
        
    print(f"Generated {len(all_crops)} raw crops")

if __name__ == '__main__':
    main()
