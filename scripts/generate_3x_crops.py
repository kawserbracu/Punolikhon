"""
Generate 3x GT Crops from Original + CLAHE + ORG2
==================================================
Creates word crops using GT annotations from all 3 preprocessed versions.
"""
import argparse
import json
import csv
from pathlib import Path
from typing import Dict, List, Any
import cv2
from tqdm import tqdm
import unicodedata


def load_labelstudio_annotations(json_path: Path) -> List[Dict[str, Any]]:
    """Load Label Studio format annotations."""
    data = json.loads(json_path.read_text(encoding='utf-8'))
    if isinstance(data, list):
        return data
    return data.get('items', [])


def extract_boxes_and_texts(task: Dict[str, Any], img_w: int, img_h: int) -> List[Dict[str, Any]]:
    """Extract bounding boxes and texts from annotation task (handles both formats)."""
    results = []
    
    # Format 3: Flat format with parallel lists (d1)
    if 'bbox' in task and 'transcription' in task:
        bbox_list = task.get('bbox', [])
        text_list = task.get('transcription', [])
        
        # Check if bbox is a list of dicts (d1 style)
        if bbox_list and isinstance(bbox_list, list) and len(bbox_list) > 0 and isinstance(bbox_list[0], dict):
            # Parallel lists mode
            for i, box_dict in enumerate(bbox_list):
                x_pct = box_dict.get('x', 0)
                y_pct = box_dict.get('y', 0)
                w_pct = box_dict.get('width', 0)
                h_pct = box_dict.get('height', 0)
                
                # Convert percent to absolute
                x1 = int(round(x_pct * img_w / 100))
                y1 = int(round(y_pct * img_h / 100))
                x2 = int(round((x_pct + w_pct) * img_w / 100))
                y2 = int(round((y_pct + h_pct) * img_h / 100))
                
                text = text_list[i] if i < len(text_list) else ""
                results.append({
                    'box': [x1, y1, x2, y2],
                    'text': text
                })
            return results
            
        # Format 1: Single box format (older/other datasets)
        elif bbox_list and isinstance(bbox_list, list) and len(bbox_list) == 4 and isinstance(bbox_list[0], (int, float)):
             x1, y1, x2, y2 = bbox_list[0], bbox_list[1], bbox_list[2], bbox_list[3]
             if x2 < x1 or y2 < y1: # xywh -> xyxy
                 x2 = x1 + bbox_list[2]
                 y2 = y1 + bbox_list[3]
             results.append({
                 'box': [int(x1), int(y1), int(x2), int(y2)],
                 'text': str(text_list) if not isinstance(text_list, str) else text_list
             })
             return results
    
    # Format 2: Label Studio nested format (d5, d6)
    annotations = task.get('annotations', [])
    
    # Build id->text map from textarea results
    text_map = {}
    for ann in annotations:
        for r in ann.get('result', []):
            if r.get('type') == 'textarea':
                rid = r.get('id', '')
                text_val = r.get('value', {}).get('text', [''])[0]
                text_map[rid] = text_val
    
    # Extract rectangles
    for ann in annotations:
        for r in ann.get('result', []):
            if r.get('type') == 'rectanglelabels':
                val = r.get('value', {})
                x_pct = val.get('x', 0)
                y_pct = val.get('y', 0)
                w_pct = val.get('width', 0)
                h_pct = val.get('height', 0)
                
                # Convert percent to absolute
                x1 = int(round(x_pct * img_w / 100))
                y1 = int(round(y_pct * img_h / 100))
                x2 = int(round((x_pct + w_pct) * img_w / 100))
                y2 = int(round((y_pct + h_pct) * img_h / 100))
                
                # Get text from paired textarea
                rid = r.get('id', '')
                text = text_map.get(rid, '')
                
                results.append({
                    'box': [x1, y1, x2, y2],
                    'text': text
                })
    
    return results


def crop_and_save(img: any, box: List[int], out_path: Path) -> bool:
    """Crop word from image and save."""
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    
    # Clamp to image bounds
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)
    return True


def detect_language(text: str) -> str:
    """Detect if text is primarily English or Bengali."""
    if not text:
        return 'bengali'
    ascii_chars = sum(1 for c in text if ord(c) < 128 and c.isalnum())
    return 'english' if ascii_chars / max(len(text), 1) > 0.5 else 'bengali'


def process_source(source_name: str, annotations_path: Path, preproc_base: Path, 
                   output_base: Path, modes: List[str]) -> List[Dict[str, Any]]:
    """Process one source (d1, d2, etc.) for all preprocessing modes."""
    print(f"\n=== Processing {source_name} ===")
    
    tasks = load_labelstudio_annotations(annotations_path)
    print(f"  Loaded {len(tasks)} annotation tasks")
    
    all_crops = []
    
    for mode in modes:
        images_dir = preproc_base / mode / 'images' / source_name
        crops_dir = output_base / mode / source_name / 'crops'
        
        if not images_dir.exists():
            print(f"  {mode}: images dir not found, skipping")
            continue
        
        crops_dir.mkdir(parents=True, exist_ok=True)
        mode_crops = 0
        
        for task in tqdm(tasks, desc=f"  {mode}", leave=False):
            # Get image filename - handle both formats
            # Format 1 (d1-d4): 'image' at task root
            # Format 2 (d5-d6): 'image' in task['data']
            img_hint = task.get('image', '')
            if not img_hint:
                data = task.get('data', {})
                img_hint = data.get('image', '') or data.get('img', '')
            if not img_hint:
                continue
            
            # Find image file
            img_name = Path(img_hint).name
            img_path = images_dir / img_name
            
            # Try direct match first
            if not img_path.exists():
                # Try other extensions
                for ext in ['.jpg', '.jpeg', '.png']:
                    alt = images_dir / (Path(img_name).stem + ext)
                    if alt.exists():
                        img_path = alt
                        break
            
            # If still not found, try extracting UUID from Label Studio path
            # e.g., "afae43d4-0de97cd9-f220-4380-a690-838b25d7c1c5.jpg" -> find "0de97cd9-f220-4380-a690-838b25d7c1c5.jpg"
            if not img_path.exists():
                import re
                # Look for UUID pattern in the filename (8-4-4-4-12 format)
                uuid_pattern = r'([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})'
                matches = re.findall(uuid_pattern, img_name.lower())
                if matches:
                    # Try to find file starting with any of the UUIDs found
                    for uuid_match in matches:
                        for ext in ['.jpg', '.jpeg', '.png']:
                            candidate = images_dir / f"{uuid_match}{ext}"
                            if candidate.exists():
                                img_path = candidate
                                break
                        if img_path.exists():
                            break
            
            # If still not found, try robust stem matching (handling hash prefixes)
            # e.g., disk="Unknown-1.jpg", hint="feefbf94-Unknown-1.jpeg"
            if not img_path.exists():
                hint_stem = Path(img_name).stem.lower()
                for disk_file in images_dir.glob("*"):
                    disk_stem = disk_file.stem.lower()
                    if disk_file.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                        continue
                    
                    # Check if disk stem is suffix of hint stem (or vice versa)
                    # e.g. "unknown-1" in "feefbf94-unknown-1" -> True
                    if disk_stem in hint_stem and len(disk_stem) > 3:
                        # Extra check: ensure it ends with it
                        if hint_stem.endswith(disk_stem):
                            img_path = disk_file
                            break
            
            if not img_path.exists():
                continue
            
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            h, w = img.shape[:2]
            boxes_texts = extract_boxes_and_texts(task, w, h)
            
            for idx, bt in enumerate(boxes_texts):
                crop_name = f"{img_path.stem}_word{idx+1}.jpg"
                crop_path = crops_dir / crop_name
                
                if crop_and_save(img, bt['box'], crop_path):
                    text = bt['text']
                    all_crops.append({
                        'crop_path': str(crop_path.absolute()),
                        'word_text': unicodedata.normalize('NFC', text) if text else '',
                        'language': detect_language(text),
                        'source': source_name,
                        'mode': mode
                    })
                    mode_crops += 1
        
        print(f"  {mode}: {mode_crops} crops generated")
    
    return all_crops


def main():
    ap = argparse.ArgumentParser(description='Generate 3x GT crops from preprocessed images')
    ap.add_argument('--preproc_base', type=str, default='stupid_again/preproc',
                    help='Base directory with original/clahe/org2 folders')
    ap.add_argument('--annotations_dir', type=str, default='stupid_again',
                    help='Directory containing annotation JSON files')
    ap.add_argument('--output_base', type=str, default='stupid_again/crops_3x',
                    help='Output directory for crops')
    ap.add_argument('--modes', type=str, default='original,clahe,org2',
                    help='Preprocessing modes to process')
    args = ap.parse_args()
    
    preproc_base = Path(args.preproc_base)
    annotations_dir = Path(args.annotations_dir)
    output_base = Path(args.output_base)
    modes = [m.strip() for m in args.modes.split(',')]
    
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Define annotation files for each source
    source_annotations = {
        'd1': annotations_dir / 'annotations' / 'd1_annotations.json',
        'd2': annotations_dir / 'annotations' / 'd2_annotations.json',
        'd3': annotations_dir / 'annotations' / 'd3_annotations.json',
        'd4': annotations_dir / 'annotations' / 'd4_annotations.json',
        'd5': annotations_dir / 'd5_annotations_ls.json',
        'd6': annotations_dir / 'd6_annotations_ls.json',
    }
    
    all_crops = []
    
    for source, ann_path in source_annotations.items():
        if ann_path.exists():
            crops = process_source(source, ann_path, preproc_base, output_base, modes)
            all_crops.extend(crops)
        else:
            print(f"Skipping {source}: annotations not found at {ann_path}")
    
    # Save combined manifest
    manifest_path = output_base / 'recognition_all.json'
    manifest_path.write_text(json.dumps(all_crops, ensure_ascii=False, indent=2), encoding='utf-8')
    
    # Also save CSV
    csv_path = output_base / 'recognition_all.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['crop_path', 'word_text', 'language', 'source', 'mode'])
        writer.writeheader()
        writer.writerows(all_crops)
    
    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total crops generated: {len(all_crops)}")
    
    # By mode
    from collections import Counter
    mode_counts = Counter(c['mode'] for c in all_crops)
    print("\nBy preprocessing mode:")
    for mode, count in mode_counts.most_common():
        print(f"  {mode}: {count}")
    
    # By source
    source_counts = Counter(c['source'] for c in all_crops)
    print("\nBy source:")
    for src, count in source_counts.most_common():
        print(f"  {src}: {count}")
    
    # By language
    lang_counts = Counter(c['language'] for c in all_crops)
    print("\nBy language:")
    for lang, count in lang_counts.most_common():
        print(f"  {lang}: {count}")
    
    print(f"\nManifest saved to: {manifest_path}")
    print(f"CSV saved to: {csv_path}")


if __name__ == '__main__':
    main()
