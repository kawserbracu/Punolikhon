import json
from pathlib import Path
import re

def check_match(source, ann_path, img_dir):
    print(f"\n--- Checking {source} ---")
    if not ann_path.exists():
        print(f"Annotation file not found: {ann_path}")
        return
    
    data = json.load(open(ann_path, 'r', encoding='utf-8'))
    print(f"Annotation count: {len(data)}")
    
    img_files = list(img_dir.glob("*"))
    print(f"Image files in directory: {len(img_files)}")
    if img_files:
        print(f"Sample file on disk: {img_files[0].name}")
    
    # Check first few annotations
    found_count = 0
    for i, task in enumerate(data[:5]):
        img_hint = task.get('image', '')
        if not img_hint and 'data' in task:
            img_hint = task.get('data', {}).get('image', '')
        
        print(f"Task {i} hint: {img_hint}")
        
        # Try finding it
        img_name = Path(img_hint).name
        candidates = [
            img_dir / img_name,
            img_dir / (Path(img_name).name),
        ]
        
        # UUID matching
        uuid_pattern = r'([a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})'
        matches = re.findall(uuid_pattern, img_name.lower())
        if matches:
            for m in matches:
                candidates.append(img_dir / f"{m}.jpg")
                candidates.append(img_dir / f"{m}.png")
        
        found = False
        for c in candidates:
            if c.exists():
                print(f"  MATCH FOUND: {c.name}")
                found = True
                found_count += 1
                break
        
        if not found:
            print(f"  NO MATCH found. Checked: {[c.name for c in candidates]}")

check_match('d2', Path('stupid_again/annotations/d2_annotations.json'), Path('stupid_again/preproc/original/images/d2'))
check_match('d3', Path('stupid_again/annotations/d3_annotations.json'), Path('stupid_again/preproc/original/images/d3'))
