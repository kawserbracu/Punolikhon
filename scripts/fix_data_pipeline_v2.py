"""
Improved Data Pipeline Fix Script v2
====================================
Fixes:
1. d1: The annotation file has different image IDs than detection file. 
   Need to match annotations properly and rebuild detection_all.json
2. d5/d6: Use r0_X/t0_X pattern for rectangle/textarea pairing
"""
import json
from pathlib import Path
from collections import defaultdict
import re

BASE_DIR = Path('stupid_again')
SPLITS_DIR = BASE_DIR / 'splits'
ANNOTATIONS_DIR = BASE_DIR / 'annotations'

def normalize_bbox_ls(value):
    """Convert Label Studio percentage coords to normalized [x1, y1, x2, y2]."""
    x = value['x'] / 100.0
    y = value['y'] / 100.0
    w = value['width'] / 100.0
    h = value['height'] / 100.0
    return [x, y, x + w, y + h]

def fix_d1_rebuild():
    """Rebuild d1 detection_all.json from original annotations."""
    print("\n" + "="*60)
    print("FIXING D1 - REBUILDING FROM ANNOTATIONS")
    print("="*60)
    
    # Load annotations - d1 uses flat format with transcription array
    ann_file = ANNOTATIONS_DIR / 'd1_annotations.json'
    annotations = json.load(open(ann_file, 'r', encoding='utf-8'))
    print(f"Loaded {len(annotations)} d1 annotations (images)")
    
    # Each annotation entry represents ONE IMAGE with multiple boxes
    items = []
    
    for ann in annotations:
        img_url = ann['image']  # e.g., /data/upload/2/xxx.jpg
        bboxes_raw = ann.get('bbox', [])
        transcription = ann.get('transcription', [])
        
        if not bboxes_raw:
            continue
        
        # Get image dimensions from first bbox
        img_width = bboxes_raw[0].get('original_width', 1000)
        img_height = bboxes_raw[0].get('original_height', 1000)
        
        # Convert boxes
        boxes = []
        for bbox in bboxes_raw:
            # d1 uses percentage coordinates
            x = bbox['x'] / 100.0
            y = bbox['y'] / 100.0
            w = bbox['width'] / 100.0
            h = bbox['height'] / 100.0
            boxes.append([x, y, x + w, y + h])
        
        # Get labels - transcription is a list of text for each bbox
        if isinstance(transcription, list):
            labels = transcription
        else:
            labels = [transcription] if transcription else ['']
        
        # Pad labels if needed
        while len(labels) < len(boxes):
            labels.append('')
        
        items.append({
            'img_path': img_url,
            'img_dimensions': [img_width, img_height],
            'boxes': boxes,
            'labels': labels[:len(boxes)]
        })
    
    # Save
    out_file = SPLITS_DIR / 'd1' / 'detection_all.json'
    out_file.write_text(json.dumps({'items': items}, ensure_ascii=False, indent=2), encoding='utf-8')
    
    total_boxes = sum(len(i['boxes']) for i in items)
    total_labels = sum(1 for i in items for l in i['labels'] if l.strip())
    print(f"d1: Rebuilt {len(items)} images, {total_boxes} boxes, {total_labels} labels")

def fix_d5_d6_labels():
    """Fix d5/d6 using r0_X/t0_X pairing pattern."""
    print("\n" + "="*60)
    print("FIXING D5/D6 LABELS")
    print("="*60)
    
    for ds_name in ['d5', 'd6']:
        ann_file = BASE_DIR / f'{ds_name}_annotations_ls.json'
        if not ann_file.exists():
            print(f"{ds_name}: File not found")
            continue
        
        data = json.load(open(ann_file, 'r', encoding='utf-8'))
        print(f"\n{ds_name}: Processing {len(data)} entries")
        
        items = []
        
        for entry in data:
            # Get image path
            data_field = entry.get('data', {})
            img_url = data_field.get('image', data_field.get('ocr', ''))
            
            if not img_url:
                continue
            
            # Get annotations
            ann_list = entry.get('annotations', [])
            if not ann_list:
                continue
            
            result = ann_list[0].get('result', [])
            
            # Build rect and text maps using r0_X / t0_X pattern
            rect_map = {}  # idx -> rect value
            text_map = {}  # idx -> text
            img_width = None
            img_height = None
            
            for r in result:
                r_id = r.get('id', '')
                r_type = r.get('type', '')
                value = r.get('value', {})
                
                if not img_width and 'original_width' in r:
                    img_width = r['original_width']
                    img_height = r['original_height']
                
                # Match pattern r0_X or t0_X
                match = re.match(r'([rt])0_(\d+)', r_id)
                if match:
                    prefix, idx = match.groups()
                    idx = int(idx)
                    
                    if prefix == 'r' and r_type == 'rectanglelabels':
                        rect_map[idx] = value
                    elif prefix == 't' and r_type == 'textarea':
                        text_list = value.get('text', [])
                        text_map[idx] = text_list[0] if text_list else ''
            
            # Build boxes and labels
            boxes = []
            labels = []
            
            for idx in sorted(rect_map.keys()):
                rect = rect_map[idx]
                if 'x' in rect:
                    bbox = normalize_bbox_ls(rect)
                    boxes.append(bbox)
                    labels.append(text_map.get(idx, ''))
            
            if boxes:
                items.append({
                    'img_path': img_url,
                    'img_dimensions': [img_width or 1000, img_height or 1000],
                    'boxes': boxes,
                    'labels': labels
                })
        
        # Save
        ds_dir = SPLITS_DIR / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        out_file = ds_dir / 'detection_all.json'
        out_file.write_text(json.dumps({'items': items}, ensure_ascii=False, indent=2), encoding='utf-8')
        
        total_boxes = sum(len(i['boxes']) for i in items)
        total_labels = sum(1 for i in items for l in i['labels'] if l.strip())
        print(f"{ds_name}: {len(items)} images, {total_boxes} boxes, {total_labels} labels")

def summary():
    """Print summary of all splits."""
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    
    total_images = 0
    total_boxes = 0
    total_labels = 0
    
    for ds in ['d1', 'd2', 'd3', 'd4', 'd5', 'd6', 'raw']:
        det_file = SPLITS_DIR / ds / 'detection_all.json'
        if det_file.exists():
            data = json.load(open(det_file, 'r', encoding='utf-8'))
            items = data.get('items', [])
            boxes = sum(len(i.get('boxes', [])) for i in items)
            labels = sum(1 for i in items for l in i.get('labels', []) if l.strip())
            print(f"{ds}: {len(items)} images, {boxes} boxes, {labels} labels")
            total_images += len(items)
            total_boxes += boxes
            total_labels += labels
        else:
            print(f"{ds}: No data")
    
    print(f"\nTOTAL: {total_images} images, {total_boxes} boxes, {total_labels} labels")

if __name__ == '__main__':
    fix_d1_rebuild()
    fix_d5_d6_labels()
    summary()
