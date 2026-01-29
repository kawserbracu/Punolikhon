"""
Comprehensive Data Pipeline Fix Script
======================================
Fixes all data issues:
1. d1: Recover labels from original annotations (has transcriptions but not converted)
2. d2: Label Studio format - check and convert
3. d5/d6: Convert Label Studio format to splits
"""
import json
from pathlib import Path
from collections import defaultdict
import os

BASE_DIR = Path('stupid_again')
SPLITS_DIR = BASE_DIR / 'splits'
ANNOTATIONS_DIR = BASE_DIR / 'annotations'

def normalize_bbox(bbox, img_width, img_height):
    """Convert percentage/pixel bbox to normalized [x1, y1, x2, y2]."""
    # Label Studio uses percentage coordinates
    x = bbox['x'] / 100.0
    y = bbox['y'] / 100.0
    w = bbox['width'] / 100.0
    h = bbox['height'] / 100.0
    return [x, y, x + w, y + h]

def fix_d1_labels():
    """Fix d1: has transcriptions but labels not converted."""
    print("\n" + "="*60)
    print("FIXING D1 LABELS")
    print("="*60)
    
    # Load original annotations
    ann_file = ANNOTATIONS_DIR / 'd1_annotations.json'
    annotations = json.load(open(ann_file, 'r', encoding='utf-8'))
    print(f"Loaded {len(annotations)} d1 annotations")
    
    # Group by image
    image_annotations = defaultdict(list)
    for ann in annotations:
        img_path = ann['image']  # e.g., /data/upload/2/xxx.jpg
        img_name = Path(img_path).stem
        image_annotations[img_name].append(ann)
    
    print(f"Found {len(image_annotations)} unique images")
    
    # Load existing detection_all.json
    det_file = SPLITS_DIR / 'd1' / 'detection_all.json'
    det_data = json.load(open(det_file, 'r', encoding='utf-8'))
    
    # Match and update labels
    updated = 0
    for item in det_data['items']:
        img_path = item['img_path']
        img_stem = Path(img_path).stem
        
        if img_stem in image_annotations:
            anns = image_annotations[img_stem]
            # Get transcriptions in order
            transcriptions = []
            for ann in anns:
                trans = ann.get('transcription', '')
                if isinstance(trans, list):
                    trans = ' '.join(trans) if trans else ''
                transcriptions.append(trans if trans else '')
            
            # Update labels
            if len(transcriptions) == len(item.get('boxes', [])):
                item['labels'] = transcriptions
                updated += 1
            else:
                print(f"  Warning: {img_stem} has {len(transcriptions)} transcriptions but {len(item.get('boxes',[]))} boxes")
    
    # Save updated
    det_file.write_text(json.dumps(det_data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Updated {updated} images with labels")
    
    # Verify
    total_labels = sum(1 for i in det_data['items'] for l in i.get('labels', []) if l.strip())
    print(f"Total non-empty labels in d1: {total_labels}")

def fix_d2_data():
    """Fix d2: Check Label Studio format and convert."""
    print("\n" + "="*60)
    print("FIXING D2 DATA")
    print("="*60)
    
    # Load d2 annotations
    ann_file = ANNOTATIONS_DIR / 'd2_annotations.json'
    annotations = json.load(open(ann_file, 'r', encoding='utf-8'))
    print(f"Loaded {len(annotations)} d2 annotation entries")
    
    # Check format
    items = []
    for ann in annotations:
        # Label Studio format
        data = ann.get('data', {})
        img_url = data.get('image', data.get('ocr', ''))
        
        if not img_url:
            continue
        
        # Get annotations
        ann_list = ann.get('annotations', [])
        if not ann_list:
            continue
        
        # First annotation result
        result = ann_list[0].get('result', [])
        
        boxes = []
        labels = []
        img_width = None
        img_height = None
        
        for r in result:
            if r.get('type') == 'rectanglelabels' or r.get('type') == 'textarea':
                value = r.get('value', {})
                
                # Get image dimensions
                if not img_width:
                    img_width = r.get('original_width', 1000)
                    img_height = r.get('original_height', 1000)
                
                # Rectangle with text
                if 'x' in value:
                    bbox = normalize_bbox(value, img_width, img_height)
                    boxes.append(bbox)
                    
                    # Get text from textarea annotation
                    text = ''
                    for r2 in result:
                        if r2.get('type') == 'textarea' and r2.get('id') == r.get('id'):
                            text_list = r2.get('value', {}).get('text', [])
                            text = text_list[0] if text_list else ''
                            break
                    labels.append(text)
        
        if boxes:
            items.append({
                'img_path': img_url,
                'img_dimensions': [img_width, img_height],
                'boxes': boxes,
                'labels': labels
            })
    
    print(f"Converted {len(items)} images from d2")
    
    if items:
        # Create d2 split directory
        d2_dir = SPLITS_DIR / 'd2'
        d2_dir.mkdir(parents=True, exist_ok=True)
        
        # Save
        out_file = d2_dir / 'detection_all.json'
        out_file.write_text(json.dumps({'items': items}, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f"Saved to {out_file}")
        
        total_boxes = sum(len(i['boxes']) for i in items)
        total_labels = sum(1 for i in items for l in i['labels'] if l.strip())
        print(f"Total: {len(items)} images, {total_boxes} boxes, {total_labels} labels")
    else:
        print("No valid items found in d2")

def convert_label_studio_format(data, dataset_name):
    """Convert Label Studio JSON format to detection format."""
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
        
        # First annotation
        result = ann_list[0].get('result', [])
        
        boxes = []
        labels = []
        img_width = None
        img_height = None
        
        # First pass: collect all rectangles and their IDs
        rect_by_id = {}
        text_by_id = {}
        
        for r in result:
            r_type = r.get('type', '')
            r_id = r.get('id', '')
            value = r.get('value', {})
            
            if not img_width and 'original_width' in r:
                img_width = r['original_width']
                img_height = r['original_height']
            
            if r_type == 'rectanglelabels':
                if 'x' in value:
                    rect_by_id[r_id] = value
            elif r_type == 'textarea':
                text_list = value.get('text', [])
                if text_list:
                    # Match to parent via 'parentID' or same-id linking
                    parent_id = r.get('parentID', r_id)
                    text_by_id[parent_id] = text_list[0]
        
        # Build boxes and labels
        for r_id, rect in rect_by_id.items():
            if img_width:
                bbox = normalize_bbox(rect, img_width, img_height)
                boxes.append(bbox)
                labels.append(text_by_id.get(r_id, ''))
        
        if boxes:
            items.append({
                'img_path': img_url,
                'img_dimensions': [img_width or 1000, img_height or 1000],
                'boxes': boxes,
                'labels': labels
            })
    
    return items

def convert_d5_d6():
    """Convert d5 and d6 from Label Studio format."""
    print("\n" + "="*60)
    print("CONVERTING D5 AND D6")
    print("="*60)
    
    for ds_name in ['d5', 'd6']:
        ann_file = BASE_DIR / f'{ds_name}_annotations_ls.json'
        if not ann_file.exists():
            print(f"{ds_name}: File not found")
            continue
        
        data = json.load(open(ann_file, 'r', encoding='utf-8'))
        print(f"\n{ds_name}: Loaded {len(data)} entries")
        
        items = convert_label_studio_format(data, ds_name)
        print(f"{ds_name}: Converted {len(items)} images")
        
        if items:
            # Create split directory
            ds_dir = SPLITS_DIR / ds_name
            ds_dir.mkdir(parents=True, exist_ok=True)
            
            # Save
            out_file = ds_dir / 'detection_all.json'
            out_file.write_text(json.dumps({'items': items}, ensure_ascii=False, indent=2), encoding='utf-8')
            print(f"{ds_name}: Saved to {out_file}")
            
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
    fix_d1_labels()
    fix_d2_data()
    convert_d5_d6()
    summary()
