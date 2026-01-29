"""
Final fix for d5/d6 using flexible rN_X/tN_X pattern matching.
"""
import json
from pathlib import Path
import re

BASE_DIR = Path('stupid_again')
SPLITS_DIR = BASE_DIR / 'splits'

def normalize_bbox_ls(value):
    """Convert Label Studio percentage coords to normalized [x1, y1, x2, y2]."""
    x = value['x'] / 100.0
    y = value['y'] / 100.0
    w = value['width'] / 100.0
    h = value['height'] / 100.0
    return [x, y, x + w, y + h]

def fix_d5_d6():
    """Fix d5/d6 using flexible rN_X/tN_X pairing."""
    print("="*60)
    print("FIXING D5/D6 WITH FLEXIBLE PATTERN")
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
            data_field = entry.get('data', {})
            img_url = data_field.get('image', data_field.get('ocr', ''))
            
            if not img_url:
                continue
            
            ann_list = entry.get('annotations', [])
            if not ann_list:
                continue
            
            result = ann_list[0].get('result', [])
            
            # Build maps using flexible rN_X / tN_X pattern
            rect_map = {}  # (n, x) -> rect value
            text_map = {}  # (n, x) -> text
            img_width = None
            img_height = None
            
            for r in result:
                r_id = r.get('id', '')
                r_type = r.get('type', '')
                value = r.get('value', {})
                
                if not img_width and 'original_width' in r:
                    img_width = r['original_width']
                    img_height = r['original_height']
                
                # Match pattern rN_X or tN_X (any N value)
                match = re.match(r'([rt])(\d+)_(\d+)', r_id)
                if match:
                    prefix, n, x = match.groups()
                    key = (int(n), int(x))
                    
                    if prefix == 'r' and r_type == 'rectanglelabels':
                        rect_map[key] = value
                    elif prefix == 't' and r_type == 'textarea':
                        text_list = value.get('text', [])
                        text_map[key] = text_list[0] if text_list else ''
            
            # Build boxes and labels - rectangles and texts should have matching keys
            boxes = []
            labels = []
            
            for key in sorted(rect_map.keys()):
                rect = rect_map[key]
                if 'x' in rect:
                    bbox = normalize_bbox_ls(rect)
                    boxes.append(bbox)
                    labels.append(text_map.get(key, ''))
            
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
    fix_d5_d6()
    summary()
