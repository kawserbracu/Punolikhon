import json
import random
from pathlib import Path
from collections import defaultdict
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', nargs='+', required=True, help='Input JSON manifest files')
    parser.add_argument('--output_dir', required=True, help='Output directory for splits')
    parser.add_argument('--train_ratio', type=float, default=0.8)
    parser.add_argument('--val_ratio', type=float, default=0.1)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Load all crops
    all_items = []
    print("Loading manifests...")
    for inp in args.inputs:
        path = Path(inp)
        if not path.exists():
            print(f"Warning: {path} not found")
            continue
        with open(path, 'r', encoding='utf-8') as f:
            items = json.load(f)
            all_items.extend(items)
            
    print(f"Total items loaded: {len(all_items)}")
    
    # 2. Group by Image ID to prevent leakage
    # Image ID = source + filename (without _wordX suffix)
    # crop_path ends with: /source/crops/filename_wordX.jpg
    # Actually, filename might be "UUID.jpg" or "UUID_wordX.jpg"
    # `generate_3x_crops.py`: crop_name = f"{img_path.stem}_word{idx+1}.jpg"
    
    items_by_image = defaultdict(list)
    
    for item in all_items:
        p = Path(item['crop_path'])
        filename = p.name
        # Remove _w{i}.jpg or _word{i}.jpg suffix to get original image stem
        stem = p.stem
        if '_word' in stem:
            orig_stem = stem.rsplit('_word', 1)[0]
        elif '_w' in stem and stem.rsplit('_w', 1)[1].isdigit():
             orig_stem = stem.rsplit('_w', 1)[0]
        else:
            orig_stem = stem # Fallback
            
        source = item.get('source', 'unknown')
        img_id = f"{source}/{orig_stem}"
        items_by_image[img_id].append(item)
        
    img_ids = list(items_by_image.keys())
    print(f"Total unique source images: {len(img_ids)}")
    
    # 3. Split Image IDs
    random.shuffle(img_ids)
    n = len(img_ids)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    
    train_ids = set(img_ids[:n_train])
    val_ids = set(img_ids[n_train:n_train+n_val])
    test_ids = set(img_ids[n_train+n_val:])
    
    print(f"Split counts (images): Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
    
    # 4. Flatten back to items
    train_items, val_items, test_items = [], [], []
    
    for img_id, items in items_by_image.items():
        if img_id in train_ids:
            train_items.extend(items)
        elif img_id in val_ids:
            val_items.extend(items)
        else:
            test_items.extend(items)
            
    print(f"Split counts (crops): Train={len(train_items)}, Val={len(val_items)}, Test={len(test_items)}")
    
    # 5. Save
    def save(name, data):
        p = output_dir / f"recognition_{name}.json"
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved {p}")

    save('train_3x', train_items)
    save('val_3x', val_items)
    save('test_3x', test_items)
    
    # Save a small debug file for inspection
    save('train_3x_sample', train_items[:100])

if __name__ == '__main__':
    main()
