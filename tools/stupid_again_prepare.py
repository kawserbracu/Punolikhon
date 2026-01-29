import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2

# Allow running as a script without package context
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.convert_dataset import (
    convert_detection,
    convert_recognition,
    split_by_images,
    save_split_detection,
    save_split_recognition,
)


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def convert_images_to_jpg(src_dir: Path, dst_dir: Path) -> int:
    """Convert every image under src_dir (non-recursive) to .jpg in dst_dir, preserving stem."""
    ensure_dir(dst_dir)
    written = 0
    for p in src_dir.iterdir():
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        out = dst_dir / f"{p.stem}.jpg"
        cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        written += 1
    return written


def load_raw_detection(raw_json_dir: Path, images_dir: Path) -> List[Dict[str, Any]]:
    """Parse per-image JSONs (LabelMe/LabelStudio style) into detection items."""
    det_items: List[Dict[str, Any]] = []

    def find_image(jstem: str, hint: str | None) -> Path | None:
        candidates = []
        if hint:
            candidates.append(images_dir / Path(hint).name)
        candidates.append(images_dir / f"{jstem}.jpg")
        for ext in IMAGE_EXTS:
            candidates.append(images_dir / f"{jstem}{ext}")
        for c in candidates:
            if c.exists():
                return c
        # case-insensitive scan
        for p in images_dir.iterdir():
            if p.is_file() and p.stem.lower() == jstem.lower():
                return p
        return None

    for jf in sorted(raw_json_dir.glob('*.json')):
        try:
            data = json.loads(jf.read_text(encoding='utf-8'))
        except Exception:
            continue
        img_name = data.get('imagePath') or ''
        iw = int(float(data.get('imageWidth') or 0))
        ih = int(float(data.get('imageHeight') or 0))
        img_path = find_image(jf.stem, img_name)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        if ih <= 0 or iw <= 0:
            ih, iw = img.shape[:2]
        shapes = data.get('shapes') or []
        boxes_norm: List[List[float]] = []
        labels: List[str] = []
        for sh in shapes:
            pts = sh.get('points') or []
            if len(pts) < 2:
                continue
            x1, y1 = pts[0]
            x2, y2 = pts[1]
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            if (x2 - x1) < 2 or (y2 - y1) < 2:
                continue
            boxes_norm.append([x1 / iw, y1 / ih, x2 / iw, y2 / ih])
            labels.append(sh.get('label') or '')
        if not boxes_norm:
            continue
        det_items.append({
            'img_path': str(img_path.resolve()),
            'img_dimensions': (ih, iw),
            'boxes': boxes_norm,
            'labels': labels,
        })
    return det_items


def copy_jsons(src_dir: Path, dst_dir: Path) -> None:
    ensure_dir(dst_dir)
    for p in src_dir.glob('*.json'):
        shutil.copy2(p, dst_dir / p.name)


def run_preprocess(images_root: Path, out_root: Path) -> None:
    ensure_dir(out_root)
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / 'data' / 'preprocess.py'),
        '--input_dir', str(images_root),
        '--output_base', str(out_root),
    ]
    print('>>>', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description='Full data prep for "stupid_again": convert to JPG, convert annotations, split, and preprocess variants.')
    ap.add_argument('--src_root', type=str, required=True, help='Root with d1..d4 folders, raw folder, and d*_annotations.json files')
    ap.add_argument('--out_root', type=str, default=str(PROJECT_ROOT / 'stupid_again'), help='Destination root for prepared data')
    ap.add_argument('--train_ratio', type=float, default=0.7)
    ap.add_argument('--val_ratio', type=float, default=0.15)
    ap.add_argument('--skip_preprocess', action='store_true', help='Skip generating original/org2/clahe/clahe_org2/highboost variants')
    args = ap.parse_args()

    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    images_root = out_root / 'images'
    annotations_root = out_root / 'annotations'
    splits_root = out_root / 'splits'
    vocab_path = out_root / 'vocab.json'

    ensure_dir(out_root)
    ensure_dir(images_root)
    ensure_dir(annotations_root)
    ensure_dir(splits_root)

    det_all: List[Dict[str, Any]] = []
    rec_all: List[Dict[str, Any]] = []

    # Handle d1..d4 Label Studio exports
    for split in ('d1', 'd2', 'd3', 'd4'):
        img_src = src_root / split
        ann_src = src_root / f'{split}_annotations.json'
        if not img_src.exists() or not ann_src.exists():
            continue
        img_dst = images_root / split
        written = convert_images_to_jpg(img_src, img_dst)
        print(f"[{split}] converted {written} images to JPG at {img_dst}")
        ann_dst = annotations_root / ann_src.name
        shutil.copy2(ann_src, ann_dst)

        out_dir = splits_root / split
        ensure_dir(out_dir)
        det_items = convert_detection(ann_dst, img_dst, out_dir)
        rec_items = convert_recognition(det_items, out_dir, vocab_path)
        det_all.extend(det_items)
        rec_all.extend(rec_items)
        print(f"[{split}] detection items: {len(det_items)}, recognition crops: {len(rec_items)}")

    # Handle RAW per-image JSONs
    raw_src = src_root / 'raw'
    if raw_src.exists() and raw_src.is_dir():
        raw_dst = images_root / 'raw'
        written = convert_images_to_jpg(raw_src, raw_dst)
        print(f"[raw] converted {written} images to JPG at {raw_dst}")
        raw_json_dst = annotations_root / 'raw'
        copy_jsons(raw_src, raw_json_dst)
        raw_det_items = load_raw_detection(raw_json_dst, raw_dst)
        raw_out_dir = splits_root / 'raw'
        ensure_dir(raw_out_dir)
        (raw_out_dir / 'detection_all.json').write_text(json.dumps({'items': raw_det_items}, ensure_ascii=False, indent=2), encoding='utf-8')
        raw_rec_items = convert_recognition(raw_det_items, raw_out_dir, vocab_path)
        det_all.extend(raw_det_items)
        rec_all.extend(raw_rec_items)
        print(f"[raw] detection items: {len(raw_det_items)}, recognition crops: {len(raw_rec_items)}")

    if not det_all:
        raise SystemExit('No detection items were created; check your src_root paths.')

    # Global split
    train_det, val_det, test_det = split_by_images(det_all, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=42)
    save_split_detection(train_det, val_det, test_det, out_root)
    save_split_recognition(rec_all, train_det, val_det, test_det, out_root)
    print(f"Splits saved under {out_root} (train/val/test)")

    # Preprocess variants (original/org2/clahe/clahe_org2/highboost) all to JPG
    if not args.skip_preprocess:
        run_preprocess(images_root, out_root / 'preproc')
        print(f"Preprocessed variants written to {out_root / 'preproc'}")
    else:
        print('Skipping preprocessing per flag --skip_preprocess')

    print('Done. Prepared data root:', out_root)


if __name__ == '__main__':
    main()
