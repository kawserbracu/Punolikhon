import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def find_image(images_dir: Path, stem: str) -> Optional[Path]:
    # Try common extensions
    for ext in IMAGE_EXTS:
        cand = images_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    # Case-insensitive scan
    for p in images_dir.iterdir():
        if p.is_file() and p.stem.lower() == stem.lower():
            return p
    return None


def to_percent_box(box: List[float], iw: int, ih: int) -> Dict[str, float]:
    # Incoming box assumed [x, y, width, height] in absolute pixels
    x, y, w, h = box
    return {
        "x": float(x) / max(1, iw) * 100.0,
        "y": float(y) / max(1, ih) * 100.0,
        "width": float(w) / max(1, iw) * 100.0,
        "height": float(h) / max(1, ih) * 100.0,
        "rotation": 0.0,
    }


def convert_folder(images_dir: Path, annotations_dir: Path, out_ls_json: Path, out_images_dir: Path) -> None:
    ensure_dir(out_images_dir)
    tasks: List[Dict[str, Any]] = []
    for idx, ann_path in enumerate(sorted(annotations_dir.glob("*_annotations.json"))):
        try:
            data = json.loads(ann_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        stem = ann_path.name.replace("_annotations.json", "")
        img_src = find_image(images_dir, stem)
        if img_src is None:
            continue
        img = cv2.imread(str(img_src))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        # Save/convert to jpg in output dir
        img_out = out_images_dir / f"{stem}.jpg"
        cv2.imwrite(str(img_out), img)

        anns = data.get("annotations") or []
        results = []
        for j, a in enumerate(anns):
            box = a.get("bbox") or []
            if len(box) < 4:
                continue
            val = to_percent_box(box, iw, ih)
            rect_id = f"r{idx}_{j}"
            # Rectangle
            results.append({
                "id": rect_id,
                "type": "rectanglelabels",
                "value": val,
                "origin": "manual",
                "from_name": "bbox",
                "to_name": "image",
                "image_rotation": 0,
                "original_width": iw,
                "original_height": ih,
                "rectanglelabels": ["text"],
            })
            # Text linked to rectangle
            results.append({
                "id": f"t{idx}_{j}",
                "type": "textarea",
                "value": {"text": [a.get("text") or ""], "x": val["x"], "y": val["y"], "width": val["width"], "height": val["height"], "rotation": 0},
                "origin": "manual",
                "from_name": "transcription",
                "to_name": "image",
                "image_rotation": 0,
                "original_width": iw,
                "original_height": ih,
            })
        task = {
            "id": idx + 1,
            "data": {"image": str(img_out.name)},
            "annotations": [{"id": f"ann{idx+1}", "result": results}],
            "meta": {
                "source": "per-image-json",
                "original_width": iw,
                "original_height": ih,
            },
        }
        tasks.append(task)

    out_ls_json.parent.mkdir(parents=True, exist_ok=True)
    out_ls_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Converted {len(tasks)} images to Label Studio JSON at {out_ls_json}")


def main():
    ap = argparse.ArgumentParser(description="Convert per-image annotation folder (bbox/text) to Label Studio JSON and JPG images")
    ap.add_argument("--images_dir", required=True, help="Folder with images")
    ap.add_argument("--annotations_dir", required=True, help="Folder with *_annotations.json files")
    ap.add_argument("--out_json", required=True, help="Output Label Studio JSON path")
    ap.add_argument("--out_images_dir", required=True, help="Where to write converted JPG images")
    args = ap.parse_args()

    convert_folder(Path(args.images_dir), Path(args.annotations_dir), Path(args.out_json), Path(args.out_images_dir))


if __name__ == "__main__":
    main()
