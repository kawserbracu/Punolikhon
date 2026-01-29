import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".jfif"}


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def find_image(images_dir: Path, filename: str) -> Optional[Path]:
    # If filename includes extension, try direct
    cand = images_dir / filename
    if cand.exists():
        return cand
    stem = Path(filename).stem
    for ext in IMAGE_EXTS:
        cand = images_dir / f"{stem}{ext}"
        if cand.exists():
            return cand
    # case-insensitive
    for p in images_dir.iterdir():
        if p.is_file() and p.stem.lower() == stem.lower():
            return p
    return None


def to_percent_box(xmin: float, ymin: float, xmax: float, ymax: float, iw: int, ih: int) -> Dict[str, float]:
    w = xmax - xmin
    h = ymax - ymin
    return {
        "x": float(xmin) / max(1, iw) * 100.0,
        "y": float(ymin) / max(1, ih) * 100.0,
        "width": float(w) / max(1, iw) * 100.0,
        "height": float(h) / max(1, ih) * 100.0,
        "rotation": 0.0,
    }


def parse_pascal_json(j: Dict[str, Any]) -> Dict[str, Any]:
    filename = None
    width = height = None
    objects: List[Dict[str, Any]] = []
    for entry in j.get("annotation", []):
        if "filename" in entry:
            filename = entry.get("filename")
        if "size" in entry:
            for s in entry["size"]:
                if "width" in s:
                    width = int(float(s["width"]))
                if "height" in s:
                    height = int(float(s["height"]))
        if "object" in entry:
            obj = entry["object"]
            name = None
            bbox = None
            for o in obj:
                if "name" in o:
                    name = o.get("name")
                if "bndbox" in o:
                    bb = o["bndbox"]
                    # list of dicts with xmin,ymin,xmax,ymax
                    coords = {list(b.keys())[0]: float(list(b.values())[0]) for b in bb}
                    xmin = coords.get("xmin", 0.0)
                    ymin = coords.get("ymin", 0.0)
                    xmax = coords.get("xmax", xmin)
                    ymax = coords.get("ymax", ymin)
                    bbox = (xmin, ymin, xmax, ymax)
            if bbox is not None:
                objects.append({"text": name or "", "bbox": bbox})
    return {"filename": filename, "width": width, "height": height, "objects": objects}


def convert_folder(images_dir: Path, annotations_dir: Path, out_ls_json: Path, out_images_dir: Path) -> None:
    ensure_dir(out_images_dir)
    tasks: List[Dict[str, Any]] = []
    for idx, ann_path in enumerate(sorted(annotations_dir.glob("*.json"))):
        try:
            data = json.loads(ann_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        parsed = parse_pascal_json(data)
        fname = parsed.get("filename")
        if not fname:
            continue
        img_src = find_image(images_dir, fname)
        if img_src is None:
            continue
        img = cv2.imread(str(img_src))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        # save as jpg
        img_out = out_images_dir / f"{Path(fname).stem}.jpg"
        ensure_dir(img_out.parent)
        cv2.imwrite(str(img_out), img)

        results = []
        for j, obj in enumerate(parsed.get("objects", [])):
            xmin, ymin, xmax, ymax = obj["bbox"]
            val = to_percent_box(xmin, ymin, xmax, ymax, iw, ih)
            rect_id = f"r{idx}_{j}"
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
            results.append({
                "id": f"t{idx}_{j}",
                "type": "textarea",
                "value": {"text": [obj.get("text") or ""], "x": val["x"], "y": val["y"], "width": val["width"], "height": val["height"], "rotation": 0},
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
                "source": "pascal-json",
                "original_width": iw,
                "original_height": ih,
            },
        }
        tasks.append(task)

    out_ls_json.parent.mkdir(parents=True, exist_ok=True)
    out_ls_json.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Converted {len(tasks)} images to Label Studio JSON at {out_ls_json}")


def main():
    ap = argparse.ArgumentParser(description="Convert Pascal-like per-image JSONs to Label Studio JSON + JPG images")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--annotations_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_images_dir", required=True)
    args = ap.parse_args()
    convert_folder(Path(args.images_dir), Path(args.annotations_dir), Path(args.out_json), Path(args.out_images_dir))


if __name__ == "__main__":
    main()
