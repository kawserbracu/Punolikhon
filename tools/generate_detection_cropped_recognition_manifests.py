import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.detection_mnv3seg import MNV3Seg


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def iou(box1: List[float], box2: List[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, (box1[2] - box1[0])) * max(0.0, (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0])) * max(0.0, (box2[3] - box2[1]))
    union = area1 + area2 - inter
    return float(inter / max(union, 1e-9))


def match_boxes(pred_boxes: List[List[float]], gt_boxes: List[List[float]], thresh: float = 0.5) -> List[Tuple[int, int, float]]:
    matches: List[Tuple[int, int, float]] = []
    used_gt = set()
    for pi, pb in enumerate(pred_boxes):
        best_iou, best_gi = 0.0, -1
        for gi, gb in enumerate(gt_boxes):
            if gi in used_gt:
                continue
            cur = iou(pb, gb)
            if cur >= thresh and cur > best_iou:
                best_iou = cur
                best_gi = gi
        if best_gi >= 0:
            matches.append((pi, best_gi, best_iou))
            used_gt.add(best_gi)
    return matches


def detect_language(text: str) -> str:
    if any(0x0980 <= ord(c) <= 0x09FF for c in (text or '')):
        return 'bengali'
    return 'english'


def predict_boxes(detector: torch.nn.Module, device: torch.device, bgr: np.ndarray, mask_threshold: float) -> List[List[float]]:
    H, W = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (1024, 768), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    x = x.to(device)
    with torch.no_grad():
        logits = detector(x)
        probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()

    mask = cv2.resize(probs, (W, H), interpolation=cv2.INTER_LINEAR)
    mask_bin = (mask >= float(mask_threshold)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    pred_boxes: List[List[float]] = []
    for cnt in contours:
        x0, y0, w, h = cv2.boundingRect(cnt)
        if w < 5 or h < 5:
            continue
        pred_boxes.append([x0 / W, y0 / H, (x0 + w) / W, (y0 + h) / H])

    # Sort left-to-right then top-to-bottom for deterministic crop ordering
    pred_boxes.sort(key=lambda b: (b[1], b[0]))
    return pred_boxes


def export_split(
    *,
    detector: torch.nn.Module,
    device: torch.device,
    det_json: Path,
    out_root: Path,
    split_name: str,
    iou_thresh: float,
    mask_threshold: float,
    max_images: int,
) -> None:
    data = json.loads(det_json.read_text(encoding='utf-8'))
    items = data.get('items', [])
    if max_images > 0:
        items = items[:max_images]

    crops_dir = out_root / 'det_crops' / split_name
    ensure_dir(crops_dir)

    rec_items: List[Dict[str, object]] = []
    kept = 0
    skipped_noimg = 0

    for it in items:
        img_path = it.get('img_path', '')
        gt_boxes = it.get('boxes', []) or []
        gt_labels = it.get('labels', []) or []
        if not img_path:
            continue
        img = cv2.imread(img_path)
        if img is None:
            skipped_noimg += 1
            continue

        pred_boxes = predict_boxes(detector, device, img, mask_threshold=mask_threshold)
        matches = match_boxes(pred_boxes, gt_boxes, thresh=iou_thresh)
        if not matches:
            continue

        H, W = img.shape[:2]
        img_stem = Path(img_path).stem

        for mi, (pi, gi, _) in enumerate(matches):
            gt_text = gt_labels[gi] if gi < len(gt_labels) else ''
            if not (gt_text or '').strip():
                continue

            bx = pred_boxes[pi]
            x1 = max(0, int(round(bx[0] * W)))
            y1 = max(0, int(round(bx[1] * H)))
            x2 = min(W, int(round(bx[2] * W)))
            y2 = min(H, int(round(bx[3] * H)))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_name = f"{img_stem}_detcrop{mi:03d}.jpg"
            crop_path = crops_dir / crop_name
            cv2.imwrite(str(crop_path), crop)

            rec_items.append({
                'crop_path': str(crop_path.resolve()),
                'word_text': gt_text,
                'language': detect_language(gt_text),
            })
            kept += 1

    out_json = out_root / f"recognition_{split_name}.json"
    out_json.write_text(json.dumps({'items': rec_items}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[{split_name}] images={len(items)} kept_crops={kept} skipped_noimg={skipped_noimg} -> {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate recognition_{train,val,test}.json using detection-predicted crops matched to GT boxes (IoU).')
    ap.add_argument('--det_ckpt', required=True, help='Path to detection checkpoint (MNV3Seg)')
    ap.add_argument('--train_det_json', required=True, help='Path to detection_train.json (with GT labels)')
    ap.add_argument('--val_det_json', required=True, help='Path to detection_val.json (with GT labels)')
    ap.add_argument('--test_det_json', required=True, help='Path to detection_test.json (with GT labels)')
    ap.add_argument('--out_root', required=True, help='Output folder to write recognition_*.json + det_crops/')
    ap.add_argument('--iou_thresh', type=float, default=0.5)
    ap.add_argument('--mask_threshold', type=float, default=0.3)
    ap.add_argument('--max_images', type=int, default=0, help='Limit images per split (0=all)')
    args = ap.parse_args()

    out_root = Path(args.out_root)
    ensure_dir(out_root)

    state = torch.load(args.det_ckpt, map_location='cpu', weights_only=False)
    backbone = state.get('backbone', 'hybrid') if isinstance(state, dict) else 'hybrid'

    detector = MNV3Seg(backbone=backbone, pretrained=False)
    if isinstance(state, dict) and 'state_dict' in state:
        detector.load_state_dict(state['state_dict'])
    else:
        detector.load_state_dict(state)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector.to(device).eval()

    export_split(
        detector=detector,
        device=device,
        det_json=Path(args.train_det_json),
        out_root=out_root,
        split_name='train',
        iou_thresh=float(args.iou_thresh),
        mask_threshold=float(args.mask_threshold),
        max_images=int(args.max_images),
    )
    export_split(
        detector=detector,
        device=device,
        det_json=Path(args.val_det_json),
        out_root=out_root,
        split_name='val',
        iou_thresh=float(args.iou_thresh),
        mask_threshold=float(args.mask_threshold),
        max_images=int(args.max_images),
    )
    export_split(
        detector=detector,
        device=device,
        det_json=Path(args.test_det_json),
        out_root=out_root,
        split_name='test',
        iou_thresh=float(args.iou_thresh),
        mask_threshold=float(args.mask_threshold),
        max_images=int(args.max_images),
    )


if __name__ == '__main__':
    main()
