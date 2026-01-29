import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.detection_mnv3seg import MNV3Seg


def _overlay_heatmap(bgr: np.ndarray, heatmap01: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap01 = np.clip(heatmap01, 0.0, 1.0)
    hm = (heatmap01 * 255).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    out = (bgr * (1 - alpha) + hm * alpha).astype(np.uint8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate detection heatmap overlay from custom MNV3Seg detector (segmentation probs).')
    ap.add_argument('--model', required=True, help='Path to custom detector checkpoint (.pt)')
    ap.add_argument('--image', required=True, help='Input page image')
    ap.add_argument('--out', required=True, help='Output overlay image (png/jpg)')
    ap.add_argument('--backbone', default='hybrid', choices=['large', 'small', 'hybrid'], help='Backbone (overridden by checkpoint if present)')
    ap.add_argument('--mask_threshold', type=float, default=0.35, help='Threshold for binarized mask visualization')
    ap.add_argument('--alpha', type=float, default=0.45, help='Overlay alpha')
    ap.add_argument('--save_mask', default='', help='Optional path to save thresholded mask image')
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)
    H, W = img.shape[:2]

    # Prepare model
    state = torch.load(args.model, map_location='cpu')
    bb = state.get('backbone', args.backbone) if isinstance(state, dict) else args.backbone
    model = MNV3Seg(backbone=bb, pretrained=False)
    if isinstance(state, dict) and 'state_dict' in state:
        model.load_state_dict(state['state_dict'])
    else:
        model.load_state_dict(state)
    model.eval()

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (1024, 768), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0, 0].cpu().numpy()  # (H',W')

    # Resize probs to original image for heatmap overlay
    prob_map = cv2.resize(probs, (W, H), interpolation=cv2.INTER_LINEAR)
    prob_map = (prob_map - prob_map.min()) / (prob_map.max() - prob_map.min() + 1e-9)

    overlay = _overlay_heatmap(img, prob_map, alpha=float(args.alpha))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, overlay)

    if args.save_mask:
        mask = (prob_map >= float(args.mask_threshold)).astype(np.uint8) * 255
        cv2.imwrite(args.save_mask, mask)

    print('Saved:', args.out)
    if args.save_mask:
        print('Saved mask:', args.save_mask)


if __name__ == '__main__':
    main()
