import argparse
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, List, Optional

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_2_me import HybridHTR_STN_Transformer
from hybrid_2_me.tokenizer_grapheme import BengaliGraphemeTokenizer


def _prep_recognition_image(crop_path: str) -> torch.Tensor:
    img = cv2.imread(crop_path)
    if img is None:
        raise FileNotFoundError(crop_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = 128.0 / max(1, h)
    new_w = max(int(round(w * scale)), 1)
    img = cv2.resize(img, (new_w, 128), interpolation=cv2.INTER_CUBIC)
    if img.shape[1] < 32:
        img = cv2.copyMakeBorder(img, 0, 0, 0, 32 - img.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
    x = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return x


def _overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    hm = (heatmap * 255).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    out = (rgb * (1 - alpha) + hm * alpha).astype(np.uint8)
    return out


def _iter_demo_filenames(demo_txt: Path) -> List[str]:
    lines = demo_txt.read_text(encoding='utf-8', errors='replace').splitlines()
    out: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith('SAMPLE') or s.startswith('---') or s.startswith('#'):
            continue
        if s.lower().startswith('shown '):
            continue
        parts = s.split()
        if not parts:
            continue
        last = parts[-1]
        if last.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            out.append(last)
    return out


def _find_first_by_name(search_root: Path, filename: str) -> Optional[Path]:
    # rglob is a bit slower but robust across your different crop folders
    for p in search_root.rglob(filename):
        if p.is_file():
            return p
    return None


def _gradcam_single(
    *,
    model: HybridHTR_STN_Transformer,
    tok: BengaliGraphemeTokenizer,
    crop_path: Path,
    out_path: Path,
    target_layer: str,
    alpha: float,
    device: torch.device,
) -> str:
    name_to_module = dict(model.named_modules())
    if target_layer not in name_to_module:
        raise ValueError(
            f"target_layer '{target_layer}' not found. Available keys include: {list(name_to_module.keys())[:20]}..."
        )
    target_module = name_to_module[target_layer]

    activations = None
    gradients = None

    def fwd_hook(_m, _inp, out):
        nonlocal activations
        activations = out

    def bwd_hook(_m, _gin, gout):
        nonlocal gradients
        gradients = gout[0]

    h1 = target_module.register_forward_hook(fwd_hook)
    h2 = target_module.register_full_backward_hook(bwd_hook)

    x = _prep_recognition_image(str(crop_path)).to(device)
    logits = model(x)  # (T,B,V)

    logp = torch.log_softmax(logits, dim=-1)
    target_score = logp.max(dim=-1).values.sum()  # scalar
    model.zero_grad(set_to_none=True)
    target_score.backward()

    if activations is None or gradients is None:
        h1.remove()
        h2.remove()
        raise RuntimeError('Failed to capture activations/gradients for Grad-CAM')

    weights = gradients.mean(dim=(2, 3), keepdim=True)  # (B,C,1,1)
    cam = (weights * activations).sum(dim=1, keepdim=True)  # (B,1,H,W)
    cam = torch.relu(cam)
    cam = cam[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)

    rgb = cv2.imread(str(crop_path))
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    cam_resized = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    overlay = _overlay_heatmap(rgb, cam_resized, alpha=float(alpha))
    out_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_bgr)

    with torch.no_grad():
        pred_ids = logits.argmax(dim=-1).squeeze(1).tolist()
    blank = tok.grapheme_to_idx.get(tok.BLANK, 0)
    collapsed = []
    prev = None
    for p in pred_ids:
        if p == blank:
            prev = p
            continue
        if p != prev:
            collapsed.append(p)
        prev = p
    pred_text = unicodedata.normalize('NFC', tok.decode_indices(collapsed).strip())

    h1.remove()
    h2.remove()
    return pred_text


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate Grad-CAM heatmap for recognition model (HybridHTR_STN_Transformer).')
    ap.add_argument('--model_path', required=True, help='Path to recognition checkpoint (.pt)')
    ap.add_argument('--vocab_path', required=True, help='Path to vocab_grapheme.json')
    ap.add_argument('--crop', default='', help='Path to a word crop image (single mode)')
    ap.add_argument('--out', default='', help='Output heatmap overlay image (single mode)')
    ap.add_argument('--demo_txt', default='', help='Path to demo_correct_samples.txt (batch mode)')
    ap.add_argument('--search_root', default='', help='Root folder to search for crop filenames (batch mode)')
    ap.add_argument('--out_dir', default='', help='Output directory for batch heatmaps (batch mode)')
    ap.add_argument('--alpha', type=float, default=0.45, help='Overlay alpha')
    ap.add_argument('--target_layer', type=str, default='cnn.res_blocks.2.conv3', help='Layer name for Grad-CAM')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tok = BengaliGraphemeTokenizer()
    tok.load_vocab(Path(args.vocab_path))

    model = HybridHTR_STN_Transformer(num_classes=tok.vocab_size())
    state = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(state['state_dict'] if isinstance(state, dict) and 'state_dict' in state else state)
    model.to(device)
    model.eval()

    # Batch mode
    if args.demo_txt and args.search_root and args.out_dir:
        demo_txt = Path(args.demo_txt)
        search_root = Path(args.search_root)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        filenames = _iter_demo_filenames(demo_txt)
        missing: List[str] = []
        for fn in filenames:
            crop_path = _find_first_by_name(search_root, fn)
            if crop_path is None:
                missing.append(fn)
                continue
            out_path = out_dir / (Path(fn).stem + '_gradcam.png')
            pred_text = _gradcam_single(
                model=model,
                tok=tok,
                crop_path=crop_path,
                out_path=out_path,
                target_layer=args.target_layer,
                alpha=float(args.alpha),
                device=device,
            )
            print('Saved:', str(out_path))
            print('Pred:', pred_text)

        if missing:
            print('Missing files (not found under search_root):')
            for m in missing:
                print(' -', m)
        return

    # Single mode
    if not args.crop or not args.out:
        raise ValueError('Provide either --crop and --out (single mode) OR --demo_txt, --search_root, --out_dir (batch mode).')

    pred_text = _gradcam_single(
        model=model,
        tok=tok,
        crop_path=Path(args.crop),
        out_path=Path(args.out),
        target_layer=args.target_layer,
        alpha=float(args.alpha),
        device=device,
    )

    print('Saved:', args.out)
    print('Pred:', pred_text)


if __name__ == '__main__':
    main()
