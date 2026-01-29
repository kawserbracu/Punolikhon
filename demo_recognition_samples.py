import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_2_me import HybridHTR_STN_Transformer
from hybrid_2_me.tokenizer_grapheme import BengaliGraphemeTokenizer
from evaluation.evaluate_recognition_grapheme import greedy_ctc_decode


def _prep_image(crop_path: str) -> torch.Tensor | None:
    img = cv2.imread(crop_path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = 128.0 / max(1, h)
    new_w = max(int(round(w * scale)), 1)
    img = cv2.resize(img, (new_w, 128), interpolation=cv2.INTER_CUBIC)
    if img.shape[1] < 32:
        img = cv2.copyMakeBorder(img, 0, 0, 0, 32 - img.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0))
    x = torch.from_numpy(img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--test_data', required=True)
    ap.add_argument('--vocab_path', required=True)
    ap.add_argument('--num_samples', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--output_txt', required=True)
    ap.add_argument('--skip_gt', default='-;—;_')
    args = ap.parse_args()

    out_path = Path(args.output_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tok = BengaliGraphemeTokenizer()
    tok.load_vocab(Path(args.vocab_path))
    blank_idx = tok.grapheme_to_idx.get(tok.BLANK, 0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridHTR_STN_Transformer(num_classes=tok.vocab_size())
    state = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(state['state_dict'] if isinstance(state, dict) and 'state_dict' in state else state)
    model.to(device)
    model.eval()

    items = json.loads(Path(args.test_data).read_text(encoding='utf-8')).get('items', [])
    skip_set = set([s for s in (args.skip_gt.split(';') if args.skip_gt else []) if s])

    def _valid_item(it: dict) -> bool:
        gt = (it.get('word_text') or '').strip()
        return bool(gt) and gt not in skip_set

    items = [it for it in items if _valid_item(it)]
    random.seed(args.seed)
    random.shuffle(items)

    lines: list[str] = []
    lines.append('SAMPLE RECOGNITION DEMO (greedy) - ONLY CORRECT SAMPLES')
    lines.append('-' * 120)
    lines.append('{:<3} {:<35} {:<35} {}'.format('#', 'GT', 'PRED', 'File'))
    lines.append('-' * 120)

    shown = 0
    checked = 0

    for it in items:
        if shown >= args.num_samples:
            break

        crop_path = it.get('crop_path')
        if not crop_path:
            continue

        gt = unicodedata.normalize('NFC', (it.get('word_text') or '').strip())
        x = _prep_image(crop_path)
        if x is None:
            continue

        x = x.to(device)
        with torch.no_grad():
            logits = model(x)
        pred_ids = greedy_ctc_decode(logits, blank=blank_idx)
        pred = unicodedata.normalize('NFC', tok.decode_indices(pred_ids).strip())

        checked += 1
        if pred == gt:
            shown += 1
            lines.append('{:<3} {:<35} {:<35} {}'.format(shown, gt[:33], pred[:33], Path(crop_path).name))

    lines.append('-' * 120)
    lines.append(f'Shown {shown} correct samples out of {checked} checked (filtered for non-empty GT).')

    out_path.write_text('\n'.join(lines), encoding='utf-8')
    print(str(out_path))


if __name__ == '__main__':
    main()
