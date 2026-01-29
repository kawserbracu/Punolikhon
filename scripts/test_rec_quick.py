"""
Quick test of recognition on 3 crops.
"""
import sys
import cv2
import json
import torch
from pathlib import Path

sys.path.insert(0, r'C:\Users\T2510600\Downloads\BAOCR')
from hybrid_2_me import HybridHTR_STN_Transformer
from hybrid_2_me.tokenizer_grapheme import BengaliGraphemeTokenizer

print('Loading model on CPU...')
tokenizer = BengaliGraphemeTokenizer()
tokenizer.load_vocab('stupid_again/manifests_combined/vocab_grapheme.json')
recognizer = HybridHTR_STN_Transformer(num_classes=tokenizer.vocab_size())
rec_state = torch.load('stupid_again/manifests_combined/runs/rec_hybrid2_grapheme_finetune_english/model_best_cer.pt', map_location='cpu', weights_only=False)
recognizer.load_state_dict(rec_state)
recognizer.eval()
blank_idx = tokenizer.grapheme_to_idx.get('<BLANK>', 0)
print('Model loaded')

# Test 3 crops
manifest = json.load(open('stupid_again/manifests_combined/runs/last_test/e2e_crops/crop_manifest.json', encoding='utf-8'))
crops = manifest['crops'][:3]
print(f'Testing {len(crops)} crops')

for i, c in enumerate(crops):
    crop_path = c['crop_path']
    print(f'Crop {i}: ...{crop_path[-40:]}')
    img = cv2.imread(crop_path)
    if img is None:
        print('  FAILED to load')
        continue
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 128.0 / h
    new_w = max(int(round(w * scale)), 1)
    rgb = cv2.resize(rgb, (new_w, 128))
    if rgb.shape[1] < 32:
        rgb = cv2.copyMakeBorder(rgb, 0, 0, 0, 32 - rgb.shape[1], cv2.BORDER_CONSTANT, value=(0,0,0))
    
    x = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        logits = recognizer(x)
    
    preds = logits.squeeze().argmax(dim=-1).numpy().tolist()
    collapsed = []
    prev = None
    for p in preds:
        if p != blank_idx and p != prev:
            collapsed.append(p)
        prev = p
    
    pred = tokenizer.decode_indices(collapsed)
    gt = c['gt_text']
    print(f'  GT:   {gt[:30]}')
    print(f'  Pred: {pred[:30]}')

print('SUCCESS')
