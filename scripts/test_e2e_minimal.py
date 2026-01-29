"""
Ultra-minimal E2E test with maximum debug output.
"""
import sys
import cv2
import json
import torch
import time
import numpy as np
import unicodedata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_2_me import HybridHTR_STN_Transformer
from hybrid_2_me.tokenizer_grapheme import BengaliGraphemeTokenizer
from models.detection_mnv3seg import MNV3Seg

print("="*60)
print("ULTRA-MINIMAL E2E TEST")
print("="*60)
sys.stdout.flush()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load detection model
print("\n1. Loading detection model...")
sys.stdout.flush()
det_state = torch.load('stupid_again/manifests_combined/runs/det_hybrid_combined/model_best.pt', 
                        map_location='cpu', weights_only=False)
detector = MNV3Seg(backbone='large', pretrained=False)
detector.load_state_dict(det_state['state_dict'])
detector.to(device)
detector.eval()
print("   Detection model loaded")
sys.stdout.flush()

# Load recognition model
print("\n2. Loading recognition model...")
sys.stdout.flush()
tokenizer = BengaliGraphemeTokenizer()
tokenizer.load_vocab('stupid_again/manifests_combined/vocab_grapheme.json')
recognizer = HybridHTR_STN_Transformer(num_classes=tokenizer.vocab_size())
rec_state = torch.load('stupid_again/manifests_combined/runs/rec_hybrid2_grapheme_finetune_english/model_best_cer.pt',
                       map_location='cpu', weights_only=False)
recognizer.load_state_dict(rec_state['state_dict'])
recognizer.to(device)
recognizer.eval()
blank_idx = tokenizer.grapheme_to_idx.get('<BLANK>', 0)
print("   Recognition model loaded")
sys.stdout.flush()

# Load one test image
print("\n3. Loading test image...")
sys.stdout.flush()
img_path = r'C:\Users\T2510600\Downloads\BAOCR\stupid_again\images\d3\IMG_20221226_0004.jpg'
img = cv2.imread(img_path)
print(f"   Loaded: {img.shape}")
sys.stdout.flush()

# Detection
print("\n4. Running detection...")
sys.stdout.flush()
H, W = img.shape[:2]
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
resized = cv2.resize(rgb, (1024, 768))
img_t = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
img_t = img_t.to(device)

t0 = time.time()
with torch.no_grad():
    logits = detector(img_t)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
print(f"   Detection done in {time.time()-t0:.2f}s")
sys.stdout.flush()

# Find boxes
mask = cv2.resize(probs, (W, H))
mask_bin = (mask >= 0.3).astype(np.uint8) * 255
contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

boxes = []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    if w < 5 or h < 5:
        continue
    boxes.append([x/W, y/H, (x+w)/W, (y+h)/H])

print(f"   Found {len(boxes)} boxes")
sys.stdout.flush()

# Run recognition on first 3 boxes
print("\n5. Running recognition on first 3 boxes...")
sys.stdout.flush()

for i, box in enumerate(boxes[:3]):
    print(f"\n   Box {i}: {box}")
    sys.stdout.flush()
    
    # Crop
    x1 = max(0, int(round(box[0] * W)))
    y1 = max(0, int(round(box[1] * H)))
    x2 = min(W, int(round(box[2] * W)))
    y2 = min(H, int(round(box[3] * H)))
    crop = img[y1:y2, x1:x2]
    print(f"   Crop shape: {crop.shape}")
    sys.stdout.flush()
    
    # Preprocess
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    ch, cw = rgb_crop.shape[:2]
    scale = 128.0 / max(1, ch)
    new_w = max(int(round(cw * scale)), 1)
    rgb_crop = cv2.resize(rgb_crop, (new_w, 128))
    
    if rgb_crop.shape[1] < 32:
        pad_w = 32 - rgb_crop.shape[1]
        rgb_crop = cv2.copyMakeBorder(rgb_crop, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
    
    print(f"   Preprocessed: {rgb_crop.shape}")
    sys.stdout.flush()
    
    # Inference
    x = torch.from_numpy(rgb_crop.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    x = x.to(device)
    print(f"   Tensor: {x.shape}")
    sys.stdout.flush()
    
    print("   Running inference...")
    sys.stdout.flush()
    t0 = time.time()
    
    with torch.no_grad():
        logits = recognizer(x)
    
    print(f"   Inference done in {time.time()-t0:.4f}s, output: {logits.shape}")
    sys.stdout.flush()
    
    # Decode
    probs_rec = torch.softmax(logits, dim=-1)
    preds = logits.argmax(dim=-1).squeeze().tolist()
    if isinstance(preds, int):
        preds = [preds]
    
    # CTC decode
    result = []
    prev = None
    for p in preds:
        if p != blank_idx and p != prev:
            result.append(p)
        prev = p
    
    text = tokenizer.decode_indices(result)
    print(f"   Decoded: {repr(text)}")
    sys.stdout.flush()

print("\n" + "="*60)
print("E2E TEST COMPLETED SUCCESSFULLY")
print("="*60)
