"""
Test crop reading directly like E2E does.
"""
import sys
import cv2
import numpy as np
import torch
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hybrid_2_me import HybridHTR_STN_Transformer
from hybrid_2_me.tokenizer_grapheme import BengaliGraphemeTokenizer

print("Testing recognition from E2E-style crop...")
sys.stdout.flush()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
sys.stdout.flush()

# Load model
print("Loading model...")
sys.stdout.flush()
tokenizer = BengaliGraphemeTokenizer()
tokenizer.load_vocab('stupid_again/manifests_combined/vocab_grapheme.json')
recognizer = HybridHTR_STN_Transformer(num_classes=tokenizer.vocab_size())
rec_state = torch.load(
    'stupid_again/manifests_combined/runs/rec_hybrid2_grapheme_finetune_english/model_best_cer.pt',
    map_location='cpu', weights_only=False
)
recognizer.load_state_dict(rec_state['state_dict'])
recognizer.to(device)
recognizer.eval()
blank_idx = tokenizer.grapheme_to_idx.get('<BLANK>', 0)
print("Model loaded")
sys.stdout.flush()

# Load the same image E2E uses
print("\nLoading image...")
sys.stdout.flush()
img_path = r'C:\Users\T2510600\Downloads\BAOCR\stupid_again\images\d3\IMG_20221226_0004.jpg'
img = cv2.imread(img_path)
print(f"Image shape: {img.shape}")
sys.stdout.flush()

# Crop similar to what E2E does (using normalized box coords)
# From the output we saw box 0 gave crop (122, 236, 3)
# Let's manually crop roughly that size
H, W = img.shape[:2]
x1, y1, x2, y2 = 100, 100, 336, 222  # approx to get ~236x122
crop = img[y1:y2, x1:x2]
print(f"Crop shape: {crop.shape}")
sys.stdout.flush()

# Preprocess exactly like E2E recognize() does
print("\nPreprocessing crop...")
sys.stdout.flush()
rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
h, w = rgb.shape[:2]
scale = 128.0 / max(1, h)
new_w = max(int(round(w * scale)), 1)
rgb = cv2.resize(rgb, (new_w, 128), interpolation=cv2.INTER_CUBIC)
print(f"After resize: {rgb.shape}")
sys.stdout.flush()

if rgb.shape[1] < 32:
    pad_w = 32 - rgb.shape[1]
    rgb = cv2.copyMakeBorder(rgb, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
    print(f"After padding: {rgb.shape}")

x = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
x = x.to(device)
print(f"Tensor shape: {x.shape}")
sys.stdout.flush()

# Run inference
print("\nRunning inference...")
sys.stdout.flush()
t0 = time.time()

with torch.no_grad():
    print("  Entering model forward...")
    sys.stdout.flush()
    logits = recognizer(x)
    print(f"  Forward done in {time.time()-t0:.4f}s")
    print(f"  Logits shape: {logits.shape}")
    sys.stdout.flush()

print("\n=== TEST PASSED ===")
