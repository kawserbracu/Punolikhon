"""
Minimal test to debug recognition hanging.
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

def test_recognition():
    print("="*60)
    print("MINIMAL RECOGNITION TEST")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    sys.stdout.flush()
    
    # Load tokenizer
    print("\n1. Loading tokenizer...")
    sys.stdout.flush()
    tokenizer = BengaliGraphemeTokenizer()
    tokenizer.load_vocab('stupid_again/manifests_combined/vocab_grapheme.json')
    print(f"   Vocab size: {tokenizer.vocab_size()}")
    sys.stdout.flush()
    
    # Load model
    print("\n2. Loading recognition model...")
    sys.stdout.flush()
    t0 = time.time()
    model = HybridHTR_STN_Transformer(num_classes=tokenizer.vocab_size())
    rec_state = torch.load(
        'stupid_again/manifests_combined/runs/rec_hybrid2_grapheme_finetune_english/model_best_cer.pt',
        map_location='cpu', 
        weights_only=False
    )
    if 'state_dict' in rec_state:
        model.load_state_dict(rec_state['state_dict'])
    else:
        model.load_state_dict(rec_state)
    model.to(device)
    model.eval()
    print(f"   Loaded in {time.time()-t0:.2f}s")
    sys.stdout.flush()
    
    # Create a simple test image (blank with some noise)
    print("\n3. Testing with synthetic image...")
    sys.stdout.flush()
    
    test_img = np.random.randint(0, 50, (128, 256, 3), dtype=np.uint8)  # Dark image
    print(f"   Test image shape: {test_img.shape}")
    sys.stdout.flush()
    
    # Prepare input
    x = torch.from_numpy(test_img.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    x = x.to(device)
    print(f"   Tensor shape: {x.shape}")
    sys.stdout.flush()
    
    # Forward pass
    print("\n4. Running forward pass...")
    sys.stdout.flush()
    t0 = time.time()
    
    with torch.no_grad():
        print("   Entering model...")
        sys.stdout.flush()
        logits = model(x)
        print(f"   Forward done in {time.time()-t0:.2f}s")
        print(f"   Output shape: {logits.shape}")
        sys.stdout.flush()
    
    print("\n5. RECOGNITION TEST PASSED!")
    sys.stdout.flush()
    
    # Now test with a real crop
    print("\n6. Testing with real image crop...")
    sys.stdout.flush()
    
    # Find a crop file
    crop_dir = Path('stupid_again/splits/d3/crops')
    if crop_dir.exists():
        crops = list(crop_dir.glob('*.jpg'))[:1]
        if crops:
            crop_path = crops[0]
            print(f"   Loading: {crop_path.name}")
            sys.stdout.flush()
            
            crop = cv2.imread(str(crop_path))
            if crop is not None:
                print(f"   Shape: {crop.shape}")
                
                # Resize to 128 height
                h, w = crop.shape[:2]
                scale = 128.0 / max(1, h)
                new_w = max(int(round(w * scale)), 1)
                crop = cv2.resize(crop, (new_w, 128))
                print(f"   Resized: {crop.shape}")
                
                if crop.shape[1] < 32:
                    pad_w = 32 - crop.shape[1]
                    crop = cv2.copyMakeBorder(crop, 0, 0, 0, pad_w, cv2.BORDER_CONSTANT, value=(0,0,0))
                    print(f"   Padded: {crop.shape}")
                
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
                x = x.to(device)
                
                print("   Running inference...")
                sys.stdout.flush()
                t0 = time.time()
                
                with torch.no_grad():
                    logits = model(x)
                    print(f"   Done in {time.time()-t0:.2f}s")
                    print(f"   Output shape: {logits.shape}")
                
                print("\n7. REAL CROP TEST PASSED!")
    else:
        print(f"   Crop directory not found: {crop_dir}")
    
    print("\n" + "="*60)
    print("ALL TESTS COMPLETED SUCCESSFULLY")
    print("="*60)

if __name__ == '__main__':
    test_recognition()
