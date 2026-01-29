
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.font_manager as fm
import unicodedata

# Project Paths
PROJECT_ROOT = Path(__file__).parent.parent
ERROR_DUMP_PATH = PROJECT_ROOT / "stupid_again" / "manifests_combined" / "runs" / "rec_hybrid2_grapheme_full" / "eval_error_dump" / "error_dump.json"
MANIFEST_PATH = PROJECT_ROOT / "stupid_again" / "manifests_merged_3x_clean" / "recognition_test.json"
OUTPUT_DIR = PROJECT_ROOT / "curvesfigures" / "thesis_visuals"

# Define the 50 characters + 10 numerics (Strictly following linguistic components)
VOWELS = "অআইঈউঊঋএঐওঔ"
CONSONANTS = "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ৎংঃঁ"
NUMERICS = "০১২৩৪৫৬৭৮৯"

TARGET_CHARS = list(VOWELS) + list(CONSONANTS) + list(NUMERICS)
TARGET_SET = set(TARGET_CHARS)
CHAR_TO_IDX = {c: i for i, c in enumerate(TARGET_CHARS)}

def get_bangla_font():
    bangla_fonts = ['Noto Sans Bengali', 'Kalpurush', 'Vrinda', 'SolaimanLipi', 'Nirmala UI', 'Arial Unicode MS']
    available = [f.name for f in fm.fontManager.ttflist]
    for f in bangla_fonts:
        if f in available: return f
    return None

def decompose_to_chars(text):
    """Decomposes a word/grapheme into individual base characters."""
    text = unicodedata.normalize("NFC", text or "")
    # We want basic characters, so we just convert to list
    return list(text)

def align_sequences(gt_seq, pred_seq):
    """Simple alignment for character sequences."""
    aligned = []
    max_len = max(len(gt_seq), len(pred_seq))
    for i in range(max_len):
        gt = gt_seq[i] if i < len(gt_seq) else None
        pred = pred_seq[i] if i < len(pred_seq) else None
        aligned.append((gt, pred))
    return aligned

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    size = len(TARGET_CHARS)
    confusion_counts = defaultdict(Counter)
    total_occurrence = Counter()

    # 1. Process Errors for Confusion Counts
    print("Analyzing error dump with character decomposition...")
    with open(ERROR_DUMP_PATH, 'r', encoding='utf-8') as f:
        error_data = json.load(f)

    # Track which images we've processed as errors to avoid double counting in manifest
    error_paths = set()

    for item in error_data:
        gt_word = item.get('gt', '')
        pred_word = item.get('pred', '')
        error_paths.add(item.get('crop_path', ''))
        
        gt_chars = decompose_to_chars(gt_word)
        pred_chars = decompose_to_chars(pred_word)
        
        for gt_c, pred_c in align_sequences(gt_chars, pred_chars):
            if gt_c in TARGET_SET:
                total_occurrence[gt_c] += 1
                if pred_c in TARGET_SET and gt_c != pred_c:
                    confusion_counts[gt_c][pred_c] += 1

    # 2. Process Manifest for Diagonal (Correct Samples)
    print("Integrate manifest for correct samples (skipping known error paths)...")
    with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    
    for item in manifest:
        # If this path was an error, we already counted its 'Total' in step 1
        # If not an error, it's a 100% hit
        path = item.get('file_path', '') # Adjust key if needed, or just use text
        if path not in error_paths:
            text = item.get('word_text', '')
            for c in decompose_to_chars(text):
                if c in TARGET_SET:
                    total_occurrence[c] += 1

    # 3. Build Matrix
    matrix = np.zeros((size, size))
    for i, gt_c in enumerate(TARGET_CHARS):
        # Diagonal = Total - Off-Diagonal Errors
        # (Simplified: Correct = Total - Sum of all missed components)
        missed = sum(confusion_counts[gt_c].values())
        correct = max(0, total_occurrence[gt_c] - missed)
        matrix[i, i] = correct
        
        for j, pred_c in enumerate(TARGET_CHARS):
            if i != j:
                matrix[i, j] = confusion_counts[gt_c][pred_c]

    # Plotting
    font_name = get_bangla_font()
    fig, ax = plt.subplots(figsize=(28, 28))
    
    # Render with a very faint grid
    ax.imshow(matrix, cmap='Greys', interpolation='nearest', alpha=0.02)
    
    for i in range(size):
        for j in range(size):
            val = int(matrix[i, j])
            if val > 0:
                color = "black" if i == j else "red"
                weight = "bold" if i == j else "normal"
                fs = 8 if val < 1000 else 7
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontweight=weight, fontsize=fs)
            else:
                ax.text(j, i, ".", ha="center", va="center", color="#dddddd", fontsize=6)

    # Labels and Grid
    ax.set_xticks(np.arange(size))
    ax.set_yticks(np.arange(size))
    font_props = {'fontsize': 9}
    if font_name: font_props['fontname'] = font_name
    
    ax.set_xticklabels(TARGET_CHARS, **font_props)
    ax.set_yticklabels(TARGET_CHARS, **font_props)
    ax.tick_params(top=True, labeltop=True, bottom=False, labelbottom=False)
    
    ax.set_xticks(np.arange(size + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(size + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=0.1)
    ax.tick_params(which="minor", size=0)

    plt.title("Thesis Table: 60x60 Confusion Matrix (Decomposed Character Level)", fontsize=24, fontweight='bold', pad=50)
    plt.tight_layout()
    
    save_path = OUTPUT_DIR / "thesis_table_60x60_confusion.png"
    plt.savefig(save_path, dpi=400)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    main()
