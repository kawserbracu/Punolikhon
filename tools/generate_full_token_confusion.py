#!/usr/bin/env python3
"""
Generate COMPREHENSIVE Confusion Metrics for ALL Tokens.
Stitches error dump data with grapheme vocabulary to provide a complete analytical view.
"""

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from collections import defaultdict, Counter
import regex as re
import unicodedata

# Project Paths
PROJECT_ROOT = Path(__file__).parent.parent
VOCAB_PATH = PROJECT_ROOT / "stupid_again" / "manifests_combined" / "vocab_grapheme.json"
ERROR_DUMP_PATH = PROJECT_ROOT / "stupid_again" / "manifests_combined" / "runs" / "rec_hybrid2_grapheme_full" / "eval_error_dump" / "error_dump.json"
MANIFEST_PATH = PROJECT_ROOT / "stupid_again" / "manifests_merged_3x_clean" / "recognition_test.json"
OUTPUT_DIR = PROJECT_ROOT / "curvesfigures" / "confusion_all_tokens"

# Category Definitions
BENGALI_VOWELS = set('অআইঈউঊঋএঐওঔ')
BENGALI_CONSONANTS = set('কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়')
BENGALI_DIGITS = set('০১২৩৪৫৬৭৮৯')
ENGLISH_LETTERS = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ')
ENGLISH_DIGITS = set('0123456789')
BENGALI_SIGNS = set('ািীুূৃেৈোৌ্')
PUNCTUATIONS = set('.,;:!?-"\'()[]{}/<>@#$%&*+=_|\\~`। ')

def get_bangla_font():
    bangla_fonts = ['Noto Sans Bengali', 'Kalpurush', 'Vrinda', 'SolaimanLipi', 'Nirmala UI', 'Arial Unicode MS']
    available = [f.name for f in fm.fontManager.ttflist]
    for f in bangla_fonts:
        if f in available: return f
    return None

def split_graphemes(text):
    text = unicodedata.normalize("NFC", text or "")
    try:
        import regex as re_pkg
        return re_pkg.findall(r"\X", text)
    except ImportError:
        return list(text)

def align_tokens(gt_tokens, pred_tokens):
    aligned = []
    max_len = max(len(gt_tokens), len(pred_tokens))
    for i in range(max_len):
        gt = gt_tokens[i] if i < len(gt_tokens) else "<DEL>"
        pred = pred_tokens[i] if i < len(pred_tokens) else "<INS>"
        aligned.append((gt, pred))
    return aligned

def categorize_token(token):
    if not token: return "Other"
    if token in BENGALI_VOWELS: return "Bengali_Vowel"
    if token in BENGALI_CONSONANTS: return "Bengali_Consonant"
    if token in BENGALI_DIGITS: return "Bengali_Digit"
    if token in ENGLISH_LETTERS: return "English_Letter"
    if token in ENGLISH_DIGITS: return "English_Digit"
    if token in BENGALI_SIGNS: return "Bengali_Sign"
    if any(p in token for p in PUNCTUATIONS): return "Punctuation"
    if '্' in token: return "Juktakkhor"
    return "Other"

def plot_categorical_matrix(counts, tokens_list, title, filename):
    if not tokens_list: return
    
    matrix = np.zeros((len(tokens_list), len(tokens_list)))
    for i, t_gt in enumerate(tokens_list):
        for j, t_pred in enumerate(tokens_list):
            matrix[i, j] = counts[t_gt][t_pred]

    plt.figure(figsize=(24, 20))
    font_name = get_bangla_font()
    font_props = {'fontsize': 10}
    if font_name:
        font_props['fontname'] = font_name
            
    fig, ax = plt.subplots(figsize=(24, 20))
    im = ax.imshow(matrix, cmap='YlOrRd')
    
    ax.set_xticks(np.arange(len(tokens_list)))
    ax.set_yticks(np.arange(len(tokens_list)))
    ax.set_xticklabels(tokens_list, **font_props)
    ax.set_yticklabels(tokens_list, **font_props)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    cbar = ax.figure.colorbar(im, ax=ax)
    
    # Only annotate if matrix is not too massive
    if len(tokens_list) < 100:
        for i in range(len(tokens_list)):
            for j in range(len(tokens_list)):
                if matrix[i, j] > 0:
                    text_color = "white" if matrix[i, j] > matrix.max() * 0.5 else "black"
                    ax.text(j, i, int(matrix[i, j]), ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300)
    plt.close()
    print(f"Saved: {filename}")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Target: {OUTPUT_DIR}")

    # 1. Load Vocab
    with open(VOCAB_PATH, 'r', encoding='utf-8') as f:
        vocab_data = json.load(f)["grapheme_to_idx"]
    all_vocab_tokens = sorted(vocab_data.keys(), key=lambda x: vocab_data[x])
    idx_to_token = {v: k for k, v in vocab_data.items()}
    
    # 2. Load Full Manifest for baseline occurrences
    token_occurrence = Counter()
    if MANIFEST_PATH.exists():
        print(f"Loading full test manifest: {MANIFEST_PATH.name}")
        with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
            manifest_data = json.load(f)
        for item in manifest_data:
            gt_text = item.get('word_text', '')
            for g in split_graphemes(gt_text):
                token_occurrence[g] += 1
        print(f"  Found {len(token_occurrence)} unique tokens in test set.")
    else:
        print("WARNING: Manifest not found, using error dump only for counts.")

    # 3. Load Errors
    confusion_counts = defaultdict(lambda: Counter())
    if ERROR_DUMP_PATH.exists():
        with open(ERROR_DUMP_PATH, 'r', encoding='utf-8') as f:
            errors = json.load(f)
        print(f"Processing {len(errors)} error samples...")
        for item in errors:
            gt_str = item.get('gt', '')
            pred_str = item.get('pred', '')
            gt_tokens = split_graphemes(gt_str)
            pred_tokens = split_graphemes(pred_str)
            
            pairs = align_tokens(gt_tokens, pred_tokens)
            for gt, pred in pairs:
                if gt != pred:
                    confusion_counts[gt][pred] += 1
    else:
        print("ERROR: Error dump not found!")
        return

    # 4. Token Filtering for Categorical Visualization
    # Strictly follow user request: 50 BE, 10 BE Num, 26 EN, 10 EN Num, Punc, Signs, Juktakkhor
    core_tokens = []
    juktakkhors = []
    
    # Priority sorting for better matrix visual grouping
    alphabetical_sort = sorted(all_vocab_tokens)
    
    for g in alphabetical_sort:
        if g in (idx_to_token[0], idx_to_token[1]): continue
        cat = categorize_token(g)
        
        if cat == "Juktakkhor":
            # Include all Juktakkhors from vocab as requested
            juktakkhors.append(g)
        elif cat != "Other":
            core_tokens.append(g)

    # 5. Generate Visualizations
    # We will generate a very large, high-quality image for the 'Core' set
    # And another for 'Juktakkhors' to ensure readability.
    
    # A. Core Thesis Matrix (Chars, Num, Signs, Punc)
    print(f"Generating Core Thesis Matrix ({len(core_tokens)} tokens)...")
    plot_categorical_matrix(confusion_counts, core_tokens, 
                           "Thesis: Confusion Matrix (Bengali Chars, English Chars, Digits, Signs, Punctuation)", 
                           "thesis_core_confusion_matrix.png")
    
    # B. Juktakkhor Matrix (Only those that appeared or have errors to maintain 'high quality')
    # A matrix of 1000 juktakkhors would be unreadable. 
    # We'll filter for juktakkhors that exist in the test manifest or error dump.
    active_juktakkhors = [j for j in juktakkhors if token_occurrence[j] > 0 or confusion_counts[j]]
    print(f"Generating Active Juktakkhor Matrix ({len(active_juktakkhors)} tokens)...")
    plot_categorical_matrix(confusion_counts, active_juktakkhors, 
                           "Thesis: Confusion Matrix for Active Bengali Conjuncts (Juktakkhor)", 
                           "thesis_juktakkhor_confusion_matrix.png")

    # 6. Generate Metrics CSV for all categorized tokens
    metrics = []
    for g in core_tokens + juktakkhors:
        total = token_occurrence[g]
        errors_total = sum(confusion_counts[g].values())
        correct = total - errors_total
        accuracy = (correct / total * 100) if total > 0 else 100.0
        cat = categorize_token(g)
        
        metrics.append({
            "Token": g,
            "Category": cat,
            "Total_Samples": total,
            "Correct": correct,
            "Errors": errors_total,
            "Accuracy": round(accuracy, 2),
            "Top_Confusions": ", ".join([f"{k}({v})" for k, v in confusion_counts[g].most_common(3)])
        })
    
    df_metrics = pd.DataFrame(metrics).sort_values(["Category", "Errors"], ascending=[True, False])
    df_metrics.to_csv(OUTPUT_DIR / "categorized_token_metrics.csv", index=False, encoding='utf-8-sig')
    print("Saved: categorized_token_metrics.csv")

    # 7. Full Square Matrix (Large CSV)
    # This creates the N x N matrix requested by the user
    print(f"Generating full square matrix ({len(all_vocab_tokens)}x{len(all_vocab_tokens)})...")
    square_matrix = pd.DataFrame(index=all_vocab_tokens, columns=all_vocab_tokens).fillna(0)
    for gt, preds in confusion_counts.items():
        if gt in square_matrix.index:
            for pred, count in preds.items():
                if pred in square_matrix.columns:
                    square_matrix.loc[gt, pred] = count
    
    square_matrix.to_csv(OUTPUT_DIR / "square_confusion_matrix_all_tokens.csv", encoding='utf-8-sig')
    print("Saved: square_confusion_matrix_all_tokens.csv")

    # 8. Full Sparse Matrix (Legacy support)
    full_data = []
    for gt, preds in confusion_counts.items():
        for pred, count in preds.items():
            full_data.append({"GT": gt, "Pred": pred, "Count": count})
    
    pd.DataFrame(full_data).to_csv(OUTPUT_DIR / "full_sparse_confusion_matrix.csv", index=False, encoding='utf-8-sig')
    print("Saved: full_sparse_confusion_matrix.csv")

if __name__ == "__main__":
    main()
