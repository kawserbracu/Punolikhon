#!/usr/bin/env python3
"""
Generate Confusion Matrix Visualizations for Bangla OCR Recognition Model
Creates thesis-quality confusion matrix charts from evaluation data.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
from collections import defaultdict, Counter
import unicodedata

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Try to use a Bengali font
def get_bangla_font():
    """Try to find a font that supports Bengali characters."""
    bangla_fonts = [
        'Noto Sans Bengali',
        'Kalpurush',
        'SolaimanLipi',
        'Vrinda',
        'Shonar Bangla',
        'Lohit Bengali',
        'FreeSans',
        'Arial Unicode MS',
        'Nirmala UI'
    ]
    
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    for font in bangla_fonts:
        if font in available_fonts:
            return font
    
    # Fallback to default
    return None


def load_confusions_top20(file_path):
    """Load top 20 confusions from CSV file."""
    df = pd.read_csv(file_path)
    return df


def load_error_dump(file_path):
    """Load detailed error dump with GT/pred pairs."""
    with open(file_path, 'r', encoding='utf-8') as f:
        errors = json.load(f)
    return errors


def extract_char_confusions(errors):
    """
    Extract character-level confusions from error dump.
    Returns a confusion matrix dictionary.
    """
    confusions = defaultdict(lambda: defaultdict(int))
    
    for error in errors:
        gt = error.get('gt', '')
        pred = error.get('pred', '')
        
        # Align characters using edit distance approach
        # Simple approach: count substitutions at each position
        min_len = min(len(gt), len(pred))
        
        for i in range(min_len):
            gt_char = gt[i]
            pred_char = pred[i]
            if gt_char != pred_char:
                confusions[gt_char][pred_char] += 1
        
        # Handle deletions (chars in gt but not in pred)
        if len(gt) > len(pred):
            for i in range(len(pred), len(gt)):
                confusions[gt[i]]['<DEL>'] += 1
        
        # Handle insertions (chars in pred but not in gt)
        if len(pred) > len(gt):
            for i in range(len(gt), len(pred)):
                confusions['<INS>'][pred[i]] += 1
    
    return confusions


def create_confusion_heatmap(confusions_df, output_path, title="Character Confusion Matrix"):
    """Create a heatmap visualization of character confusions."""
    
    # Get top confused characters
    top_n = 15
    
    # Aggregate confusions
    gt_totals = confusions_df.groupby('gt')['count'].sum().sort_values(ascending=False)
    top_gt_chars = gt_totals.head(top_n).index.tolist()
    
    pred_totals = confusions_df.groupby('pred')['count'].sum().sort_values(ascending=False)
    top_pred_chars = pred_totals.head(top_n).index.tolist()
    
    # Create matrix
    matrix = np.zeros((len(top_gt_chars), len(top_pred_chars)))
    
    for _, row in confusions_df.iterrows():
        gt, pred, count = row['gt'], row['pred'], row['count']
        if gt in top_gt_chars and pred in top_pred_chars:
            i = top_gt_chars.index(gt)
            j = top_pred_chars.index(pred)
            matrix[i, j] = count
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create heatmap
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
    cbar.ax.set_ylabel('Error Count', rotation=-90, va="bottom", fontsize=11)
    
    # Set ticks
    ax.set_xticks(np.arange(len(top_pred_chars)))
    ax.set_yticks(np.arange(len(top_gt_chars)))
    
    # Get font
    bangla_font = get_bangla_font()
    font_props = {'fontsize': 12}
    if bangla_font:
        font_props['fontname'] = bangla_font
    
    # Set labels with Bengali characters
    ax.set_xticklabels(top_pred_chars, **font_props)
    ax.set_yticklabels(top_gt_chars, **font_props)
    
    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    for i in range(len(top_gt_chars)):
        for j in range(len(top_pred_chars)):
            if matrix[i, j] > 0:
                text_color = "white" if matrix[i, j] > matrix.max() * 0.5 else "black"
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", 
                       color=text_color, fontsize=9)
    
    ax.set_xlabel('Predicted Character', fontsize=12, fontweight='bold')
    ax.set_ylabel('Ground Truth Character', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def create_confusion_bar_chart(confusions_df, output_path, title="Top Character Confusions"):
    """Create a bar chart of top confusions."""
    
    # Get top 20 confusions
    top_confusions = confusions_df.nlargest(20, 'count')
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create labels
    labels = [f"{row['gt']} → {row['pred']}" for _, row in top_confusions.iterrows()]
    counts = top_confusions['count'].values
    
    # Create bar colors based on count
    colors = plt.cm.YlOrRd(counts / counts.max())
    
    bars = ax.barh(range(len(labels)), counts, color=colors, edgecolor='darkred', linewidth=0.5)
    
    # Get font
    bangla_font = get_bangla_font()
    font_props = {'fontsize': 11}
    if bangla_font:
        font_props['fontname'] = bangla_font
    
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, **font_props)
    ax.invert_yaxis()
    
    # Add count labels on bars
    for i, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2,
               str(int(count)), va='center', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Error Count', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='x', alpha=0.3)
    
    # Add annotation
    ax.annotate('Most Common Character Substitutions', 
               xy=(0.02, 0.98), xycoords='axes fraction',
               fontsize=10, style='italic', color='gray',
               verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def create_error_category_chart(errors, output_path):
    """Categorize errors by type and create a pie/donut chart."""
    
    categories = {
        'Vowel Sign Errors': 0,
        'Consonant Errors': 0,
        'Nukta/Modifier Errors': 0,
        'Conjunct Errors': 0,
        'Complete Misread': 0,
        'Partial Match': 0,
    }
    
    # Bengali vowel signs (মাত্রা)
    vowel_signs = set('ািীুূৃেৈোৌ')
    # Bengali consonants
    consonants = set('কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়')
    # Modifiers
    modifiers = set('্ংঃঁ়')
    
    for error in errors:
        gt = error.get('gt', '')
        pred = error.get('pred', '')
        cer = error.get('cer', 0)
        
        if cer >= 0.9:
            categories['Complete Misread'] += 1
        elif cer <= 0.3:
            categories['Partial Match'] += 1
        else:
            # Analyze the type of error
            gt_set = set(gt)
            pred_set = set(pred)
            
            if gt_set & vowel_signs != pred_set & vowel_signs:
                categories['Vowel Sign Errors'] += 1
            elif gt_set & modifiers != pred_set & modifiers:
                categories['Nukta/Modifier Errors'] += 1
            elif '্' in gt or '্' in pred:
                categories['Conjunct Errors'] += 1
            else:
                categories['Consonant Errors'] += 1
    
    # Create donut chart
    fig, ax = plt.subplots(figsize=(10, 8))
    
    labels = list(categories.keys())
    sizes = list(categories.values())
    
    # Filter out zero values
    non_zero = [(l, s) for l, s in zip(labels, sizes) if s > 0]
    labels, sizes = zip(*non_zero) if non_zero else ([], [])
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                       colors=colors, pctdistance=0.75,
                                       wedgeprops=dict(width=0.5, edgecolor='white'))
    
    # Style the chart
    plt.setp(autotexts, size=10, weight="bold")
    plt.setp(texts, size=11)
    
    # Add center circle for donut effect
    centre_circle = plt.Circle((0, 0), 0.35, fc='white')
    ax.add_patch(centre_circle)
    
    # Add total in center
    total = sum(sizes)
    ax.text(0, 0, f'Total\n{total}', ha='center', va='center', fontsize=14, fontweight='bold')
    
    ax.set_title('Error Distribution by Category', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def create_cer_distribution(errors, output_path):
    """Create a histogram of Character Error Rates."""
    
    cer_values = [error.get('cer', 0) for error in errors]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create histogram
    n, bins, patches = ax.hist(cer_values, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    
    # Color code by severity
    for i, patch in enumerate(patches):
        if bins[i] < 0.2:
            patch.set_facecolor('green')
        elif bins[i] < 0.5:
            patch.set_facecolor('orange')
        else:
            patch.set_facecolor('red')
    
    # Add labels
    ax.set_xlabel('Character Error Rate (CER)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
    ax.set_title('Distribution of Character Error Rates', fontsize=14, fontweight='bold')
    
    # Add mean line
    mean_cer = np.mean(cer_values)
    ax.axvline(mean_cer, color='darkred', linestyle='--', linewidth=2, label=f'Mean CER: {mean_cer:.3f}')
    ax.legend(fontsize=11)
    
    # Add legend for colors
    ax.annotate('■ Low Error (<0.2)  ■ Medium (0.2-0.5)  ■ High (>0.5)',
               xy=(0.98, 0.98), xycoords='axes fraction',
               fontsize=10, ha='right', va='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def create_comprehensive_confusion_figure(confusions_df, errors, output_dir):
    """Create a comprehensive multi-panel confusion analysis figure."""
    
    fig = plt.figure(figsize=(16, 12))
    
    # Create grid layout
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Panel 1: Top confusions bar chart
    ax1 = fig.add_subplot(gs[0, 0])
    top_confusions = confusions_df.nlargest(15, 'count')
    labels = [f"{row['gt']}→{row['pred']}" for _, row in top_confusions.iterrows()]
    counts = top_confusions['count'].values
    colors = plt.cm.YlOrRd(counts / counts.max())
    bars = ax1.barh(range(len(labels)), counts, color=colors)
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlabel('Count', fontsize=10)
    ax1.set_title('Top 15 Character Confusions', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Panel 2: CER distribution
    ax2 = fig.add_subplot(gs[0, 1])
    cer_values = [error.get('cer', 0) for error in errors]
    n, bins, patches = ax2.hist(cer_values, bins=15, edgecolor='black', alpha=0.7)
    for i, patch in enumerate(patches):
        if bins[i] < 0.2:
            patch.set_facecolor('green')
        elif bins[i] < 0.5:
            patch.set_facecolor('orange')
        else:
            patch.set_facecolor('red')
    mean_cer = np.mean(cer_values)
    ax2.axvline(mean_cer, color='darkred', linestyle='--', linewidth=2)
    ax2.set_xlabel('CER', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title(f'CER Distribution (Mean: {mean_cer:.3f})', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Panel 3: Confusion heatmap (smaller version)
    ax3 = fig.add_subplot(gs[1, 0])
    top_n = 10
    gt_totals = confusions_df.groupby('gt')['count'].sum().sort_values(ascending=False)
    top_gt_chars = gt_totals.head(top_n).index.tolist()
    pred_totals = confusions_df.groupby('pred')['count'].sum().sort_values(ascending=False)
    top_pred_chars = pred_totals.head(top_n).index.tolist()
    
    matrix = np.zeros((len(top_gt_chars), len(top_pred_chars)))
    for _, row in confusions_df.iterrows():
        gt, pred, count = row['gt'], row['pred'], row['count']
        if gt in top_gt_chars and pred in top_pred_chars:
            i = top_gt_chars.index(gt)
            j = top_pred_chars.index(pred)
            matrix[i, j] = count
    
    im = ax3.imshow(matrix, cmap='YlOrRd', aspect='auto')
    ax3.set_xticks(np.arange(len(top_pred_chars)))
    ax3.set_yticks(np.arange(len(top_gt_chars)))
    ax3.set_xticklabels(top_pred_chars, fontsize=10)
    ax3.set_yticklabels(top_gt_chars, fontsize=10)
    plt.setp(ax3.get_xticklabels(), rotation=45, ha="right")
    ax3.set_xlabel('Predicted', fontsize=10)
    ax3.set_ylabel('Ground Truth', fontsize=10)
    ax3.set_title('Confusion Heatmap (Top 10)', fontsize=12, fontweight='bold')
    
    # Add colorbar
    cbar = fig.colorbar(im, ax=ax3, shrink=0.8)
    cbar.ax.set_ylabel('Count', fontsize=9)
    
    # Panel 4: Error category breakdown
    ax4 = fig.add_subplot(gs[1, 1])
    
    # Simplified categorization
    categories = {'Low CER (<0.2)': 0, 'Medium CER': 0, 'High CER (>0.5)': 0}
    for error in errors:
        cer = error.get('cer', 0)
        if cer < 0.2:
            categories['Low CER (<0.2)'] += 1
        elif cer < 0.5:
            categories['Medium CER'] += 1
        else:
            categories['High CER (>0.5)'] += 1
    
    colors_cat = ['green', 'orange', 'red']
    wedges, texts, autotexts = ax4.pie(list(categories.values()), 
                                        labels=list(categories.keys()),
                                        autopct='%1.1f%%',
                                        colors=colors_cat,
                                        pctdistance=0.75,
                                        wedgeprops=dict(width=0.5, edgecolor='white'))
    plt.setp(autotexts, size=10, weight="bold", color="white")
    centre_circle = plt.Circle((0, 0), 0.35, fc='white')
    ax4.add_patch(centre_circle)
    ax4.text(0, 0, f'{len(errors)}\nerrors', ha='center', va='center', fontsize=11, fontweight='bold')
    ax4.set_title('Error Severity Distribution', fontsize=12, fontweight='bold')
    
    fig.suptitle('Bangla OCR Recognition - Confusion Analysis', fontsize=16, fontweight='bold', y=0.98)
    
    output_path = output_dir / "confusion_analysis_comprehensive.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    return output_path


def main():
    print("=" * 60)
    print("Generating Confusion Matrix Visualizations")
    print("=" * 60)
    
    # Find confusion data files
    runs_dir = PROJECT_ROOT / "stupid_again" / "manifests_combined" / "runs"
    
    # Try to find the most recent/best confusion data
    confusion_files = [
        PROJECT_ROOT / "sample_images" / "recognition_eval_samples" / "confusions_top20.csv",
        runs_dir / "rec_hybrid_combined_v2" / "confusions_top20.csv",
    ]
    
    error_dump_files = [
        runs_dir / "rec_hybrid2_grapheme_full" / "eval_error_dump" / "error_dump.json",
    ]
    
    output_dir = PROJECT_ROOT / "curvesfigures"
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    confusions_df = None
    errors = None
    
    for cf in confusion_files:
        if cf.exists():
            confusions_df = load_confusions_top20(cf)
            print(f"Loaded confusions from: {cf.name}")
            break
    
    for ef in error_dump_files:
        if ef.exists():
            errors = load_error_dump(ef)
            print(f"Loaded {len(errors)} errors from: {ef.name}")
            break
    
    if confusions_df is None:
        print("ERROR: No confusion data found!")
        return
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # 1. Confusion heatmap
    heatmap_path = create_confusion_heatmap(
        confusions_df, 
        output_dir / "confusion_matrix_heatmap.png",
        "Character-Level Confusion Matrix"
    )
    print(f"  Created: {heatmap_path.name}")
    
    # 2. Top confusions bar chart
    bar_path = create_confusion_bar_chart(
        confusions_df,
        output_dir / "confusion_top20_bar.png",
        "Top 20 Character Substitution Errors"
    )
    print(f"  Created: {bar_path.name}")
    
    if errors:
        # 3. Error category chart
        category_path = create_error_category_chart(
            errors,
            output_dir / "error_category_distribution.png"
        )
        print(f"  Created: {category_path.name}")
        
        # 4. CER distribution
        cer_path = create_cer_distribution(
            errors,
            output_dir / "cer_distribution_histogram.png"
        )
        print(f"  Created: {cer_path.name}")
        
        # 5. Comprehensive figure
        comp_path = create_comprehensive_confusion_figure(
            confusions_df, errors, output_dir
        )
        print(f"  Created: {comp_path.name}")
    
    print("\n" + "=" * 60)
    print("Done! Check the curvesfigures folder for the generated images.")
    print("=" * 60)


if __name__ == "__main__":
    main()
