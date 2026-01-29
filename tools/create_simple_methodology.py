#!/usr/bin/env python3
"""
Create a simple, clean methodology flowchart
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

def create_simple_methodology():
    """Create a simple, thesis-appropriate methodology flowchart"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Clean colors
    box_color = '#3498DB'
    arrow_color = '#2C3E50'
    text_color = '#2C3E50'
    
    # Simple vertical flow
    steps = [
        {'name': 'Dataset Preparation', 'detail': 'BanglaWriting dataset (450 images)\nAnnotation & train/val/test split (70/15/15)', 'y': 6.5},
        {'name': 'Preprocessing Enhancement', 'detail': 'Original, CLAHE, High-boost variants\nDataset expansion (5,663 → 59,457 samples)', 'y': 5},
        {'name': 'Model Architecture Design', 'detail': 'Detection: MobileNetV3 + DB segmentation\nRecognition: CRNN + MultiheadAttention', 'y': 3.5},
        {'name': 'Training & Optimization', 'detail': '3 detection models + 1 combined recognition model\nSmart checkpointing & advanced augmentation', 'y': 2},
        {'name': 'Evaluation & Analysis', 'detail': 'Detection metrics (mAP, F1) & Recognition metrics (CER, WER)\nError analysis & performance comparison', 'y': 0.5}
    ]
    
    # Draw boxes and text
    for i, step in enumerate(steps):
        # Main box
        box = FancyBboxPatch(
            (2, step['y']-0.4), 8, 0.8,
            boxstyle="round,pad=0.05",
            facecolor=box_color,
            edgecolor='white',
            linewidth=2,
            alpha=0.9
        )
        ax.add_patch(box)
        
        # Step number
        ax.text(1.2, step['y'], f"{i+1}", ha='center', va='center', 
               fontsize=14, fontweight='bold', color=box_color,
               bbox=dict(boxstyle="circle,pad=0.3", facecolor='white', edgecolor=box_color, linewidth=2))
        
        # Step name
        ax.text(6, step['y']+0.1, step['name'], ha='center', va='center', 
               fontsize=12, fontweight='bold', color='white')
        
        # Step details
        ax.text(6, step['y']-0.2, step['detail'], ha='center', va='center', 
               fontsize=9, color='white')
        
        # Arrow to next step
        if i < len(steps) - 1:
            arrow = FancyArrowPatch(
                (6, step['y']-0.4), (6, steps[i+1]['y']+0.4),
                arrowstyle='->', mutation_scale=20,
                color=arrow_color, linewidth=2.5
            )
            ax.add_patch(arrow)
    
    # Title
    ax.text(6, 7.5, 'Research Methodology Overview', ha='center', va='center', 
           fontsize=16, fontweight='bold', color=text_color)
    ax.text(6, 7.1, 'Bengali-English OCR System Development Process', ha='center', va='center', 
           fontsize=12, color=text_color, style='italic')
    
    # Set limits and clean up
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.5, 8)
    ax.axis('off')
    ax.set_facecolor('white')
    
    # Save
    output_dir = Path("sample_images")
    plt.tight_layout()
    plt.savefig(output_dir / 'methodology_simple_flowchart.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("✅ Created simple methodology flowchart")

def main():
    print("🚀 Creating simple methodology flowchart...")
    create_simple_methodology()
    print("📁 Saved as: sample_images/methodology_simple_flowchart.png")
    print("🎉 Simple methodology flowchart complete!")

if __name__ == "__main__":
    main()
