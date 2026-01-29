#!/usr/bin/env python3
"""
Create a clean, professional methodology framework diagram
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
import numpy as np
from pathlib import Path

def create_clean_methodology_framework():
    """Create a clean, professional methodology framework diagram"""
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    
    # Professional color palette
    phase_color = '#2E86AB'      # Professional blue
    principle_color = '#A23B72'   # Professional purple
    feedback_color = '#F18F01'    # Professional orange
    bg_color = '#F8F9FA'         # Light background
    text_color = '#2C3E50'       # Dark text
    
    # Set background
    ax.set_facecolor(bg_color)
    
    # Main research phases (horizontal flow)
    phases = [
        {'name': 'Data Collection\n& Preparation', 'pos': (1.5, 6), 'details': '• BanglaWriting dataset\n• 450 images, 5 sources\n• Annotation & splitting'},
        {'name': 'Preprocessing\nOptimization', 'pos': (4, 6), 'details': '• Original, CLAHE,\n  High-boost variants\n• Dataset expansion'},
        {'name': 'Model Architecture\nDesign', 'pos': (6.5, 6), 'details': '• MobileNetV3 detection\n• CRNN+Attention\n• Custom enhancements'},
        {'name': 'Training &\nOptimization', 'pos': (9, 6), 'details': '• Multi-model strategy\n• Smart checkpoints\n• Advanced augmentation'},
        {'name': 'Evaluation &\nValidation', 'pos': (11.5, 6), 'details': '• Detection metrics\n• Recognition CER/WER\n• Error analysis'}
    ]
    
    # Draw main phase boxes with clean design
    for i, phase in enumerate(phases):
        # Main phase box
        box = FancyBboxPatch(
            (phase['pos'][0]-0.7, phase['pos'][1]-0.6), 1.4, 1.2,
            boxstyle="round,pad=0.05", 
            facecolor=phase_color, 
            edgecolor='white', 
            linewidth=2,
            alpha=0.9
        )
        ax.add_patch(box)
        
        # Phase number circle
        circle = Circle((phase['pos'][0]-0.5, phase['pos'][1]+0.4), 0.15, 
                       facecolor='white', edgecolor=phase_color, linewidth=2)
        ax.add_patch(circle)
        ax.text(phase['pos'][0]-0.5, phase['pos'][1]+0.4, str(i+1), 
               ha='center', va='center', fontsize=10, fontweight='bold', color=phase_color)
        
        # Phase title
        ax.text(phase['pos'][0], phase['pos'][1], phase['name'], 
               ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        
        # Phase details (below)
        ax.text(phase['pos'][0], phase['pos'][1]-1.5, phase['details'],
               ha='center', va='top', fontsize=8, color=text_color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8, edgecolor='#E0E0E0'))
    
    # Clean arrows between phases
    for i in range(len(phases)-1):
        start_x = phases[i]['pos'][0] + 0.7
        end_x = phases[i+1]['pos'][0] - 0.7
        y = phases[i]['pos'][1]
        
        arrow = FancyArrowPatch(
            (start_x, y), (end_x, y),
            arrowstyle='->', mutation_scale=20, 
            color=text_color, linewidth=2.5
        )
        ax.add_patch(arrow)
    
    # Design principles (corners)
    principles = [
        {'name': 'SCALABILITY', 'pos': (1, 8.5), 'desc': 'Handle varying document\nsizes & text densities'},
        {'name': 'ACCURACY', 'pos': (12, 8.5), 'desc': 'Minimize CER/WER\nfor Bengali script'},
        {'name': 'ROBUSTNESS', 'pos': (1, 2.5), 'desc': 'Resilient to handwriting\nvariations & artifacts'},
        {'name': 'EFFICIENCY', 'pos': (12, 2.5), 'desc': 'Balanced complexity for\npractical deployment'}
    ]
    
    for principle in principles:
        # Principle box with clean design
        p_box = FancyBboxPatch(
            (principle['pos'][0]-0.8, principle['pos'][1]-0.5), 1.6, 1,
            boxstyle="round,pad=0.05",
            facecolor=principle_color,
            edgecolor='white',
            linewidth=2,
            alpha=0.9
        )
        ax.add_patch(p_box)
        
        # Principle title
        ax.text(principle['pos'][0], principle['pos'][1]+0.1, principle['name'],
               ha='center', va='center', fontsize=9, fontweight='bold', color='white')
        
        # Principle description
        ax.text(principle['pos'][0], principle['pos'][1]-0.25, principle['desc'],
               ha='center', va='center', fontsize=7, color='white')
    
    # Feedback loop (clean curved arrow)
    feedback_arrow = FancyArrowPatch(
        (11, 4.5), (2.5, 4.5),
        arrowstyle='->', mutation_scale=20,
        color=feedback_color, linewidth=3,
        linestyle='--',
        connectionstyle="arc3,rad=-0.2"
    )
    ax.add_patch(feedback_arrow)
    
    # Feedback label
    ax.text(6.5, 4, 'Iterative Refinement & Performance Feedback',
           ha='center', va='center', fontsize=11, fontweight='bold', color=feedback_color,
           bbox=dict(boxstyle="round,pad=0.4", facecolor='white', edgecolor=feedback_color, linewidth=2))
    
    # Central methodology box
    method_box = FancyBboxPatch(
        (5, 6), 3, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='white',
        edgecolor=text_color,
        linewidth=2,
        alpha=0.95
    )
    ax.add_patch(method_box)
    
    ax.text(6.5, 6.75, 'EXPERIMENTAL DESIGN', ha='center', va='center', 
           fontsize=12, fontweight='bold', color=text_color)
    ax.text(6.5, 6.25, 'Systematic Development Approach', ha='center', va='center', 
           fontsize=10, style='italic', color=text_color)
    
    # Title with clean typography
    ax.text(6.5, 9.5, 'Research Methodology Framework',
           ha='center', va='center', fontsize=18, fontweight='bold', color=text_color)
    ax.text(6.5, 9, 'Bengali-English OCR System Development',
           ha='center', va='center', fontsize=14, color=text_color, style='italic')
    
    # Clean legend
    legend_elements = [
        patches.Rectangle((0, 0), 1, 1, facecolor=phase_color, label='Research Phases'),
        patches.Rectangle((0, 0), 1, 1, facecolor=principle_color, label='Design Principles'),
        patches.Rectangle((0, 0), 1, 1, facecolor=feedback_color, label='Feedback Loop')
    ]
    
    legend = ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98),
                      fontsize=10, framealpha=0.9, edgecolor='#E0E0E0')
    legend.get_frame().set_facecolor('white')
    
    # Set clean limits and remove axes
    ax.set_xlim(0, 13)
    ax.set_ylim(1, 10)
    ax.axis('off')
    
    # Save with high quality
    output_dir = Path("sample_images")
    plt.tight_layout()
    plt.savefig(output_dir / 'methodology_framework_clean.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("✅ Created clean methodology framework diagram")

def main():
    """Generate clean methodology framework diagram"""
    print("🚀 Creating clean, professional methodology framework diagram...")
    create_clean_methodology_framework()
    print("📁 Saved as: sample_images/methodology_framework_clean.png")
    print("🎉 Clean methodology framework diagram complete!")

if __name__ == "__main__":
    main()
