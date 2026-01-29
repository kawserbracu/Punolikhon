#!/usr/bin/env python3
"""
Create methodology framework diagram for Chapter 4.1.1
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
from pathlib import Path

def create_methodology_framework():
    """Create comprehensive methodology framework diagram"""
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    
    # Define colors
    phase_color = '#74B9FF'
    principle_color = '#00B894'
    feedback_color = '#E17055'
    arrow_color = '#2D3436'
    
    # Phase boxes - main workflow
    phases = [
        {'name': 'Data Collection\n& Preparation', 'pos': (2, 8), 'details': '• BanglaWriting dataset\n• 450 images, 5 sources\n• Label Studio annotations\n• Train/Val/Test splits'},
        {'name': 'Preprocessing\nOptimization', 'pos': (6, 8), 'details': '• Original baseline\n• CLAHE enhancement\n• High-boost filtering\n• Dataset expansion'},
        {'name': 'Model Architecture\nDesign', 'pos': (10, 8), 'details': '• MobileNetV3 detection\n• CRNN+Attention recognition\n• CTC loss integration\n• Faculty requirements'},
        {'name': 'Training &\nOptimization', 'pos': (14, 8), 'details': '• Smart checkpoints\n• Combined dataset\n• Advanced augmentation\n• Multi-model strategy'},
        {'name': 'Evaluation &\nValidation', 'pos': (18, 8), 'details': '• Detection metrics\n• Recognition CER/WER\n• Error analysis\n• Performance comparison'}
    ]
    
    # Draw phase boxes
    phase_boxes = []
    for i, phase in enumerate(phases):
        # Main phase box
        box = FancyBboxPatch(
            (phase['pos'][0]-1, phase['pos'][1]-0.8), 2.5, 1.6,
            boxstyle="round,pad=0.1", 
            facecolor=phase_color, 
            edgecolor='black', 
            linewidth=2,
            alpha=0.8
        )
        ax.add_patch(box)
        phase_boxes.append(box)
        
        # Phase title
        ax.text(phase['pos'][0]+0.25, phase['pos'][1], phase['name'], 
               ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        
        # Phase details (below)
        ax.text(phase['pos'][0]+0.25, phase['pos'][1]-2, phase['details'],
               ha='center', va='top', fontsize=9, 
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    # Forward arrows between phases
    for i in range(len(phases)-1):
        start_x = phases[i]['pos'][0] + 1.5
        end_x = phases[i+1]['pos'][0] - 1
        y = phases[i]['pos'][1]
        
        arrow = patches.FancyArrowPatch(
            (start_x, y), (end_x, y),
            arrowstyle='->', mutation_scale=20, 
            color=arrow_color, linewidth=3
        )
        ax.add_patch(arrow)
    
    # Feedback loop (bottom)
    feedback_y = 4
    
    # Feedback arrow (right to left)
    feedback_arrow = patches.FancyArrowPatch(
        (17, feedback_y), (3, feedback_y),
        arrowstyle='->', mutation_scale=20,
        color=feedback_color, linewidth=3,
        linestyle='--'
    )
    ax.add_patch(feedback_arrow)
    
    # Feedback label
    ax.text(10, feedback_y-0.5, 'Iterative Refinement & Performance Feedback',
           ha='center', va='center', fontsize=12, fontweight='bold', color=feedback_color,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=feedback_color, linewidth=2))
    
    # Vertical feedback connections
    for i, phase in enumerate(phases):
        if i > 0:  # Skip first phase
            feedback_conn = patches.ConnectionPatch(
                (phase['pos'][0]+0.25, phase['pos'][1]-0.8), 
                (phase['pos'][0]+0.25, feedback_y+0.3),
                "data", "data", 
                arrowstyle='-', 
                color=feedback_color, 
                linewidth=2, 
                linestyle=':'
            )
            ax.add_patch(feedback_conn)
    
    # Design Principles (surrounding context)
    principles = [
        {'name': 'SCALABILITY', 'pos': (1, 11), 'desc': 'Handle varying\ndocument sizes\n& text densities'},
        {'name': 'ACCURACY', 'pos': (10, 11.5), 'desc': 'Minimize CER/WER\nfor Bengali script'},
        {'name': 'ROBUSTNESS', 'pos': (19, 11), 'desc': 'Resilient to\nhandwriting variations\n& imaging artifacts'},
        {'name': 'MODULARITY', 'pos': (1, 1), 'desc': 'Independent\ndetection & recognition\noptimization'},
        {'name': 'EFFICIENCY', 'pos': (19, 1), 'desc': 'Balanced complexity\nfor practical\ndeployment'}
    ]
    
    for principle in principles:
        # Principle box
        p_box = FancyBboxPatch(
            (principle['pos'][0]-0.8, principle['pos'][1]-0.6), 2.2, 1.2,
            boxstyle="round,pad=0.1",
            facecolor=principle_color,
            edgecolor='black',
            linewidth=1,
            alpha=0.7
        )
        ax.add_patch(p_box)
        
        # Principle title
        ax.text(principle['pos'][0]+0.3, principle['pos'][1]+0.2, principle['name'],
               ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        
        # Principle description
        ax.text(principle['pos'][0]+0.3, principle['pos'][1]-0.3, principle['desc'],
               ha='center', va='center', fontsize=8, color='white')
    
    # Experimental Design Box (center)
    exp_box = FancyBboxPatch(
        (8, 5), 4, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='#FDCB6E',
        edgecolor='black',
        linewidth=2,
        alpha=0.9
    )
    ax.add_patch(exp_box)
    
    ax.text(10, 5.75, 'EXPERIMENTAL DESIGN', ha='center', va='center', 
           fontsize=12, fontweight='bold', color='black')
    ax.text(10, 5.25, '• Controlled comparisons\n• Multi-factorial analysis\n• Performance-driven optimization',
           ha='center', va='center', fontsize=10, color='black')
    
    # Title
    ax.text(10, 13, 'Bengali-English OCR Research Methodology Framework',
           ha='center', va='center', fontsize=16, fontweight='bold')
    
    # Subtitle
    ax.text(10, 12.3, 'Systematic Approach for Handwritten Text Recognition System Development',
           ha='center', va='center', fontsize=12, style='italic')
    
    # Legend
    legend_elements = [
        patches.Patch(color=phase_color, label='Research Phases'),
        patches.Patch(color=principle_color, label='Design Principles'),
        patches.Patch(color='#FDCB6E', label='Experimental Design'),
        patches.Patch(color=feedback_color, label='Iterative Feedback')
    ]
    
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.98),
             fontsize=10, framealpha=0.9)
    
    # Set limits and remove axes
    ax.set_xlim(-1, 21)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # Save figure
    output_dir = Path("methodology_diagrams")
    output_dir.mkdir(exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'methodology_framework.png', dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("✅ Created methodology framework diagram")
    print("📁 Saved as: methodology_diagrams/methodology_framework.png")

def main():
    """Generate methodology framework diagram"""
    print("🚀 Creating methodology framework diagram for Chapter 4.1.1...")
    create_methodology_framework()
    print("🎉 Methodology framework diagram complete!")

if __name__ == "__main__":
    main()
