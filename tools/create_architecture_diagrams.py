#!/usr/bin/env python3
"""
Create architecture diagrams for methodology section
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
import numpy as np
from pathlib import Path

def create_detection_architecture():
    """Create MobileNetV3 + DB-like segmentation architecture diagram"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # Colors
    input_color = '#74B9FF'
    backbone_color = '#00B894'
    decoder_color = '#FDCB6E'
    output_color = '#E17055'
    arrow_color = '#2D3436'
    
    # Input Image
    input_box = FancyBboxPatch(
        (1, 7), 2.5, 1.5,
        boxstyle="round,pad=0.1",
        facecolor=input_color,
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(input_box)
    ax.text(2.25, 7.75, 'Input Image\n(H×W×3)', ha='center', va='center', 
           fontsize=11, fontweight='bold', color='white')
    
    # MobileNetV3 Backbone
    backbone_layers = [
        {'name': 'Conv2d\n3→16', 'pos': (5, 8.5), 'size': (1.5, 0.8)},
        {'name': 'InvertedRes\nBlocks', 'pos': (7, 8.5), 'size': (1.8, 0.8)},
        {'name': 'Conv2d\n96→576', 'pos': (9.5, 8.5), 'size': (1.5, 0.8)},
        {'name': 'AdaptivePool\n576→256', 'pos': (11.5, 8.5), 'size': (1.8, 0.8)}
    ]
    
    for layer in backbone_layers:
        box = FancyBboxPatch(
            layer['pos'], layer['size'][0], layer['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=backbone_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2, layer['pos'][1] + layer['size'][1]/2,
               layer['name'], ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # MobileNetV3 Label
    ax.text(8.25, 9.8, 'MobileNetV3 Large Backbone (Pretrained)', 
           ha='center', va='center', fontsize=12, fontweight='bold', color=backbone_color,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=backbone_color, linewidth=2))
    
    # Decoder Layers
    decoder_layers = [
        {'name': 'Upsample\n256→128', 'pos': (5, 6), 'size': (1.8, 0.8)},
        {'name': 'Conv2d\n128→64', 'pos': (7.5, 6), 'size': (1.5, 0.8)},
        {'name': 'Upsample\n64→32', 'pos': (9.5, 6), 'size': (1.5, 0.8)},
        {'name': 'Conv2d\n32→1', 'pos': (11.5, 6), 'size': (1.5, 0.8)}
    ]
    
    for layer in decoder_layers:
        box = FancyBboxPatch(
            layer['pos'], layer['size'][0], layer['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=decoder_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2, layer['pos'][1] + layer['size'][1]/2,
               layer['name'], ha='center', va='center', fontsize=9, fontweight='bold', color='black')
    
    # Decoder Label
    ax.text(8.25, 7.2, 'Lightweight Decoder (Upsampling + Conv)', 
           ha='center', va='center', fontsize=12, fontweight='bold', color='#B8860B',
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor='#B8860B', linewidth=2))
    
    # Post-processing
    postproc_steps = [
        {'name': 'Sigmoid\nActivation', 'pos': (5, 4), 'size': (1.5, 0.8)},
        {'name': 'Threshold\n(0.35)', 'pos': (7, 4), 'size': (1.5, 0.8)},
        {'name': 'Contour\nDetection', 'pos': (9, 4), 'size': (1.5, 0.8)},
        {'name': 'Bounding\nBoxes', 'pos': (11, 4), 'size': (1.5, 0.8)}
    ]
    
    for step in postproc_steps:
        box = FancyBboxPatch(
            step['pos'], step['size'][0], step['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=output_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(step['pos'][0] + step['size'][0]/2, step['pos'][1] + step['size'][1]/2,
               step['name'], ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Post-processing Label
    ax.text(8, 5.2, 'Post-processing Pipeline', 
           ha='center', va='center', fontsize=12, fontweight='bold', color=output_color,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=output_color, linewidth=2))
    
    # Final Output
    final_box = FancyBboxPatch(
        (13.5, 4), 2.5, 0.8,
        boxstyle="round,pad=0.1",
        facecolor='#6C5CE7',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(final_box)
    ax.text(14.75, 4.4, 'Text Region\nCoordinates', ha='center', va='center', 
           fontsize=11, fontweight='bold', color='white')
    
    # Arrows - Main flow
    arrow_positions = [
        ((3.5, 7.75), (5, 8.9)),  # Input to backbone
        ((6.5, 8.9), (7, 8.9)),   # Between backbone layers
        ((8.8, 8.9), (9.5, 8.9)),
        ((11, 8.9), (11.5, 8.9)),
        ((12.4, 8.5), (12.4, 6.8)),  # Backbone to decoder (vertical)
        ((12.4, 6.4), (11.5, 6.4)),  # Into decoder
        ((11, 6.4), (9.5, 6.4)),     # Between decoder layers
        ((9, 6.4), (7.5, 6.4)),
        ((7, 6.4), (5, 6.4)),
        ((5.9, 6), (5.9, 4.8)),      # Decoder to postproc (vertical)
        ((6.5, 4.4), (7, 4.4)),      # Between postproc steps
        ((8.5, 4.4), (9, 4.4)),
        ((10.5, 4.4), (11, 4.4)),
        ((12.5, 4.4), (13.5, 4.4))   # To final output
    ]
    
    for start, end in arrow_positions:
        arrow = FancyArrowPatch(start, end, arrowstyle='->', mutation_scale=15,
                               color=arrow_color, linewidth=2)
        ax.add_patch(arrow)
    
    # Loss Function Box
    loss_box = FancyBboxPatch(
        (1, 2), 4, 1.2,
        boxstyle="round,pad=0.1",
        facecolor='#FF7675',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(loss_box)
    ax.text(3, 2.6, 'Combined Loss Function\nBCE Loss (α=0.7) + Dice Loss (β=0.3)', 
           ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Training Details Box
    train_box = FancyBboxPatch(
        (13, 2), 4, 1.2,
        boxstyle="round,pad=0.1",
        facecolor='#A29BFE',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(train_box)
    ax.text(15, 2.6, 'Training Configuration\nAdam (lr=1e-3), Batch=4\n100 epochs, Early stopping', 
           ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    
    # Title
    ax.text(8.5, 11, 'Custom MobileNetV3 + DB-like Segmentation Architecture',
           ha='center', va='center', fontsize=16, fontweight='bold')
    ax.text(8.5, 10.4, 'Text Detection Model for Bengali-English Handwritten Documents',
           ha='center', va='center', fontsize=12, style='italic')
    
    # Three Models Note
    ax.text(8.5, 0.5, '📝 Note: Three separate models trained for Original, CLAHE, and High-boost variants',
           ha='center', va='center', fontsize=12, fontweight='bold', color='#E84393',
           bbox=dict(boxstyle="round,pad=0.5", facecolor='#FFE5F1', edgecolor='#E84393', linewidth=2))
    
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Save
    output_dir = Path("sample_images")
    plt.tight_layout()
    plt.savefig(output_dir / 'detection_architecture_diagram.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("✅ Created detection architecture diagram")

def create_recognition_architecture():
    """Create CRNN + Attention recognition architecture diagram"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    
    # Colors
    input_color = '#74B9FF'
    vgg_color = '#00B894'
    lstm_color = '#FDCB6E'
    attention_color = '#E17055'
    output_color = '#6C5CE7'
    arrow_color = '#2D3436'
    
    # Input
    input_box = FancyBboxPatch(
        (1, 10), 2.5, 1,
        boxstyle="round,pad=0.1",
        facecolor=input_color,
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(input_box)
    ax.text(2.25, 10.5, 'Text Crop\n(H=128, W=var)', ha='center', va='center', 
           fontsize=11, fontweight='bold', color='white')
    
    # VGG16 Backbone
    vgg_layers = [
        {'name': 'Conv Block 1\n64 filters', 'pos': (5, 10.5), 'size': (1.8, 0.8)},
        {'name': 'Conv Block 2\n128 filters', 'pos': (7.2, 10.5), 'size': (1.8, 0.8)},
        {'name': 'Conv Block 3\n256 filters', 'pos': (9.4, 10.5), 'size': (1.8, 0.8)},
        {'name': 'Conv Block 4\n512 filters', 'pos': (11.6, 10.5), 'size': (1.8, 0.8)},
        {'name': 'Conv Block 5\n512 filters', 'pos': (13.8, 10.5), 'size': (1.8, 0.8)}
    ]
    
    for layer in vgg_layers:
        box = FancyBboxPatch(
            layer['pos'], layer['size'][0], layer['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=vgg_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2, layer['pos'][1] + layer['size'][1]/2,
               layer['name'], ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # VGG16 Label
    ax.text(9.7, 11.8, 'VGG16_bn Backbone (Pretrained ImageNet)', 
           ha='center', va='center', fontsize=12, fontweight='bold', color=vgg_color,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=vgg_color, linewidth=2))
    
    # Feature Maps
    feature_box = FancyBboxPatch(
        (7, 8.5), 5, 1,
        boxstyle="round,pad=0.1",
        facecolor='#DDA0DD',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(feature_box)
    ax.text(9.5, 9, 'Feature Sequence\n(W/4, 512) → (W/4, 256)', ha='center', va='center', 
           fontsize=11, fontweight='bold', color='black')
    
    # BiLSTM
    lstm_box = FancyBboxPatch(
        (3, 6.5), 10, 1.2,
        boxstyle="round,pad=0.1",
        facecolor=lstm_color,
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(lstm_box)
    ax.text(8, 7.1, 'Bidirectional LSTM (1 layer, 128 hidden units)\nForward LSTM + Backward LSTM → Concat (256 dim)', 
           ha='center', va='center', fontsize=11, fontweight='bold', color='black')
    
    # Attention Mechanism
    attention_components = [
        {'name': 'Query\n(Q)', 'pos': (2, 4.5), 'size': (1.5, 0.8)},
        {'name': 'Key\n(K)', 'pos': (4, 4.5), 'size': (1.5, 0.8)},
        {'name': 'Value\n(V)', 'pos': (6, 4.5), 'size': (1.5, 0.8)},
        {'name': 'Multi-Head\nAttention\n(4 heads)', 'pos': (8.5, 4.5), 'size': (2.5, 0.8)},
        {'name': 'Layer\nNorm', 'pos': (12, 4.5), 'size': (1.5, 0.8)},
        {'name': 'Residual\nConnection', 'pos': (14, 4.5), 'size': (1.8, 0.8)}
    ]
    
    for comp in attention_components:
        box = FancyBboxPatch(
            comp['pos'], comp['size'][0], comp['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=attention_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(comp['pos'][0] + comp['size'][0]/2, comp['pos'][1] + comp['size'][1]/2,
               comp['name'], ha='center', va='center', fontsize=9, fontweight='bold', color='white')
    
    # Attention Label
    ax.text(8.5, 5.8, 'MultiheadAttention (4 heads, 256 embed_dim, dropout=0.1)', 
           ha='center', va='center', fontsize=12, fontweight='bold', color=attention_color,
           bbox=dict(boxstyle="round,pad=0.3", facecolor='white', edgecolor=attention_color, linewidth=2))
    
    # Output Layers
    output_layers = [
        {'name': 'Linear Layer\n(256 → vocab_size)', 'pos': (4, 2.5), 'size': (3, 0.8)},
        {'name': 'CTC Loss\n+ Label Smoothing', 'pos': (8.5, 2.5), 'size': (3, 0.8)},
        {'name': 'Text Output\n(Bengali + English)', 'pos': (12.5, 2.5), 'size': (3, 0.8)}
    ]
    
    for layer in output_layers:
        box = FancyBboxPatch(
            layer['pos'], layer['size'][0], layer['size'][1],
            boxstyle="round,pad=0.05",
            facecolor=output_color,
            edgecolor='black',
            linewidth=1
        )
        ax.add_patch(box)
        ax.text(layer['pos'][0] + layer['size'][0]/2, layer['pos'][1] + layer['size'][1]/2,
               layer['name'], ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Arrows - Main flow
    main_arrows = [
        ((3.5, 10.5), (5, 10.9)),     # Input to VGG
        ((6.8, 10.9), (7.2, 10.9)),   # Between VGG blocks
        ((9, 10.9), (9.4, 10.9)),
        ((11.2, 10.9), (11.6, 10.9)),
        ((13.4, 10.9), (13.8, 10.9)),
        ((14.7, 10.5), (14.7, 9.5)),  # VGG to features (vertical)
        ((12, 9), (8, 7.7)),          # Features to LSTM
        ((8, 6.5), (8, 5.8)),         # LSTM to attention (vertical)
        ((2.75, 5.3), (2.75, 4.5)),   # LSTM to Q (vertical)
        ((4.75, 5.3), (4.75, 4.5)),   # LSTM to K (vertical)
        ((6.75, 5.3), (6.75, 4.5)),   # LSTM to V (vertical)
        ((7.5, 4.9), (8.5, 4.9)),     # QKV to attention
        ((11, 4.9), (12, 4.9)),       # Attention to LayerNorm
        ((13.5, 4.9), (14, 4.9)),     # LayerNorm to Residual
        ((8.9, 4.5), (8.9, 3.3)),     # Attention to Linear (vertical)
        ((5.5, 3.3), (5.5, 2.5)),     # To Linear (vertical)
        ((7, 2.9), (8.5, 2.9)),       # Linear to CTC
        ((11.5, 2.9), (12.5, 2.9))    # CTC to Output
    ]
    
    for start, end in main_arrows:
        arrow = FancyArrowPatch(start, end, arrowstyle='->', mutation_scale=12,
                               color=arrow_color, linewidth=1.5)
        ax.add_patch(arrow)
    
    # Residual connection arrow (curved)
    residual_arrow = FancyArrowPatch(
        (14.9, 4.9), (8.9, 3.8),
        arrowstyle='->', mutation_scale=12,
        color='red', linewidth=2, linestyle='--',
        connectionstyle="arc3,rad=0.3"
    )
    ax.add_patch(residual_arrow)
    ax.text(13, 3.5, 'Residual\nConnection', ha='center', va='center', 
           fontsize=9, fontweight='bold', color='red')
    
    # Training Details
    train_details = FancyBboxPatch(
        (1, 0.5), 6, 1.2,
        boxstyle="round,pad=0.1",
        facecolor='#FF7675',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(train_details)
    ax.text(4, 1.1, 'Training Configuration\nAdam (lr=2e-4), Batch=12, Epochs=200\nGradient Clipping=5.0, Patience=25', 
           ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Dataset Info
    dataset_info = FancyBboxPatch(
        (9, 0.5), 6, 1.2,
        boxstyle="round,pad=0.1",
        facecolor='#A29BFE',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(dataset_info)
    ax.text(12, 1.1, 'Combined Dataset\n59,457 samples (10.5× expansion)\nOriginal + CLAHE + High-boost', 
           ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    
    # Title
    ax.text(8.5, 13, 'CRNN + MultiheadAttention Recognition Architecture',
           ha='center', va='center', fontsize=16, fontweight='bold')
    ax.text(8.5, 12.4, 'Enhanced Text Recognition for Bengali-English Handwritten Text',
           ha='center', va='center', fontsize=12, style='italic')
    
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # Save
    output_dir = Path("sample_images")
    plt.tight_layout()
    plt.savefig(output_dir / 'recognition_architecture_diagram.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    
    print("✅ Created recognition architecture diagram")

def main():
    """Generate both architecture diagrams"""
    
    print("🚀 Creating architecture diagrams for methodology section...")
    
    create_detection_architecture()
    create_recognition_architecture()
    
    print("\n✅ Both architecture diagrams created in sample_images/:")
    print("   📄 detection_architecture_diagram.png")
    print("   📄 recognition_architecture_diagram.png")
    print("\n🎉 Architecture diagrams complete!")

if __name__ == "__main__":
    main()
