import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.path as mpath

def draw_box(ax, x, y, w, h, text, color='#e1f5fe', edge='#01579b'):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", 
                                  linewidth=1, edgecolor=edge, facecolor=color)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=9, fontweight='bold', wrap=True)
    return (x + w/2, y)  # Return bottom center

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.5, color='gray'))

def main():
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    
    # Title
    ax.text(50, 98, "Dataset Expansion Pipeline", ha='center', fontsize=16, fontweight='bold')
    
    # Stage 1: Sources (Row 1)
    ax.text(50, 94, "Stage 1: Source Collection", ha='center', fontsize=12, color='#01579b')
    
    sources = [
        ("d1\n85 pgs", 10), ("d2\n47 pgs", 22), ("d3\n20 pgs", 34),
        ("d4\n38 pgs", 46), ("d5\n361 pgs", 58), ("d6\n331 pgs", 70), ("RAW\n543 pgs", 82)
    ]
    
    src_coords = []
    width = 8
    for name, x in sources:
        # Top row boxes
        draw_box(ax, x-3, 85, 6, 5, name)
        src_coords.append((x, 85)) # Bottom of box
        
    # Pool Node
    pool_xy = draw_box(ax, 40, 75, 20, 5, "Total Source\n~1,425 Images", color='#e1f5fe')
    
    # Arrows from sources to pool
    for sx, sy in src_coords:
        draw_arrow(ax, sx, sy, 50, 80) # Point to top of pool
        
    # Stage 2: Cropping
    ax.text(50, 68, "Stage 2: Word Extraction", ha='center', fontsize=12, color='#e65100')
    crop_xy = draw_box(ax, 35, 60, 30, 8, "Word Extraction Process\n\n~60k Base Crops", color='#fff3e0', edge='#ff6f00')
    
    draw_arrow(ax, 50, 75, 50, 68)
    
    # Stage 3: Augmentation
    ax.text(50, 50, "Stage 3: 3x Offline Augmentation", ha='center', fontsize=12, color='#1b5e20')
    
    # 3 branches
    aug_y = 35
    org_xy = draw_box(ax, 15, aug_y, 20, 6, "Original\n(Copy)", color='#e8f5e9', edge='#2e7d32')
    clahe_xy = draw_box(ax, 40, aug_y, 20, 6, "CLAHE\n(Contrast)", color='#e8f5e9', edge='#2e7d32')
    org2_xy = draw_box(ax, 65, aug_y, 20, 6, "HighBoost\n(Sharpen)", color='#e8f5e9', edge='#2e7d32')
    
    # Arrows from Crop to Augs
    draw_arrow(ax, 50, 60, 25, 41)
    draw_arrow(ax, 50, 60, 50, 41)
    draw_arrow(ax, 50, 60, 75, 41)
    
    # Final Pool
    final_y = 15
    final_xy = draw_box(ax, 30, final_y, 40, 10, "FINAL TRAINING SET\n\nTotal: 182,478 Crops\n(Train: 145k | Val: 18k | Test: 19k)", color='#fce4ec', edge='#880e4f')
    
    # Arrows from Augs to Final
    draw_arrow(ax, 25, 35, 50, 25)
    draw_arrow(ax, 50, 35, 50, 25)
    draw_arrow(ax, 75, 35, 50, 25)
    
    output_path = "dataset_pipeline_diagram.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Diagram saved to {output_path}")

if __name__ == "__main__":
    main()
