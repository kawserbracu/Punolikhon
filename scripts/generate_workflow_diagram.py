import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_node(ax, x, y, w, h, text, shape='rect'):
    if shape == 'oval':
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="circle,pad=0.1", 
                                      linewidth=1, edgecolor='black', facecolor='white')
    else:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.2", 
                                      linewidth=1, edgecolor='black', facecolor='white')
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=8, wrap=True)
    return (x, y, w, h)

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1, color='black'))

def main():
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')
    
    # Grid layout parameters
    row_h = 18
    col_w = 22
    start_x = 5
    start_y = 90
    
    # --- Row 1: Analysis & Planning ---
    r1_y = start_y
    n1 = draw_node(ax, start_x, r1_y, 12, 6, "Problem\nAnalysis", 'oval')
    n2 = draw_node(ax, start_x + col_w, r1_y, 18, 6, "Identify Missing\nDatasets (d2-d6)")
    n3 = draw_node(ax, start_x + 2*col_w, r1_y, 18, 6, "Analyze Baseline\nMethods (V1 vs V2)")
    n4 = draw_node(ax, start_x + 3*col_w, r1_y, 18, 6, "Formulate Acc.\nImprovement Strategy")
    
    draw_arrow(ax, n1[0]+n1[2], n1[1]+n1[3]/2, n2[0], n2[1]+n2[3]/2)
    draw_arrow(ax, n2[0]+n2[2], n2[1]+n2[3]/2, n3[0], n3[1]+n3[3]/2)
    draw_arrow(ax, n3[0]+n3[2], n3[1]+n3[3]/2, n4[0], n4[1]+n4[3]/2)

    # Arrow down to Row 2
    draw_arrow(ax, n4[0]+n4[2]/2, n4[1], n4[0]+n4[2]/2, n4[1]-row_h+6)

    # --- Row 2: Data Preparation ---
    r2_y = start_y - row_h
    # Reverse direction for visual flow like the example (snake) or just R->L?
    # The example goes R->L then L->R. Let's do that.
    
    n8 = draw_node(ax, start_x, r2_y, 18, 6, "Fix Annotation\nFormats")
    n7 = draw_node(ax, start_x + col_w, r2_y, 18, 6, "Develop 3x Aug\n(CLAHE, ORG2)")
    n6 = draw_node(ax, start_x + 2*col_w, r2_y, 18, 6, "Generate Crops\n(182k samples)")
    n5 = draw_node(ax, start_x + 3*col_w, r2_y, 18, 6, "Dataset\nExpansion Plan") # Connects from above
    
    draw_arrow(ax, n5[0], n5[1]+n5[3]/2, n6[0]+n6[2], n6[1]+n6[3]/2)
    draw_arrow(ax, n6[0], n6[1]+n6[3]/2, n7[0]+n7[2], n7[1]+n7[3]/2)
    draw_arrow(ax, n7[0], n7[1]+n7[3]/2, n8[0]+n8[2], n8[1]+n8[3]/2)
    
    # Arrow down to Row 3 (from n8)
    draw_arrow(ax, n8[0]+n8[2]/2, n8[1], n8[0]+n8[2]/2, n8[1]-row_h+6)

    # --- Row 3: Implementation ---
    r3_y = start_y - 2*row_h
    n9 = draw_node(ax, start_x, r3_y, 12, 6, "Implementation\nPhase", 'oval')
    n10 = draw_node(ax, start_x + col_w, r3_y, 18, 6, "Setup Training\nPipeline (GPU)")
    n11 = draw_node(ax, start_x + 2*col_w, r3_y, 18, 6, "Train Recognition\n(Hybrid V1)")
    n12 = draw_node(ax, start_x + 3*col_w, r3_y, 18, 6, "Monitor &\nValidate")

    draw_arrow(ax, n9[0]+n9[2], n9[1]+n9[3]/2, n10[0], n10[1]+n10[3]/2)
    draw_arrow(ax, n10[0]+n10[2], n10[1]+n10[3]/2, n11[0], n11[1]+n11[3]/2)
    draw_arrow(ax, n11[0]+n11[2], n11[1]+n11[3]/2, n12[0], n12[1]+n12[3]/2)
    
    # Arrow down to Row 4 (from n12)
    draw_arrow(ax, n12[0]+n12[2]/2, n12[1], n12[0]+n12[2]/2, n12[1]-row_h+6)

    # --- Row 4: Optimization & Finalization ---
    r4_y = start_y - 3*row_h - 2
    # R->L
    n16 = draw_node(ax, start_x, r4_y, 18, 6, "Final Model\nSelection")
    n15 = draw_node(ax, start_x + col_w, r4_y, 18, 6, "Eval on Test Set\n(Visual & Metric)")
    n14 = draw_node(ax, start_x + 2*col_w, r4_y, 18, 6, "Sanity Check\n& Debugging")
    n13 = draw_node(ax, start_x + 3*col_w, r4_y, 18, 6, "Analyze Loss\nConvergence")
    
    draw_arrow(ax, n13[0], n13[1]+n13[3]/2, n14[0]+n14[2], n14[1]+n14[3]/2)
    draw_arrow(ax, n14[0], n14[1]+n14[3]/2, n15[0]+n15[2], n15[1]+n15[3]/2)
    draw_arrow(ax, n15[0], n15[1]+n15[3]/2, n16[0]+n16[2], n16[1]+n16[3]/2)
    
    # Final box below
    n_final = draw_node(ax, start_x + 1.5*col_w, r4_y - 15, 24, 8, "Deployment &\nDocumentation\n(Walkthrough)", 'rect')
    
    draw_arrow(ax, n16[0]+n16[2]/2, n16[1], n_final[0]+n_final[2]/2, n_final[1]+n_final[3]) # Connect 16 to final (approx)
    
    # Title at bottom like example
    ax.text(50, 5, "Figure 1.1: Project Activity Workflow Diagram", ha='center', fontsize=14, fontweight='bold')

    plt.savefig('graph_P3/project_workflow_diagram.png', dpi=300, bbox_inches='tight')
    print("Saved graph_P3/project_workflow_diagram.png")

if __name__ == "__main__":
    main()
