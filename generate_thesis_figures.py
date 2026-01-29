"""Generate training curves and metrics figures for thesis."""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

def plot_training_curves():
    """Plot training curves from fine-tuning runs."""
    # Load training logs
    base_path = Path("stupid_again/manifests_combined/runs")
    
    # Collect data from multiple fine-tuning rounds
    all_data = []
    
    # Fine-tune 4 (best model)
    ft4_path = base_path / "rec_hybrid2_grapheme_finetune4" / "training_log_metrics.csv"
    if ft4_path.exists():
        df = pd.read_csv(ft4_path)
        df['round'] = 'Fine-tune (LR=2e-5)'
        all_data.append(df)
    
    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot validation loss
    ax1 = axes[0]
    for df in all_data:
        ax1.plot(df['epoch'], df['val_loss'], 'b-', linewidth=2, label='Validation Loss')
        ax1.plot(df['epoch'], df['train_loss'], 'r--', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot word accuracy
    ax2 = axes[1]
    for df in all_data:
        ax2.plot(df['epoch'], df['val_word_accuracy'] * 100, 'g-', linewidth=2, label='Validation Word Accuracy')
    ax2.axhline(y=82.3, color='r', linestyle='--', linewidth=1.5, label='Test Accuracy (82.3%)')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Word Accuracy (%)', fontsize=12)
    ax2.set_title('Validation Word Accuracy', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([80, 86])
    
    plt.tight_layout()
    plt.savefig('P2_Final_13_Oct/recognition_training_curves_new.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: recognition_training_curves_new.png")

def plot_metrics_comparison():
    """Plot recognition metrics comparison."""
    # Data
    metrics = ['Word\nAccuracy', 'Character\nAccuracy', 'Confidence']
    values = [82.3, 88.4, 93.4]
    colors = ['#2ecc71', '#3498db', '#9b59b6']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('Recognition Model Performance Metrics', fontsize=14)
    ax.set_ylim([0, 100])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('P2_Final_13_Oct/recognition_metrics_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: recognition_metrics_bar.png")

def plot_cer_comparison():
    """Plot CER comparison between languages."""
    # Data
    categories = ['Bengali CER', 'English CER', 'Overall CER']
    values = [8.97, 19.2, 10.2]
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{val}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    ax.set_ylabel('Character Error Rate (%)', fontsize=12)
    ax.set_title('Character Error Rate by Language', fontsize=14)
    ax.set_ylim([0, 25])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('P2_Final_13_Oct/recognition_cer_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: recognition_cer_comparison.png")

def plot_nfc_impact():
    """Plot Unicode NFC normalization impact."""
    # Data
    methods = ['Without NFC\nNormalization', 'With NFC\nNormalization']
    accuracy = [70.8, 81.9]
    colors = ['#e74c3c', '#2ecc71']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(methods, accuracy, color=colors, edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, accuracy):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val}%', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    # Add improvement arrow
    ax.annotate('', xy=(1, 81.9), xytext=(0, 70.8),
                arrowprops=dict(arrowstyle='->', color='black', lw=2))
    ax.text(0.5, 76, '+11.1%', ha='center', fontsize=12, fontweight='bold', color='green')
    
    ax.set_ylabel('Word Accuracy (%)', fontsize=12)
    ax.set_title('Impact of Unicode NFC Normalization', fontsize=14)
    ax.set_ylim([0, 90])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('P2_Final_13_Oct/nfc_normalization_impact.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: nfc_normalization_impact.png")

def plot_finetuning_progress():
    """Plot progressive fine-tuning results."""
    # Data
    rounds = ['Initial\n(LR=2e-4)', 'Fine-tune 1\n(LR=2e-5)', 'Fine-tune 2\n(LR=1e-5)', 'Fine-tune 3\n(LR=2e-5)']
    test_acc = [78.9, 81.9, 82.0, 82.3]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(rounds, test_acc, color=['#3498db', '#2ecc71', '#27ae60', '#1abc9c'], 
                  edgecolor='black', linewidth=1.2)
    
    # Add value labels
    for bar, val in zip(bars, test_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
                f'{val}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Test Word Accuracy (%)', fontsize=12)
    ax.set_title('Progressive Fine-tuning Results', fontsize=14)
    ax.set_ylim([75, 85])
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('P2_Final_13_Oct/finetuning_progress.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: finetuning_progress.png")

if __name__ == '__main__':
    print("Generating thesis figures...")
    plot_training_curves()
    plot_metrics_comparison()
    plot_cer_comparison()
    plot_nfc_impact()
    plot_finetuning_progress()
    print("\nAll figures generated successfully!")
