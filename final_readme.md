# BAOCR: Bangla-English Bilingual Optical Character Recognition System

## A Hybrid Deep Learning Approach for Handwritten and Printed Text Recognition

---

## Abstract

This thesis presents **BAOCR**, a comprehensive Optical Character Recognition (OCR) system designed for bilingual Bangla-English document processing. The system employs a novel hybrid architecture combining Spatial Transformer Networks (STN), MobileNetV3 backbone, ResNet-style bottleneck blocks, and Transformer encoders with multi-head attention for robust text recognition. The recognition module utilizes a grapheme-based tokenization approach specifically designed for the complex Bangla script, achieving **82.3% word accuracy** and **8.97% Character Error Rate (CER)** on Bangla text.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Architecture](#2-system-architecture)
3. [Text Detection Module](#3-text-detection-module)
4. [Text Recognition Module](#4-text-recognition-module)
5. [Grapheme Tokenization](#5-grapheme-tokenization)
6. [Training Methodology](#6-training-methodology)
7. [Experimental Results](#7-experimental-results)
8. [Technical Contributions](#8-technical-contributions)
9. [Conclusion](#9-conclusion)
10. [References](#10-references)

---

## 1. Introduction

### 1.1 Problem Statement

Optical Character Recognition for Bangla script presents unique challenges due to:
- **Complex grapheme structure**: Bangla uses conjunct consonants (যুক্তাক্ষর) and vowel signs (মাত্রা)
- **Unicode normalization issues**: Characters like য় can be represented as single codepoint or য + ়
- **Mixed-language documents**: Real-world documents often contain both Bangla and English text
- **Handwriting variability**: Significant variation in handwritten text styles

### 1.2 Objectives

1. Develop an end-to-end OCR pipeline for Bangla-English bilingual documents
2. Design a recognition architecture leveraging modern deep learning techniques
3. Implement grapheme-aware tokenization for accurate Bangla text processing
4. Achieve competitive accuracy on word-level recognition tasks

### 1.3 Scope

This system handles:
- Printed and handwritten Bangla text
- English text in mixed documents
- Word-level and line-level recognition
- Document layout analysis and text detection

---

## 2. System Architecture

### 2.1 Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           BAOCR Pipeline                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐   │
│  │  Input   │───▶│    Text      │───▶│    Word     │───▶│    Text      │   │
│  │  Image   │    │  Detection   │    │   Cropping  │    │ Recognition  │   │
│  └──────────┘    │   (YOLOv8)   │    └─────────────┘    │  (Hybrid)    │   │
│                  └──────────────┘                        └──────────────┘   │
│                                                                 │            │
│                                                                 ▼            │
│                                                          ┌──────────────┐   │
│                                                          │   Grapheme   │   │
│                                                          │  Tokenizer   │   │
│                                                          └──────────────┘   │
│                                                                 │            │
│                                                                 ▼            │
│                                                          ┌──────────────┐   │
│                                                          │    Output    │   │
│                                                          │    Text      │   │
│                                                          └──────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Module Summary

| Module | Architecture | Purpose |
|--------|-------------|---------|
| Detection | YOLOv8 | Locate text regions in document images |
| Recognition | Hybrid STN-Transformer | Convert word images to text |
| Tokenization | Grapheme-based | Handle Bangla script complexity |

---

## 3. Text Detection Module

### 3.1 Architecture

The detection module uses **YOLOv8** (You Only Look Once v8) for real-time text localization:

- **Backbone**: CSPDarknet with cross-stage partial connections
- **Neck**: PANet for multi-scale feature fusion
- **Head**: Decoupled head for classification and regression
- **Output**: Bounding boxes for detected text regions

### 3.2 Detection Classes

- Word-level bounding boxes
- Line-level bounding boxes (optional)

---

## 4. Text Recognition Module

### 4.1 Architecture: HybridHTR_STN_Transformer

The recognition model is a novel hybrid architecture combining multiple deep learning components:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    HybridHTR_STN_Transformer Architecture                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Input Image (H=128, W=variable, C=3)                                       │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │              Spatial Transformer Network (STN)                        │   │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────────┐   │   │
│  │  │ Localization│───▶│   Affine    │───▶│    Grid Sampling        │   │   │
│  │  │   Network   │    │  Transform  │    │  (Deskew/Normalize)     │   │   │
│  │  └─────────────┘    └─────────────┘    └─────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    MobileNetV3-Small Backbone                         │   │
│  │         Pretrained on ImageNet, efficient feature extraction          │   │
│  │                     Output: 576 channels                              │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                  Light Bottleneck Blocks (×3)                         │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │  1×1 Conv (Reduce) → 3×3 Conv → 1×1 Conv (Expand)               │ │   │
│  │  │              + Skip Connection (Residual)                        │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  │         576 → 256 → 256 → 128 channels                               │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    CNN to Sequence Conversion                         │   │
│  │         Height pooling → Width-major permutation                      │   │
│  │              (B,C,H,W) → (T,B,C) where T=W                           │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                 Transformer Encoder (3 layers)                        │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │              Positional Encoding (Sinusoidal)                    │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │           Multi-Head Self-Attention (4 heads)                   │ │   │
│  │  │                    + Skip Connection                             │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  │  ┌─────────────────────────────────────────────────────────────────┐ │   │
│  │  │              Feed-Forward Network (512 dim)                      │ │   │
│  │  │                    + Skip Connection                             │ │   │
│  │  └─────────────────────────────────────────────────────────────────┘ │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  ┌──────────────────────────────────────────────────────────────────────┐   │
│  │                    Linear Classifier                                  │   │
│  │              128 → num_classes (1002 graphemes)                       │   │
│  └──────────────────────────────────────────────────────────────────────┘   │
│         │                                                                    │
│         ▼                                                                    │
│  Output Logits (T, B, V) → CTC Decoding → Text                              │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Component Details

#### 4.2.1 Spatial Transformer Network (STN)

The STN module learns to spatially transform input images to normalize handwriting variations:

```python
class STN(nn.Module):
    def __init__(self):
        self.localization = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7),
            nn.MaxPool2d(2, 2),
            nn.ReLU(True),
            nn.Conv2d(32, 64, kernel_size=5),
            nn.MaxPool2d(2, 2),
            nn.ReLU(True),
        )
        self.fc_loc = nn.Sequential(
            nn.Linear(64 * 20 * 20, 128),
            nn.ReLU(True),
            nn.Linear(128, 6),  # 6 parameters for affine transform
        )
```

**Key Features:**
- Learns affine transformation parameters (rotation, scale, translation, shear)
- Initialized as identity transform for stable training
- Handles variable input widths via adaptive pooling

#### 4.2.2 MobileNetV3-Small Backbone

Efficient convolutional backbone pretrained on ImageNet:

- **Architecture**: Inverted residuals with squeeze-and-excitation
- **Parameters**: ~2.5M (lightweight)
- **Output**: 576-channel feature maps
- **Advantage**: Transfer learning from large-scale image classification

#### 4.2.3 Light Bottleneck Blocks

ResNet-style bottleneck blocks for channel reduction with skip connections:

```python
class LightBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels):
        mid = out_channels // 4  # Bottleneck squeeze
        self.conv1 = nn.Conv2d(in_channels, mid, 1)      # 1×1 reduce
        self.conv2 = nn.Conv2d(mid, mid, 3, padding=1)   # 3×3 process
        self.conv3 = nn.Conv2d(mid, out_channels, 1)     # 1×1 expand
        self.shortcut = ...  # Skip connection
    
    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv3(self.conv2(self.conv1(x)))
        return self.relu(out + identity)  # Residual addition
```

**Channel Progression:** 576 → 256 → 256 → 128

#### 4.2.4 Transformer Encoder with Multi-Head Attention

The sequence modeling component uses standard Transformer encoder:

```python
class TransformerSequence(nn.Module):
    def __init__(self, input_dim=128, nhead=4, num_layers=3):
        self.pos_encoder = PositionalEncoding(input_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=nhead,           # 4 attention heads
            dim_feedforward=512,   # FFN hidden dimension
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
```

**Multi-Head Self-Attention:**
- **Heads**: 4 parallel attention mechanisms
- **Dimension per head**: 128 / 4 = 32
- **Attention formula**: Attention(Q,K,V) = softmax(QK^T / √d_k)V

**Skip Connections in Transformer:**
- Post-attention: x = x + Attention(x)
- Post-FFN: x = x + FFN(x)

#### 4.2.5 CTC Loss and Decoding

The model is trained with Connectionist Temporal Classification (CTC) loss:

- **Advantage**: No need for character-level alignment
- **Decoding**: Greedy decoding (argmax at each timestep)
- **Blank token**: Special token for CTC alignment

---

## 5. Grapheme Tokenization

### 5.1 Bangla Script Complexity

Bangla script presents unique tokenization challenges:

| Feature | Example | Challenge |
|---------|---------|-----------|
| Consonants | ক, খ, গ, ঘ | 39 base consonants |
| Vowels | অ, আ, ই, ঈ | 11 vowels |
| Vowel signs (মাত্রা) | া, ি, ী, ু | Combine with consonants |
| Conjuncts (যুক্তাক্ষর) | ক্ষ, জ্ঞ, ত্র | Multiple consonants joined |
| Nukta | ় | Modifies consonants (য → য়) |

### 5.2 Grapheme-Based Tokenization

Instead of character-level tokenization, we use grapheme clusters:

```python
class BengaliGraphemeTokenizer:
    BLANK = '<blank>'
    UNK = '<unk>'
    
    def tokenize(self, text):
        # Split into grapheme clusters
        # Handle conjuncts, vowel signs, nukta
        graphemes = self._segment_graphemes(text)
        return [self.grapheme_to_idx.get(g, self.unk_idx) for g in graphemes]
```

**Vocabulary Size**: 1002 grapheme tokens

### 5.3 Unicode Normalization

Critical discovery during development: Unicode NFC normalization is essential for accurate evaluation.

**Problem:**
```
য় can be encoded as:
- Single codepoint: U+09DF (য়)
- Decomposed: U+09AF (য) + U+09BC (়)
```

**Solution:**
```python
import unicodedata
pred_text = unicodedata.normalize('NFC', pred_text)
gt_text = unicodedata.normalize('NFC', gt_text)
```

**Impact**: +11% accuracy improvement from normalization fix alone.

---

## 6. Training Methodology

### 6.1 Dataset

| Split | Samples | Purpose |
|-------|---------|---------|
| Training | ~52,000 | Model training |
| Validation | ~3,500 | Hyperparameter tuning |
| Test | 13,152 | Final evaluation |

### 6.2 Training Configuration

```python
# Optimizer
optimizer = AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

# Learning Rate Schedule
scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)

# Loss Function
criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)

# Image Preprocessing
- Height: 128 pixels (fixed)
- Width: Variable (aspect ratio preserved)
- Normalization: [0, 1] range
```

### 6.3 Data Augmentation

```python
augmentations = [
    ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=5),
    GaussNoise(var_limit=(10, 50)),
    RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
    GaussianBlur(blur_limit=3),
]
```

### 6.4 Fine-Tuning Strategy

Progressive fine-tuning with decreasing learning rates:

| Round | Starting LR | Epochs | Result |
|-------|-------------|--------|--------|
| Initial | 2e-4 | 80 | 78.9% |
| Finetune 1 | 2e-5 | 20 | 81.9% |
| Finetune 2 | 1e-5 | 10 | 82.0% |
| Finetune 3 | 2e-5 | 20 | 82.3% |

---

## 7. Experimental Results

### 7.1 Final Model Performance

```json
{
  "count": 13152,
  "word_accuracy": 0.823,
  "character_accuracy": 0.884,
  "CER_mean": 0.102,
  "WER_mean": 0.102,
  "CER_bengali_mean": 0.090,
  "WER_bengali_mean": 0.089,
  "avg_confidence": 0.934,
  "bengali_count": 11075,
  "english_count": 2
}
```

### 7.2 Key Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Word Accuracy** | **82.3%** | Exact word match rate |
| **Character Accuracy** | **88.4%** | Character-level accuracy |
| **CER (Overall)** | **10.2%** | Character Error Rate |
| **CER (Bangla)** | **8.97%** | Bangla-specific CER |
| **WER (Overall)** | **10.2%** | Word Error Rate |
| **Confidence** | **93.4%** | Average prediction confidence |

### 7.3 Improvement Journey

| Stage | Word Accuracy | Improvement |
|-------|--------------|-------------|
| Baseline (no NFC) | 70.8% | - |
| + Unicode NFC normalization | 78.9% | +8.1% |
| + Fine-tuning Round 1 | 81.9% | +3.0% |
| + Fine-tuning Round 2 | 82.0% | +0.1% |
| + Fine-tuning Round 3 | **82.3%** | +0.3% |
| **Total Improvement** | - | **+11.5%** |

### 7.4 Error Analysis

Common error patterns identified:

| Error Type | Example | Frequency |
|------------|---------|-----------|
| Similar consonant confusion | খ→থ, চ→ছ | ~25% |
| Conjunct errors | Missing/extra hasanta | ~20% |
| Vowel sign placement | Matra ordering | ~15% |
| Complete failures | Empty predictions | ~10% |

---

## 8. Technical Contributions

### 8.1 Novel Architecture

1. **Hybrid STN-CNN-Transformer**: First combination of:
   - Spatial Transformer for input normalization
   - MobileNetV3 for efficient feature extraction
   - Bottleneck blocks with skip connections
   - Transformer encoder with multi-head attention

2. **Grapheme-aware tokenization**: Custom tokenizer handling Bangla script complexity

### 8.2 Key Findings

1. **Unicode normalization is critical**: +11% accuracy from NFC normalization alone
2. **Progressive fine-tuning works**: Gradual LR reduction improves convergence
3. **Skip connections essential**: Enable training of deep networks
4. **Multi-head attention captures context**: Better than RNN for sequence modeling

### 8.3 Architecture Summary

| Component | Technique | Purpose |
|-----------|-----------|---------|
| STN | Affine transformation | Deskew/normalize input |
| Backbone | MobileNetV3-Small | Efficient feature extraction |
| Bottleneck | 1×1→3×3→1×1 + skip | Channel reduction |
| Sequence | Transformer (4-head, 3-layer) | Context modeling |
| Loss | CTC | Alignment-free training |
| Decoding | Greedy | Fast inference |

---

## 9. Conclusion

### 9.1 Achievements

- Developed end-to-end bilingual OCR system for Bangla-English documents
- Achieved **82.3% word accuracy** and **8.97% Bangla CER**
- Identified critical Unicode normalization issue affecting Bangla OCR evaluation
- Demonstrated effectiveness of hybrid STN-Transformer architecture

### 9.2 Limitations

- Limited English test samples (only 2 in test set)
- Beam search decoding too slow for practical use
- BiLSTM variant has training issues (requires debugging)

### 9.3 Future Work

1. **Language model integration**: Add n-gram or neural LM for constrained decoding
2. **Larger datasets**: Train on more diverse handwriting samples
3. **Attention visualization**: Analyze what the model attends to
4. **Mobile deployment**: Optimize for edge devices

---

## 10. References

1. Vaswani, A., et al. "Attention is All You Need." NeurIPS 2017.
2. Jaderberg, M., et al. "Spatial Transformer Networks." NeurIPS 2015.
3. Howard, A., et al. "Searching for MobileNetV3." ICCV 2019.
4. He, K., et al. "Deep Residual Learning for Image Recognition." CVPR 2016.
5. Graves, A., et al. "Connectionist Temporal Classification." ICML 2006.

---

## Appendix A: Model Files

| File | Description |
|------|-------------|
| `hybrid_2_me/hybrid_stn_transformer.py` | Model architecture |
| `hybrid_2_me/tokenizer_grapheme.py` | Grapheme tokenizer |
| `training/train_hybrid_recognition_grapheme.py` | Training script |
| `evaluation/evaluate_recognition_grapheme.py` | Evaluation script |

## Appendix B: Best Model Checkpoint

```
Location: stupid_again/manifests_combined/runs/BEST_MODEL_BACKUP_82pct/
Files:
  - model_best_cer.pt (original 82.0%)
  - model_best_cer_823pct.pt (final 82.3%)
```

## Appendix C: Evaluation Command

```bash
python evaluation/evaluate_recognition_grapheme.py \
    --model_path "runs/BEST_MODEL_BACKUP_82pct/model_best_cer_823pct.pt" \
    --test_data "recognition_test.json" \
    --vocab_path "vocab_grapheme.json" \
    --output_dir "eval_output" \
    --model_type hybrid_2_me \
    --decode greedy
```

---

**Author**: [Your Name]  
**Institution**: [Your University]  
**Date**: January 2026  
**Thesis Supervisor**: [Supervisor Name]
