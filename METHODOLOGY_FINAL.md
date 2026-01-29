# 1.5 METHODOLOGY

For our research, we are using a two-stage deep learning approach for Bengali-English handwritten text recognition, building upon existing frameworks with custom architectural enhancements.

## DETECTION MODEL:
For detecting text regions, we use a **custom MobileNetV3-based architecture with DB-like segmentation**, a specialized model designed for accurate text localization in handwritten documents.

The first part, which is the **MobileNetV3 Large backbone**, helps to extract features and identify text patterns from the document images. The second part, which is the **lightweight decoder with upsampling layers**, helps to create binary segmentation masks that are then converted to precise bounding boxes for individual text regions.

We train **three separate detection models** - one each for Original, CLAHE, and High-boost preprocessed images. This specialized approach helps each model to focus on the specific characteristics of its preprocessing variant, achieving better detection accuracy.

**📊 DIAGRAM AVAILABLE**: `sample_images/detection_architecture_diagram.png` - Custom MobileNetV3 + DB-like segmentation architecture

## RECOGNITION MODEL:
After we finish text detection, we use a **CRNN (Convolutional Recurrent Neural Network) enhanced with MultiheadAttention mechanisms**, which helps to recognize the actual text content from the detected regions.

The working procedure of our enhanced CRNN model can be divided into three main parts. The first part (**VGG16_bn backbone**) extracts visual features from text crop images. The second part (**Bidirectional LSTM with 1 layer, 128 hidden units**) processes sequential patterns to understand letter connections and word formation. The third part (**4-head MultiheadAttention with 256 embed_dim**) focuses on important character features to improve recognition accuracy.

By using this optimized CRNN architecture with attention enhancement, we can help the system to read both Bengali and English handwriting accurately, even when characters are unclear or connected in complex ways. The model uses **CTC loss with label smoothing (0.1)** for better training stability.

**📊 DIAGRAM AVAILABLE**: `sample_images/recognition_architecture_diagram.png` - VGG16 + BiLSTM + MultiheadAttention + CTC architecture

## DATASET EXPANSION STRATEGY:
To maximize model performance, we implement a **novel combined dataset approach**. We merge recognition samples from all three preprocessing variants (Original: 5,663 + CLAHE: 27,897 + High-boost: 25,897) into a single training dataset of **59,457 total samples (10.5× expansion)**. 

This strategy allows the recognition model to learn from diverse representations of the same text content, improving generalization across different document conditions and preprocessing variations while maintaining a single unified model for practical deployment.

---

## 📊 **DIAGRAM DETAILS**

### **Detection Architecture Diagram** (`detection_architecture_diagram.png`)
**Shows:**
- Complete MobileNetV3 Large backbone flow
- Lightweight decoder with upsampling layers
- Post-processing pipeline (Sigmoid → Threshold → Contour → Bounding boxes)
- Combined BCE + Dice loss function
- Training configuration details
- Note about three separate models for different preprocessing variants

### **Recognition Architecture Diagram** (`recognition_architecture_diagram.png`)
**Shows:**
- VGG16_bn backbone with 5 convolutional blocks
- Feature sequence transformation (W/4, 512) → (W/4, 256)
- Bidirectional LSTM (1 layer, 128 hidden units)
- MultiheadAttention mechanism (4 heads, 256 embed_dim)
- Residual connections and Layer Normalization
- Linear layer → CTC loss → Text output
- Training configuration and combined dataset details

## 🎯 **How to Use These Diagrams**

### **For Detection Model Section:**
*"Figure X shows the custom MobileNetV3-based detection architecture with DB-like segmentation. The model uses a pretrained MobileNetV3 Large backbone for feature extraction, followed by a lightweight decoder that generates binary segmentation masks. Post-processing converts these masks to precise bounding boxes for text regions."*

### **For Recognition Model Section:**
*"Figure Y illustrates the enhanced CRNN architecture with MultiheadAttention mechanism. The model combines VGG16_bn feature extraction, bidirectional LSTM sequential processing, and 4-head attention for improved context understanding. Residual connections and layer normalization enhance training stability."*

---

**✅ Perfect! Your methodology section now has:**
1. **Accurate technical descriptions** based on your README
2. **Proper architecture diagrams** showing the actual models
3. **Clear explanations** in your preferred conversational style
4. **Ready-to-use figure references** for thesis inclusion

The diagrams are comprehensive, technically accurate, and professionally designed for your thesis! 🎉
