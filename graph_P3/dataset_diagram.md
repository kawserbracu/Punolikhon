# Dataset Expansion Pipeline

[View Pipeline Diagram Image](file:///C:/Users/T2510600/.gemini/antigravity/brain/756c71b1-be65-4841-acc7-5bdede66f077/dataset_pipeline_diagram.png)

## 3-Stage Data Processing Flow

```mermaid
graph TD
    %% Styling
    classDef source fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    classDef process fill:#fff3e0,stroke:#ff6f00,stroke-width:2px;
    classDef crops fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef final fill:#fce4ec,stroke:#880e4f,stroke-width:4px;

    %% Stage 1: Source Data
    subgraph Stage1_Sources [Stage 1: Source Image Collection]
        direction TB
        d1[d1: 85 pgs]:::source
        d2[d2: 47 pgs]:::source
        d3[d3: 20 pgs]:::source
        d4[d4: 38 pgs]:::source
        d5[d5: 361 pgs]:::source
        d6[d6: 331 pgs]:::source
        raw[RAW: 543 pgs]:::source
        
        d1 & d2 & d3 & d4 & d5 & d6 & raw --> Pool(Total: ~1,425 Images):::process
    end

    %% Stage 2: Cropping
    subgraph Stage2_Cropping [Stage 2: Word Extraction]
        Pool --> |"Extract BBox & Label"| BaseCrops(Base Word Crops):::crops
        
        note1[Total Unique Words: ~60,826]
        BaseCrops -.- note1
    end

    %% Stage 3: 3x Augmentation
    subgraph Stage3_Augmentation [Stage 3: 3x Preprocessing Augmentation]
        BaseCrops --> |Copy| Org[Original Mode]:::process
        BaseCrops --> |Apply CLAHE| Clahe[CLAHE Mode]:::process
        BaseCrops --> |Apply ORG2| Org2[HighBoost Mode]:::process
        
        Org --> FinalPool
        Clahe --> FinalPool
        Org2 --> FinalPool
        
        FinalPool(Final Training Set):::final
        
        note2[**Total: 182,478 Samples**<br/>Train: 145k | Val: 18k | Test: 19k]
        FinalPool -.- note2
    end
```

## Detailed Counts

| Dataset | Source Images | Base Crops (1x) | 3x Augmented (Final) |
|:---:|:---:|:---:|:---:|
| **RAW** | 543 | ~44,559 | **133,677** |
| **d5** | 361 | ~8,133 | **24,399** |
| **d3** | 20 | ~2,650 | **7,950** |
| **d6** | 331 | ~2,471 | **7,413** |
| **d1** | 85 | ~2,089 | **6,267** |
| **d4** | 38 | ~924 | **2,772** |
| **d2** | 47 | 0 (Processing Error) | 0 |
| **TOTAL** | **~1,425** | **~60,826** | **182,478** |
