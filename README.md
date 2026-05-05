
# A Multimodal Framework to Detect Target-Aware Aggression in Memes (EACL'24)

Internet memes have gained immense traction as a medium for individuals to convey emotions, thoughts, and perspectives on social media. While memes often serve as sources of humor and entertainment, they can also propagate offensive, incendiary, or harmful content, deliberately targeting specific individuals or communities. This paper presents a novel dataset **MIMOSA** (MultIMOdal aggreSsion dAtaset) in Bengali with 4,848 annotated memes across five aggression target categories: Political, Gender, Religious, Others, and non-aggressive. We also propose **MAF** (Multimodal Attentive Fusion), a simple yet effective approach that uses multimodal context to detect the aggression targets.

**Original Authors:** Shawly Ahsan, Eftekhar Hossain, Omar Sharif, Avishek Das, Mohammed Moshiul Hoque, M. Ali Akber Dewan

[Paper Link](https://aclanthology.org/2024.eacl-long.153/)

---

## Extended Codebase Overview

This repository extends the original MAF implementation with:

1. **Ablation variant support** for the original codebase (MAF w/o VF, w/o TF, w/o VF+TF)
2. **Paper-faithful reimplementation** correcting discrepancies between the paper and original code
3. **24 creative + basic visualizations** spanning qualitative and quantitative evaluation
4. **Downstream classifier experimentation** (SVM, RF, LR, XGBoost, KNN, GB)
5. **Centralized metrics module** with all paper evaluation measures (Acc, WF1, MMAE, per-class)

### Key Discrepancies Found Between Paper and Original Code

| # | Aspect | Paper Description | Original Code |
|---|--------|-------------------|---------------|
| 1 | Q/K/V Assignment | Q=textual, K=visual, V=visual | Q=visual, K=textual, V=visual |
| 2 | CLIP Fine-tuning | "We fine-tuned the image and text encoder" | CLIP is frozen |
| 3 | Image Preprocessing | Should use CLIP's own preprocessing | Uses ImageNet normalization |
| 4 | Visual tokens | Not explicitly described | Single CLS token replicated to 70 identical tokens |

---

## Directory Structure

```
├── Dataset/
│   ├── Img/                          # Meme images (.jpg, .png)
│   ├── training_set.csv              # 3,393 samples
│   ├── validation_set.csv            # 727 samples
│   └── testing_set.csv               # 728 samples
├── Scripts/
│   ├── main.py                       # OG entry point (updated with variant support)
│   ├── models.py                     # OG MAF model (updated with variant + return_features)
│   ├── dataset.py                    # OG dataset loader
│   ├── evaluation.py                 # OG pipeline wrapper
│   ├── metrics.py                    # [NEW] Centralized metrics module
│   ├── reimpl/                       # [NEW] Paper-faithful reimplementation
│   │   ├── main_reimpl.py            # Reimpl entry point
│   │   ├── models_reimpl.py          # Reimpl MAF model (corrected Q/K/V)
│   │   ├── dataset_reimpl.py         # Dataset with CLIP preprocessing
│   │   └── evaluation_reimpl.py      # Reimpl pipeline wrapper
│   ├── visualizations/               # [NEW] 24 visualization types
│   │   ├── run_all_viz.py            # Unified visualization runner
│   │   ├── basic_viz.py              # Confusion matrix, F1 bars, training curves
│   │   ├── embedding_viz.py          # t-SNE, UMAP (2D/3D), centroid similarity
│   │   ├── attention_viz.py          # Attention heatmaps, token importance, GradCAM
│   │   ├── modality_analysis.py      # Modality contribution, agreement, error Venn
│   │   ├── error_analysis_viz.py     # Sankey diagram, confidence distributions
│   │   ├── calibration_viz.py        # ROC, PR curves, calibration plots
│   │   ├── dataset_cartography.py    # Easy/ambiguous/hard sample categorization
│   │   └── learning_dynamics.py      # Training curves, bootstrap stability
│   └── downstream/                   # [NEW] Downstream classifier experiments
│       ├── run_downstream.py         # Downstream entry point
│       ├── feature_extractor.py      # Extract features from trained models
│       └── classifiers.py            # SVM, RF, LR, XGBoost, KNN, GB
├── Saved_Models/
│   └── maf_model.pth                # Pre-trained OG MAF weights
├── Outputs/                          # [NEW] Generated outputs
│   ├── figures/                      # Visualization PNGs
│   ├── logs/                         # Metrics CSVs, comparison tables
│   └── features/                     # Extracted feature NPZ files
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch, transformers, CLIP, scikit-learn, imbalanced-learn, umap-learn, xgboost, plotly, matplotlib-venn

---

## Usage

All commands should be run from the `Scripts/` directory:

```bash
cd Scripts
```

### Run Original Codebase (with ablation variants)

```bash
# Run full MAF model (uses existing trained weights)
python main.py --variant full

# Train and evaluate all 4 ablation variants
python main.py --run_all_variants --n_iter 20

# Run a specific ablation variant
python main.py --variant no_vf --n_iter 20
```

Variants:
- `full` - Complete MAF (attention + VF + TF)
- `no_vf` - MAF without visual features in concatenation
- `no_tf` - MAF without textual features in concatenation
- `no_vf_tf` - MAF with only attention output (no individual modality features)

### Run Paper-Faithful Reimplementation

```bash
# Run reimplemented MAF (corrected Q/K/V, CLIP preprocessing)
python reimpl/main_reimpl.py --variant full --n_iter 20

# Run all reimpl variants
python reimpl/main_reimpl.py --run_all_variants --n_iter 20

# Freeze CLIP (to compare with OG behavior)
python reimpl/main_reimpl.py --variant full --freeze_clip --n_iter 20
```

### Run Visualizations

```bash
# Run all visualizations with OG model
python visualizations/run_all_viz.py --model_type og --variant full

# Run all visualizations with reimplemented model
python visualizations/run_all_viz.py --model_type reimpl --variant full

# Run specific visualization groups only
python visualizations/run_all_viz.py --model_type og --variant full \
    --viz_groups basic,error,calibration

# Skip computationally expensive visualizations (3D t-SNE, UMAP, bootstrap)
python visualizations/run_all_viz.py --model_type og --variant full --skip_expensive
```

Available visualization groups:
- `basic` - Confusion matrix, per-class F1, training curves, class distribution
- `embedding` - t-SNE 2D/3D, UMAP 2D/3D, class centroid similarity, separation indices
- `attention` - Attention heatmaps, token importance, attention weight distribution, GradCAM
- `error` - Sankey diagram, misclassification heatmap, confidence distributions
- `calibration` - ROC curves, PR curves, calibration plots
- `cartography` - Dataset cartography (easy/ambiguous/hard sample categorization)
- `dynamics` - Training curves, bootstrap prediction stability

### Downstream Classifier Experiments

```bash
# Run all classifiers on OG MAF fused features
python downstream/run_downstream.py --model_type og --variant full --run_all

# Run a specific classifier
python downstream/run_downstream.py --model_type og --variant full --classifier svm

# Use precomputed features
python downstream/run_downstream.py --features_path ../Outputs/features/features_og_full.npz --run_all
```

Available classifiers: `svm`, `rf` (Random Forest), `lr` (Logistic Regression), `xgboost`, `knn`, `gb` (Gradient Boosting)

---

## Complete Visualization Inventory (24 types)

| # | Visualization | File | Description |
|---|--------------|------|-------------|
| 1 | Confusion Matrix Heatmap | `basic_viz.py` | Annotated count matrix |
| 2 | Per-Class Metrics Bar | `basic_viz.py` | Precision, Recall, F1 per class |
| 3 | Training Curves | `basic_viz.py` | Loss + accuracy dual-axis |
| 4 | Classification Report Heatmap | `basic_viz.py` | Color-coded metric table |
| 5 | Class Distribution | `basic_viz.py` | Train/Val/Test split comparison |
| 6 | t-SNE 2D | `embedding_viz.py` | Feature space by class |
| 7 | t-SNE 3D | `embedding_viz.py` | 3D interactive version |
| 8 | UMAP 2D | `embedding_viz.py` | Better global structure |
| 9 | UMAP 3D | `embedding_viz.py` | 3D interactive version |
| 10 | Class Centroid Similarity | `embedding_viz.py` | 5x5 cosine similarity heatmap |
| 11 | Silhouette/DB Index | `embedding_viz.py` | Cluster separation metrics |
| 12 | Attention Heatmaps | `attention_viz.py` | Text tokens vs visual patches |
| 13 | Attention Weight Distribution | `attention_viz.py` | Concentrated vs diffuse histogram |
| 14 | Token-Level Importance | `attention_viz.py` | Which text tokens attend most to image |
| 15 | GradCAM Saliency | `attention_viz.py` | Image region importance |
| 16 | Modality Contribution | `modality_analysis.py` | Ablation variant comparison |
| 17 | Modality Agreement | `modality_analysis.py` | Per-class agreement matrix |
| 18 | Error Overlap Venn | `modality_analysis.py` | Shared vs unique errors |
| 19 | Sankey Diagram | `error_analysis_viz.py` | True-to-predicted label flow |
| 20 | Misclassification Heatmap | `error_analysis_viz.py` | Row-normalized confusion |
| 21 | Confidence Distribution | `error_analysis_viz.py` | Correct vs incorrect KDE |
| 22 | Per-Class Confidence Box | `error_analysis_viz.py` | Boxplots by class |
| 23 | ROC Curves | `calibration_viz.py` | One-vs-rest with AUC |
| 24 | PR Curves | `calibration_viz.py` | Precision-recall per class |
| 25 | Calibration Plot | `calibration_viz.py` | Reliability diagram |
| 26 | Dataset Cartography | `dataset_cartography.py` | Confidence vs variability scatter |
| 27 | Cartography Breakdown | `dataset_cartography.py` | Easy/ambiguous/hard per class |
| 28 | Multi-Variant Curves | `learning_dynamics.py` | Val accuracy overlay |
| 29 | Bootstrap Stability | `learning_dynamics.py` | Prediction consistency histogram |

---

## Evaluation Metrics

All metrics from the paper's Table 4 are computed:

- **Accuracy (Acc)** - Overall classification accuracy
- **Weighted F1 (WF1)** - Weighted average F1-score across classes
- **Macro F1** - Unweighted average F1-score
- **MMAE** - Macro-averaged mean absolute error (lower is better)
- **Per-class Precision, Recall, F1** - Via classification report
- **Confusion Matrix** - Full 5x5 matrix with visualization

---

## Paper's Results (Table 4)

| Variant | Acc | WF1 | MMAE |
|---------|-----|-----|------|
| MAF | 0.741 | 0.742 | 0.645 |
| MAF w/o VF | 0.701 | 0.693 | 0.743 |
| MAF w/o TF | 0.645 | 0.644 | 0.807 |
| MAF w/o VF+TF | 0.694 | 0.696 | 0.735 |
