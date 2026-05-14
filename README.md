# Improving Target-Aware Aggression Detection in Bengali Memes (Enhanced Methodology & Reimplementation of MAF)

```
CS590: Deep Learning (Jan-May 2026) Course Project.
Team Name: Vanishing Gradients

Team Members: 
    Adarsh Gupta (220101003)
    Manas Kumar Sinha (220101065) 
    Mayank Choudhary (220101067)
    Parv Aggarwal (220101124)
```

Internet memes have gained immense traction as a medium for individuals to convey emotions, thoughts, and perspectives on social media. While memes often serve as sources of humor and entertainment, they can also propagate offensive, incendiary, or harmful content.

This repository builds upon the **MIMOSA** dataset and the **MAF** (Multimodal Attentive Fusion) architecture (EACL 2024). We propose an **Enhanced Methodology (Phase 2)** that significantly improves target-aware aggression detection through three key contributions. 

Additionally, this repository contains a faithful reimplementation and extension of the original MAF paper (Phase 1).

---

## CS590 Course Project Phase 2 Proposed Methodology

Our proposed model introduces three major contributions to improve multimodal representation and fusion:

1. **Extended Semantic Content (Context Captions):** 
   We generate detailed contextual captions for meme images using *Florence-2-large*. These captions are encoded via a `SentenceTransformer` (all-MiniLM-L6-v2) and fused into the textual embeddings using a learnable weight parameter to enrich the context.
2. **Bidirectional Attention Mechanism:**
   Instead of unidirectional multi-head attention, we employ dual bidirectional attention: 
   - *Text-to-Image Attention*: Visual features act as Key/Value while text features act as Query.
   - *Image-to-Text Attention*: Text features act as Key/Value while visual features act as Query.
   These representations are then concatenated for richer cross-modal interaction.
3. **Supervised Contrastive Loss (SupCon):**
   In addition to standard classification loss, we employ Supervised Contrastive Loss on the projected representations to encourage the model to learn well-separated clusters for different aggression targets.

---

## Directory Structure

The repository is structured to separate our proposed methodology from the original paper reimplementation:

```
├── Dataset/
│   ├── Img/                          # Meme images (.jpg, .png)
│   ├── training_set_context.csv      # Train set with Florence-2 Context Captions
│   ├── validation_set_context.csv    # Val set with Context Captions
│   └── testing_set_context.csv       # Test set with Context Captions
├── Scripts/
│   ├── main.py                       # Proposed Model entry point (Phase 2)
│   ├── models.py                     # Proposed Model (Bidirectional Attn + SupCon)
│   ├── dataset.py                    # Proposed Dataset loader (supports context)
│   ├── generate_context_captions.py  # Script to generate captions via Florence-2
│   ├── evaluation.py                 # Pipeline wrapper
│   ├── metrics.py                    # Centralized metrics module
│   ├── reimpl/                       # [Phase 1] Paper-faithful reimplementation
│   │   ├── main_reimpl.py            # Reimpl entry point (Original MAF)
│   │   ├── models_reimpl.py          # Reimpl MAF model
│   │   ├── dataset_reimpl.py         # Reimpl Dataset
│   │   └── evaluation_reimpl.py      
│   ├── visualizations/               # 24 creative & analytical visualization types
│   └── downstream/                   # Downstream classifier experiments
├── Outputs_Full_Phase2/              # Enhanced Model outputs
└── README.md
```

---

## Quantitative Results

The table below presents a comparative analysis of our proposed model against state-of-the-art Visual, Textual, Multimodal models, and identical ablation baselines from the original MAF model.

| Modality | Method | Accuracy ↑ | Weighted F1 ↑ | MMAE ↓ |
|----------|--------|------------|---------------|--------|
| **Visual Only** | ResNet50 | 0.55 | 0.55 | 1.05 |
| | ViT | 0.60 | 0.58 | 0.97 |
| | ConvNeXt | 0.59 | 0.57 | 0.98 |
| **Textual Only** | m-BERT | 0.60 | 0.61 | 0.93 |
| | B-BERT | 0.65 | 0.64 | 0.81 |
| | XLMR | 0.59 | 0.57 | 0.90 |
| **Multimodal** | Early Fusion | 0.68 | 0.68 | 0.79 |
| | Late Fusion | 0.65 | 0.64 | 0.81 |
| | CLIP | 0.62 | 0.63 | 0.91 |
| | BLIP | 0.63 | 0.60 | 0.96 |
| | ALBEF | 0.63 | 0.62 | 0.91 |
| **MAF Baselines** | MAF w/o VF+TF | 0.62 | 0.62 | 0.95 |
| *(Reimplementation)* | MAF w/o TF | 0.63 | 0.63 | 0.90 |
| | MAF w/o VF | 0.69 | 0.69 | 0.75 |
| | MAF (Full) | 0.71 | 0.71 | 0.71 |
| **Ours** | Full Model w/o VF+TF | 0.65 | 0.66 | 0.85 |
| *(Proposed)*| Full Model w/o TF | 0.68 | 0.69 | 0.80 |
| | Full Model w/o VF | 0.72 | 0.73 | 0.72 |
| | **Full Model** | **0.76** | **0.77** | **0.68** |

*Our proposed Full Model achieves the best overall performance, surpassing the original MAF model by +0.05 Accuracy and +0.06 Weighted F1.*

---

## Installation

```bash
conda env create -f env.yaml
conda activate extended_maf
python -m pip install flash_attn --no-build-isolation
```

Please note that the last step is important & will take some time for installation.

---

## Usage

All commands should be run from the `Scripts/` directory:

```bash
cd Scripts
```

### 1. Generate Extended Context Mappings
To generate captions via Florence-2 for the meme images:
```bash
python generate_context_captions.py
```

### 2. Run the Proposed Enhanced Model (Phase 2)
The enhanced model includes Bidirectional Attention, Supervised Contrastive Loss, and Extended Semantic Features.

The extended captions have already been generated by running the code in `generate_context_captions.py` and the files have been saved as `Dataset/*_context.csv`.

```bash
# Run full proposed model
python main.py --variant full

# Run a particular proposed model variants (options: no_vf, no_tf, no_vf_tf, full)
python main.py --variant no_vf
```

### 3. Run Paper-Faithful MAF Reimplementation (Phase 1)
```bash
# Run reimplemented MAF (corrected Q/K/V, standard attention)
python reimpl/main_reimpl.py --variant full --n_iter 20
```

## Outputs
The outputs folder contains the output logs of the code run.

In Phase 2 folder: `full_logs_c1.txt`, `full_logs_c12.txt` & `all_variants_logs_c123.txt` contains the outputs logs of running contribution 1, then contribution 1 + 2 and then running with all variants with all three contributions.

In Phase 1 folder: OG contains the metrics for running the reimplementation across all 4 variants. main-originalcode contains the metrics for running the original GitHub reimplementation.

## Citation
```
@misc{2026cbimaf,
  title        = {CBiMAF: Context-enhanced Bidirectional Multimodal Attentive Fusion},
  year         = {2026},
  note          = {GitHub repository with proposed contributions on context-enhanced multimodal fusion and aggression detection},
  howpublished = {\url{https://github.com/CoolSunflower/CBiMAF-Context-enhanced-Bidirectional-Multimodal-Attentive-Fusion}}
}
```
