"""
Modality contribution and agreement analysis visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import torch

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']


def compare_variant_metrics(metrics_dict):
    """Compare metrics across ablation variants. Returns DataFrame."""
    rows = []
    for variant, metrics in metrics_dict.items():
        rows.append({
            'Variant': variant,
            'Accuracy': metrics['accuracy'],
            'Weighted F1': metrics['weighted_f1'],
            'Macro F1': metrics['macro_f1'],
            'MMAE': metrics['mmae'],
        })
    df = pd.DataFrame(rows)
    return df


def plot_modality_contribution_bar(metrics_dict, output_path):
    """Grouped bar chart of Acc/WF1/1-MMAE for each variant."""
    df = compare_variant_metrics(metrics_dict)
    # Add 1-MMAE for visualization (higher=better)
    df['1-MMAE'] = 1 - df['MMAE']

    metrics_to_plot = ['Accuracy', 'Weighted F1', '1-MMAE']
    x = np.arange(len(df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(metrics_to_plot):
        bars = ax.bar(x + i * width, df[metric], width, label=metric)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x + width)
    ax.set_xticklabels(df['Variant'], rotation=15)
    ax.set_ylabel('Score')
    ax.set_title('Modality Contribution Analysis (Ablation Variants)')
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def compute_modality_agreement(preds_full, preds_no_vf, preds_no_tf, labels):
    """Compute agreement stats between variant predictions."""
    labels = np.array(labels)
    preds_full = np.array(preds_full)
    preds_no_vf = np.array(preds_no_vf)
    preds_no_tf = np.array(preds_no_tf)

    stats = {
        'full_vs_no_vf_agreement': np.mean(preds_full == preds_no_vf),
        'full_vs_no_tf_agreement': np.mean(preds_full == preds_no_tf),
        'no_vf_vs_no_tf_agreement': np.mean(preds_no_vf == preds_no_tf),
    }

    # Per-class agreement
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        if mask.sum() > 0:
            stats[f'{name}_full_vs_no_vf'] = np.mean(
                preds_full[mask] == preds_no_vf[mask])
            stats[f'{name}_full_vs_no_tf'] = np.mean(
                preds_full[mask] == preds_no_tf[mask])

    return stats


def plot_modality_agreement_matrix(agreement_stats, output_path):
    """Heatmap of agreement between model variants."""
    variants = ['MAF', 'MAF w/o VF', 'MAF w/o TF']
    matrix = np.ones((3, 3))
    matrix[0, 1] = agreement_stats.get('full_vs_no_vf_agreement', 0)
    matrix[1, 0] = matrix[0, 1]
    matrix[0, 2] = agreement_stats.get('full_vs_no_tf_agreement', 0)
    matrix[2, 0] = matrix[0, 2]
    matrix[1, 2] = agreement_stats.get('no_vf_vs_no_tf_agreement', 0)
    matrix[2, 1] = matrix[1, 2]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(matrix, annot=True, fmt='.3f', cmap='YlGnBu',
                xticklabels=variants, yticklabels=variants, ax=ax,
                vmin=0, vmax=1)
    ax.set_title('Prediction Agreement Between Variants')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_error_overlap_venn(preds_full, preds_no_vf, preds_no_tf, labels, output_path):
    """Venn diagram showing overlap of errors across variant configurations."""
    try:
        from matplotlib_venn import venn3
    except ImportError:
        print("  matplotlib_venn not installed, skipping Venn diagram")
        return

    labels_arr = np.array(labels)
    errors_full = set(np.where(np.array(preds_full) != labels_arr)[0])
    errors_no_vf = set(np.where(np.array(preds_no_vf) != labels_arr)[0])
    errors_no_tf = set(np.where(np.array(preds_no_tf) != labels_arr)[0])

    fig, ax = plt.subplots(figsize=(8, 8))
    venn3([errors_full, errors_no_vf, errors_no_tf],
          set_labels=('MAF Full', 'MAF w/o VF', 'MAF w/o TF'), ax=ax)
    ax.set_title('Error Overlap Between Variants')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def gradient_based_attribution(model, batch, device):
    """Compute gradient-based attribution for visual vs textual modality."""
    model.eval()
    images = batch['image'].to(device).requires_grad_(True)
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['label'].to(device)

    output = model(images, input_ids, attention_mask)
    if isinstance(output, tuple):
        output = output[0]

    # Use predicted class for attribution
    pred_classes = output.argmax(dim=1)
    loss = sum(output[i, pred_classes[i]] for i in range(output.size(0)))
    loss.backward()

    visual_importance = images.grad.data.abs().mean().item()
    return visual_importance


def plot_gradient_attribution_comparison(vis_importances, output_path):
    """Bar chart comparing gradient-based visual importance across samples."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(vis_importances)), vis_importances, color='steelblue')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Mean Absolute Gradient')
    ax.set_title('Visual Modality Gradient-Based Attribution')
    ax.axhline(np.mean(vis_importances), color='red', linestyle='--',
               label=f'Mean: {np.mean(vis_importances):.4f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_modality_analysis(all_variant_results, output_dir):
    """Run all modality analysis visualizations.
    all_variant_results: dict mapping variant name -> {'metrics': ..., 'pred': ..., 'actual': ...}
    """
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Running modality analysis...")

    # Variant comparison
    metrics_dict = {v: r['metrics'] for v, r in all_variant_results.items()
                    if 'metrics' in r}
    if metrics_dict:
        plot_modality_contribution_bar(metrics_dict,
            os.path.join(fig_dir, 'modality_contribution.png'))

    # Agreement analysis (requires at least full, no_vf, no_tf)
    if all(v in all_variant_results for v in ['full', 'no_vf', 'no_tf']):
        labels = all_variant_results['full']['actual']
        preds_full = all_variant_results['full']['pred']
        preds_no_vf = all_variant_results['no_vf']['pred']
        preds_no_tf = all_variant_results['no_tf']['pred']

        agreement = compute_modality_agreement(
            preds_full, preds_no_vf, preds_no_tf, labels)
        plot_modality_agreement_matrix(agreement,
            os.path.join(fig_dir, 'modality_agreement.png'))
        plot_error_overlap_venn(preds_full, preds_no_vf, preds_no_tf, labels,
            os.path.join(fig_dir, 'error_overlap_venn.png'))

        # Print agreement stats
        for k, v in agreement.items():
            print(f"  {k}: {v:.4f}")

    print("Modality analysis complete.")
