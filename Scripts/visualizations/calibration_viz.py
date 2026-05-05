"""
Calibration and curve-based evaluations: ROC, PR, Calibration plots.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']
CLASS_COLORS = ['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e', '#9467bd']


def plot_roc_curves(true_labels, probs, output_path):
    """One-vs-rest ROC curves with AUC per class."""
    true_labels = np.array(true_labels, dtype=int)
    probs = np.array(probs)
    true_bin = label_binarize(true_labels, classes=[0, 1, 2, 3, 4])

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        fpr, tpr, _ = roc_curve(true_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{name} (AUC={roc_auc:.3f})')

    # Micro-average
    fpr_micro, tpr_micro, _ = roc_curve(true_bin.ravel(), probs.ravel())
    roc_auc_micro = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, color='navy', lw=2, linestyle='--',
            label=f'Micro-avg (AUC={roc_auc_micro:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves (One-vs-Rest)')
    ax.legend(loc='lower right')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_pr_curves(true_labels, probs, output_path):
    """One-vs-rest Precision-Recall curves."""
    true_labels = np.array(true_labels, dtype=int)
    probs = np.array(probs)
    true_bin = label_binarize(true_labels, classes=[0, 1, 2, 3, 4])

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        precision, recall, _ = precision_recall_curve(true_bin[:, i], probs[:, i])
        ap = average_precision_score(true_bin[:, i], probs[:, i])
        ax.plot(recall, precision, color=color, lw=2,
                label=f'{name} (AP={ap:.3f})')

    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves (One-vs-Rest)')
    ax.legend(loc='lower left')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_calibration_curve(true_labels, probs, output_path):
    """Reliability diagram: predicted probability vs actual frequency."""
    true_labels = np.array(true_labels, dtype=int)
    probs = np.array(probs)
    true_bin = label_binarize(true_labels, classes=[0, 1, 2, 3, 4])

    fig, ax = plt.subplots(figsize=(8, 8))

    for i, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                true_bin[:, i], probs[:, i], n_bins=10, strategy='uniform')
            ax.plot(mean_predicted_value, fraction_of_positives,
                    'o-', color=color, label=name, lw=2)
        except Exception:
            pass

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Perfectly calibrated')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of Positives')
    ax.set_title('Calibration Plot (Reliability Diagram)')
    ax.legend(loc='upper left')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_calibration_viz(true, pred, probs, output_dir):
    """Run all calibration and curve visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    if probs is None:
        print("  No probabilities available, skipping calibration viz")
        return

    print("Generating calibration visualizations...")
    plot_roc_curves(true, probs,
        os.path.join(fig_dir, 'roc_curves.png'))
    plot_pr_curves(true, probs,
        os.path.join(fig_dir, 'pr_curves.png'))
    plot_calibration_curve(true, probs,
        os.path.join(fig_dir, 'calibration_curve.png'))
    print("Calibration visualizations complete.")
