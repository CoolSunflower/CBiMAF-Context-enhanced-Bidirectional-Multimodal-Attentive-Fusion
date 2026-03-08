"""
Centralized metrics computation and persistence for MAF project.
Provides compute_all_metrics, confusion matrix saving, and CSV export.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report)
from imblearn.metrics import macro_averaged_mean_absolute_error

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']

def compute_all_metrics(true, pred, probs=None):
    """Return a dict of all metrics matching the paper's Table 4."""
    metrics = {
        'accuracy': accuracy_score(true, pred),
        'weighted_precision': precision_score(true, pred, average='weighted', zero_division=0),
        'weighted_recall': recall_score(true, pred, average='weighted', zero_division=0),
        'weighted_f1': f1_score(true, pred, average='weighted', zero_division=0),
        'macro_f1': f1_score(true, pred, average='macro', zero_division=0),
        'mmae': macro_averaged_mean_absolute_error(true, pred),
    }
    return metrics

def save_confusion_matrix(true, pred, output_dir, variant='full'):
    """Generate and save confusion matrix heatmap."""
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    cm = confusion_matrix(true, pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(f'Confusion Matrix - MAF ({variant})')
    plt.tight_layout()
    path = os.path.join(output_dir, 'figures', f'confusion_matrix_{variant}.png')
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {path}")

def save_metrics_to_csv(metrics_dict, output_dir, variant='full'):
    """Save scalar metrics to CSV for comparison."""
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)
    row = {k: v for k, v in metrics_dict.items()
           if not isinstance(v, (np.ndarray, dict))}
    row['variant'] = variant
    df = pd.DataFrame([row])
    csv_path = os.path.join(output_dir, 'logs', f'metrics_{variant}.csv')
    df.to_csv(csv_path, index=False)
    print(f"Metrics saved to {csv_path}")

def print_all_metrics(true, pred, variant='full'):
    """Print all metrics to console."""
    metrics = compute_all_metrics(true, pred)
    report = classification_report(true, pred, target_names=CLASS_NAMES, digits=3)
    print(f"\n{'='*50}")
    print(f"Results for variant: {variant}")
    print(f"{'='*50}")
    print(report)
    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Weighted Precision: {metrics['weighted_precision']:.4f}")
    print(f"Weighted Recall:    {metrics['weighted_recall']:.4f}")
    print(f"Weighted F1:        {metrics['weighted_f1']:.4f}")
    print(f"Macro F1:           {metrics['macro_f1']:.4f}")
    print(f"MMAE:               {metrics['mmae']:.4f}")
    return metrics
