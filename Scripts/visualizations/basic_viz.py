"""
Basic essential visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from sklearn.metrics import confusion_matrix, classification_report

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']


def plot_confusion_matrix_heatmap(true, pred, output_path, title='Confusion Matrix'):
    """Standard confusion matrix heatmap."""
    cm = confusion_matrix(true, pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_per_class_f1_bar(true, pred, output_path):
    """Horizontal bar chart of per-class F1 scores."""
    report = classification_report(true, pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    f1_scores = [report[c]['f1-score'] for c in CLASS_NAMES]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.RdYlGn(np.array(f1_scores))
    bars = ax.barh(CLASS_NAMES, f1_scores, color=colors)
    ax.set_xlabel('F1 Score')
    ax.set_title('Per-Class F1 Scores')
    ax.set_xlim(0, 1.0)
    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_training_curves(history, output_path):
    """Dual-axis plot of training loss and accuracy over epochs."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    color_loss = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color=color_loss)
    ax1.plot(epochs, history['train_loss'], 'o-', color=color_loss, label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color_loss)

    ax2 = ax1.twinx()
    color_acc = 'tab:blue'
    ax2.set_ylabel('Accuracy', color=color_acc)
    ax2.plot(epochs, history['train_acc'], 's-', color='tab:blue', label='Train Acc')
    ax2.plot(epochs, history['val_acc'], '^-', color='tab:green', label='Val Acc')
    ax2.tick_params(axis='y', labelcolor=color_acc)
    ax2.set_ylim(0, 1.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    ax1.set_title('Training Curves')
    fig.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_classification_report_heatmap(true, pred, output_path):
    """Heatmap visualization of classification report."""
    report = classification_report(true, pred, target_names=CLASS_NAMES,
                                   output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T
    # Keep only per-class rows + averages
    rows_to_keep = CLASS_NAMES + ['macro avg', 'weighted avg']
    df = df.loc[[r for r in rows_to_keep if r in df.index],
                ['precision', 'recall', 'f1-score']]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df, annot=True, fmt='.3f', cmap='YlOrRd', vmin=0, vmax=1, ax=ax)
    ax.set_title('Classification Report')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_class_distribution(dataset_path, output_path):
    """Stacked bar chart of class distribution across splits."""
    CLASS_LABEL_MAP = {0: 'NoAg', 1: 'GAg', 2: 'PAg', 3: 'RAg', 4: 'Oth'}
    CLASS_MAP = {
        "non-aggressive": 0, "gendered aggression": 1,
        "political aggression": 2, "religious aggression": 3, "others": 4
    }

    splits = {}
    for name, fname in [('Train', 'training_set.csv'),
                        ('Validation', 'validation_set.csv'),
                        ('Test', 'testing_set.csv')]:
        df = pd.read_csv(os.path.join(dataset_path, fname))
        df['Label'] = df['Label'].replace(CLASS_MAP)
        counts = df['Label'].value_counts().sort_index()
        splits[name] = [counts.get(i, 0) for i in range(5)]

    x = np.arange(5)
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (split_name, counts) in enumerate(splits.items()):
        ax.bar(x + i * width, counts, width, label=split_name)
        for j, v in enumerate(counts):
            ax.text(x[j] + i * width, v + 5, str(v), ha='center', fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel('Number of Samples')
    ax.set_title('Class Distribution across Data Splits')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_basic_viz(true, pred, probs, history, dataset_path, output_dir):
    """Run all basic visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Generating basic visualizations...")
    plot_confusion_matrix_heatmap(true, pred,
        os.path.join(fig_dir, 'basic_confusion_matrix.png'))
    plot_per_class_f1_bar(true, pred,
        os.path.join(fig_dir, 'basic_per_class_f1.png'))
    if history:
        plot_training_curves(history,
            os.path.join(fig_dir, 'basic_training_curves.png'))
    plot_classification_report_heatmap(true, pred,
        os.path.join(fig_dir, 'basic_classification_report.png'))
    if dataset_path:
        plot_class_distribution(dataset_path,
            os.path.join(fig_dir, 'basic_class_distribution.png'))
    print("Basic visualizations complete.")
