"""
Error analysis visualizations: Sankey diagram, misclassification heatmap,
confidence distributions.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import confusion_matrix

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']


def plot_sankey_diagram(true_labels, pred_labels, output_path):
    """Sankey diagram showing flow from true to predicted labels."""
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("  plotly not installed, skipping Sankey diagram")
        return

    true_labels = np.array(true_labels, dtype=int)
    pred_labels = np.array(pred_labels, dtype=int)

    # Build source/target/value for Sankey
    src_labels = [f'True {n}' for n in CLASS_NAMES]
    tgt_labels = [f'Pred {n}' for n in CLASS_NAMES]
    all_labels = src_labels + tgt_labels

    sources, targets, values, colors = [], [], [], []
    for i in range(5):
        for j in range(5):
            count = int(np.sum((true_labels == i) & (pred_labels == j)))
            if count > 0:
                sources.append(i)
                targets.append(5 + j)
                values.append(count)
                colors.append('rgba(44, 160, 44, 0.4)' if i == j
                              else 'rgba(214, 39, 40, 0.3)')

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=15, thickness=20,
            label=all_labels,
            color=['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e', '#9467bd'] * 2
        ),
        link=dict(source=sources, target=targets, value=values, color=colors)
    ))
    fig.update_layout(title_text='Prediction Flow: True -> Predicted', font_size=12)

    # Save as HTML and try PNG
    fig.write_html(output_path.replace('.png', '.html'))
    try:
        fig.write_image(output_path)
    except Exception:
        print("  Could not save Sankey as PNG (kaleido issue), saved as HTML")


def plot_misclassification_heatmap(true_labels, pred_labels, output_path):
    """Row-normalized confusion matrix showing misclassification rates."""
    cm = confusion_matrix(true_labels, pred_labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='OrRd',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Misclassification Rate (Row-Normalized)')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_confidence_distribution(probs, true_labels, output_path):
    """Per-class distribution of predicted probabilities."""
    probs = np.array(probs)
    true_labels = np.array(true_labels, dtype=int)

    fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
    for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes)):
        # Probability for this class
        class_probs = probs[:, i]
        is_actual = true_labels == i

        ax.hist(class_probs[is_actual], bins=30, alpha=0.6,
                label=f'True {name}', density=True, color='green')
        ax.hist(class_probs[~is_actual], bins=30, alpha=0.4,
                label=f'Not {name}', density=True, color='red')
        ax.set_title(name)
        ax.set_xlabel('Predicted Prob')
        ax.legend(fontsize=7)

    axes[0].set_ylabel('Density')
    plt.suptitle('Confidence Distribution by Class')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_per_class_confidence_box(probs, true_labels, pred_labels, output_path):
    """Box plots of max prediction confidence: correct vs misclassified per class."""
    probs = np.array(probs)
    true_labels = np.array(true_labels, dtype=int)
    pred_labels = np.array(pred_labels, dtype=int)
    max_probs = probs.max(axis=1)
    correct = pred_labels == true_labels

    data = []
    for i, name in enumerate(CLASS_NAMES):
        mask = true_labels == i
        for idx in np.where(mask)[0]:
            data.append({
                'Class': name,
                'Max Confidence': max_probs[idx],
                'Correct': 'Correct' if correct[idx] else 'Misclassified'
            })

    import pandas as pd
    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df, x='Class', y='Max Confidence', hue='Correct', ax=ax)
    ax.set_title('Prediction Confidence: Correct vs Misclassified')
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_error_analysis(true, pred, probs, output_dir):
    """Run all error analysis visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Generating error analysis visualizations...")
    plot_sankey_diagram(true, pred,
        os.path.join(fig_dir, 'sankey_diagram.png'))
    plot_misclassification_heatmap(true, pred,
        os.path.join(fig_dir, 'misclassification_heatmap.png'))
    if probs is not None:
        plot_confidence_distribution(probs, true,
            os.path.join(fig_dir, 'confidence_distribution.png'))
        plot_per_class_confidence_box(probs, true, pred,
            os.path.join(fig_dir, 'confidence_boxplot.png'))
    print("Error analysis visualizations complete.")
