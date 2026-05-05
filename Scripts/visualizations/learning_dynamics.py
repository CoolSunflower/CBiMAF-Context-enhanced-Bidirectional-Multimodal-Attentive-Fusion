"""
Learning dynamics and training stability visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm


def plot_training_curves(history, variant, output_path):
    """Dual-axis: loss (left y) and accuracy (right y) over epochs."""
    if not history or not history.get('train_loss'):
        return

    epochs = range(1, len(history['train_loss']) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:red')
    ax1.plot(epochs, history['train_loss'], 'o-', color='tab:red',
             label='Train Loss', markersize=4)
    ax1.tick_params(axis='y', labelcolor='tab:red')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Accuracy', color='tab:blue')
    ax2.plot(epochs, history['train_acc'], 's-', color='tab:blue',
             label='Train Acc', markersize=4)
    ax2.plot(epochs, history['val_acc'], '^-', color='tab:green',
             label='Val Acc', markersize=4)
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    ax2.set_ylim(0, 1.0)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

    ax1.set_title(f'Training Curves - {variant}')
    fig.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_multi_variant_training_curves(histories_dict, output_path):
    """Overlay training curves for all variants."""
    if not histories_dict:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

    for i, (variant, history) in enumerate(histories_dict.items()):
        if not history or not history.get('train_loss'):
            continue
        epochs = range(1, len(history['train_loss']) + 1)
        color = colors[i % len(colors)]

        axes[0].plot(epochs, history['train_loss'], '-', color=color,
                     label=variant, linewidth=1.5)
        axes[1].plot(epochs, history['train_acc'], '-', color=color,
                     label=variant, linewidth=1.5)
        axes[2].plot(epochs, history['val_acc'], '-', color=color,
                     label=variant, linewidth=1.5)

    for ax, title in zip(axes, ['Training Loss', 'Training Accuracy', 'Validation Accuracy']):
        ax.set_xlabel('Epoch')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def bootstrap_prediction_stability(model, test_loader, device, n_bootstrap=50):
    """Compute prediction stability via bootstrap resampling."""
    model.eval()

    # First, collect all predictions
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            outputs = model(images, input_ids, attention_mask)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    n_samples = len(all_preds)

    # Bootstrap: resample with replacement and measure prediction consistency
    bootstrap_preds = np.zeros((n_bootstrap, n_samples), dtype=int)
    for b in range(n_bootstrap):
        # Resample indices
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        bootstrap_preds[b] = all_preds[indices]

    # For each sample, compute how consistently it's classified
    consistency = np.zeros(n_samples)
    for i in range(n_samples):
        preds_for_sample = bootstrap_preds[:, i]
        most_common = np.bincount(preds_for_sample).max()
        consistency[i] = most_common / n_bootstrap

    return consistency, all_labels


def plot_prediction_consistency(consistency, labels, output_path):
    """Histogram of prediction consistency scores."""
    CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Overall distribution
    axes[0].hist(consistency, bins=30, color='steelblue', alpha=0.7)
    axes[0].set_xlabel('Prediction Consistency')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Overall Prediction Consistency Distribution')
    axes[0].axvline(np.mean(consistency), color='red', linestyle='--',
                    label=f'Mean: {np.mean(consistency):.3f}')
    axes[0].legend()

    # Per-class
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        axes[1].hist(consistency[mask], bins=20, alpha=0.5, label=name, density=True)
    axes[1].set_xlabel('Prediction Consistency')
    axes[1].set_ylabel('Density')
    axes[1].set_title('Per-Class Prediction Consistency')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_learning_dynamics(histories, model, test_loader, device, output_dir,
                          skip_expensive=False):
    """Run all learning dynamics visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Generating learning dynamics visualizations...")

    # Per-variant training curves
    if isinstance(histories, dict):
        for variant, history in histories.items():
            plot_training_curves(history, variant,
                os.path.join(fig_dir, f'training_curves_{variant}.png'))
        if len(histories) > 1:
            plot_multi_variant_training_curves(histories,
                os.path.join(fig_dir, 'multi_variant_curves.png'))

    # Bootstrap stability
    if not skip_expensive and model is not None and test_loader is not None:
        print("  Computing bootstrap prediction stability...")
        consistency, labels = bootstrap_prediction_stability(
            model, test_loader, device)
        plot_prediction_consistency(consistency, labels,
            os.path.join(fig_dir, 'prediction_consistency.png'))

    print("Learning dynamics visualizations complete.")
