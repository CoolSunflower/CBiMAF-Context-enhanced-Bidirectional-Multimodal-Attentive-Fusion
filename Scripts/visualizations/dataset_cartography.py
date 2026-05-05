"""
Dataset cartography: categorize training samples as easy/ambiguous/hard.
Reference: Swayamdipta et al., "Dataset Cartography" (EMNLP 2020)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm


CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']


def collect_training_dynamics(model, train_loader, device, epochs_to_collect=None):
    """
    Collect per-sample prediction dynamics across epochs.
    Should be called after each epoch during training to record dynamics.

    If called once with the current model, does a single-epoch snapshot.
    Returns dict: sample_idx -> true_class_prob
    """
    model.eval()
    sample_probs = {}
    idx_counter = 0

    with torch.no_grad():
        for batch in tqdm(train_loader, desc="Collecting dynamics"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].numpy()

            outputs = model(images, input_ids, attention_mask)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs, dim=1).cpu().numpy()

            for j in range(len(labels)):
                true_class = int(labels[j])
                true_prob = float(probs[j, true_class])
                pred_class = int(probs[j].argmax())
                sample_probs[idx_counter] = {
                    'true_prob': true_prob,
                    'pred_class': pred_class,
                    'true_class': true_class,
                    'correct': pred_class == true_class
                }
                idx_counter += 1

    return sample_probs


def compute_cartography_from_history(epoch_dynamics_list):
    """
    Compute cartography metrics from a list of per-epoch dynamics.
    epoch_dynamics_list: list of dicts (one per epoch), each mapping
                        sample_idx -> {'true_prob': ..., 'correct': ...}
    Returns: confidence, variability, correctness arrays (one value per sample)
    """
    n_samples = len(epoch_dynamics_list[0])
    n_epochs = len(epoch_dynamics_list)

    confidence = np.zeros(n_samples)
    variability = np.zeros(n_samples)
    correctness = np.zeros(n_samples)

    for idx in range(n_samples):
        probs = [epoch_dynamics_list[e][idx]['true_prob']
                 for e in range(n_epochs)]
        corrects = [epoch_dynamics_list[e][idx]['correct']
                    for e in range(n_epochs)]
        confidence[idx] = np.mean(probs)
        variability[idx] = np.std(probs)
        correctness[idx] = np.mean(corrects)

    return confidence, variability, correctness


def compute_cartography_single_epoch(model, train_loader, device):
    """Simplified version using only the final trained model."""
    dynamics = collect_training_dynamics(model, train_loader, device)
    n_samples = len(dynamics)

    confidence = np.array([dynamics[i]['true_prob'] for i in range(n_samples)])
    true_classes = np.array([dynamics[i]['true_class'] for i in range(n_samples)])
    correctness = np.array([1.0 if dynamics[i]['correct'] else 0.0
                            for i in range(n_samples)])

    # Variability is 0 for single epoch; use confidence spread as proxy
    variability = np.abs(confidence - 0.5)

    return confidence, variability, correctness, true_classes


def plot_cartography(confidence, variability, correctness, output_path,
                     true_classes=None):
    """Scatter plot: x=variability, y=confidence, color=correctness."""
    fig, ax = plt.subplots(figsize=(10, 8))

    scatter = ax.scatter(variability, confidence, c=correctness,
                         cmap='RdYlGn', alpha=0.5, s=15, vmin=0, vmax=1)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Correctness')

    ax.set_xlabel('Variability')
    ax.set_ylabel('Confidence')
    ax.set_title('Dataset Cartography')

    # Annotate regions
    ax.axhline(0.7, color='gray', linestyle='--', alpha=0.3)
    ax.axhline(0.3, color='gray', linestyle='--', alpha=0.3)
    ax.text(0.02, 0.95, 'Easy', transform=ax.transAxes, fontsize=12,
            color='green', alpha=0.5)
    ax.text(0.5, 0.5, 'Ambiguous', transform=ax.transAxes, fontsize=12,
            color='orange', alpha=0.5)
    ax.text(0.02, 0.05, 'Hard', transform=ax.transAxes, fontsize=12,
            color='red', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_cartography_by_class(confidence, variability, true_classes, output_path):
    """Per-class cartography scatter plots."""
    fig, axes = plt.subplots(1, 5, figsize=(25, 5), sharey=True, sharex=True)

    for i, (name, ax) in enumerate(zip(CLASS_NAMES, axes)):
        mask = true_classes == i
        ax.scatter(variability[mask], confidence[mask],
                   alpha=0.4, s=15, c='steelblue')
        ax.set_title(f'{name} (n={mask.sum()})')
        ax.set_xlabel('Variability')
        if i == 0:
            ax.set_ylabel('Confidence')

    plt.suptitle('Dataset Cartography by Class')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def categorize_samples(confidence, variability):
    """Categorize samples into easy/ambiguous/hard."""
    easy = (confidence > 0.7) & (variability < 0.2)
    hard = confidence < 0.3
    ambiguous = ~easy & ~hard
    return {
        'easy': np.where(easy)[0],
        'ambiguous': np.where(ambiguous)[0],
        'hard': np.where(hard)[0]
    }


def run_cartography(model, train_loader, device, output_dir):
    """Run dataset cartography analysis."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Running dataset cartography...")
    confidence, variability, correctness, true_classes = \
        compute_cartography_single_epoch(model, train_loader, device)

    plot_cartography(confidence, variability, correctness,
        os.path.join(fig_dir, 'dataset_cartography.png'),
        true_classes=true_classes)
    plot_cartography_by_class(confidence, variability, true_classes,
        os.path.join(fig_dir, 'cartography_by_class.png'))

    categories = categorize_samples(confidence, variability)
    print(f"  Easy: {len(categories['easy'])} samples")
    print(f"  Ambiguous: {len(categories['ambiguous'])} samples")
    print(f"  Hard: {len(categories['hard'])} samples")
    print("Dataset cartography complete.")

    return categories
