"""
Embedding space visualizations: t-SNE, UMAP, class centroid similarity, separation indices.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import os
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']
CLASS_COLORS = ['#2ca02c', '#d62728', '#1f77b4', '#ff7f0e', '#9467bd']


def extract_embeddings(model, dataloader, device):
    """Extract visual, textual, and fused embeddings from model."""
    model.eval()
    all_visual = []
    all_textual = []
    all_fused = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            result = model(images, input_ids, attention_mask, return_features=True)
            if isinstance(result, tuple):
                _, features = result[0], result[-1]
            else:
                continue

            all_visual.append(features['visual'].cpu().numpy())
            all_textual.append(features['textual'].cpu().numpy())
            all_fused.append(features['fused'].cpu().numpy())
            all_labels.extend(labels.numpy())

    return {
        'visual': np.concatenate(all_visual, axis=0),
        'textual': np.concatenate(all_textual, axis=0),
        'fused': np.concatenate(all_fused, axis=0),
        'labels': np.array(all_labels)
    }


def _plot_2d(embeddings_2d, labels, title, output_path):
    """Helper for 2D scatter plot colored by class."""
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                   c=CLASS_COLORS[i], label=name, alpha=0.6, s=20)
    ax.legend(fontsize=10)
    ax.set_title(title)
    ax.set_xlabel('Dimension 1')
    ax.set_ylabel('Dimension 2')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def _plot_3d(embeddings_3d, labels, title, output_path):
    """Helper for 3D scatter plot colored by class."""
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        ax.scatter(embeddings_3d[mask, 0], embeddings_3d[mask, 1],
                   embeddings_3d[mask, 2], c=CLASS_COLORS[i],
                   label=name, alpha=0.6, s=15)
    ax.legend(fontsize=10)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_tsne_2d(embeddings, labels, space_name, output_path):
    """t-SNE 2D visualization."""
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    reduced = tsne.fit_transform(embeddings)
    _plot_2d(reduced, labels, f't-SNE 2D - {space_name}', output_path)


def plot_tsne_3d(embeddings, labels, space_name, output_path):
    """t-SNE 3D visualization."""
    tsne = TSNE(n_components=3, random_state=42, perplexity=30)
    reduced = tsne.fit_transform(embeddings)
    _plot_3d(reduced, labels, f't-SNE 3D - {space_name}', output_path)


def plot_umap_2d(embeddings, labels, space_name, output_path):
    """UMAP 2D visualization."""
    import umap
    reducer = umap.UMAP(n_components=2, random_state=42)
    reduced = reducer.fit_transform(embeddings)
    _plot_2d(reduced, labels, f'UMAP 2D - {space_name}', output_path)


def plot_umap_3d(embeddings, labels, space_name, output_path):
    """UMAP 3D visualization."""
    import umap
    reducer = umap.UMAP(n_components=3, random_state=42)
    reduced = reducer.fit_transform(embeddings)
    _plot_3d(reduced, labels, f'UMAP 3D - {space_name}', output_path)


def plot_class_centroid_similarity(embeddings, labels, output_path):
    """5x5 cosine similarity heatmap between class centroids."""
    centroids = []
    for i in range(5):
        mask = labels == i
        centroids.append(embeddings[mask].mean(axis=0))
    centroids = np.array(centroids)

    sim_matrix = cosine_similarity(centroids)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(sim_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
                vmin=-1, vmax=1)
    ax.set_title('Class Centroid Cosine Similarity')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def compute_separation_indices(embeddings, labels):
    """Compute silhouette score and Davies-Bouldin index."""
    sil = silhouette_score(embeddings, labels)
    db = davies_bouldin_score(embeddings, labels)
    return {'silhouette_score': sil, 'davies_bouldin_index': db}


def run_all_embedding_viz(model, dataloader, device, output_dir, skip_expensive=False):
    """Run all embedding visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Extracting embeddings...")
    emb = extract_embeddings(model, dataloader, device)

    for space_name, key in [('Visual', 'visual'), ('Textual', 'textual'), ('Fused', 'fused')]:
        print(f"  t-SNE 2D for {space_name}...")
        plot_tsne_2d(emb[key], emb['labels'], space_name,
                     os.path.join(fig_dir, f'tsne_2d_{key}.png'))

        if not skip_expensive:
            print(f"  t-SNE 3D for {space_name}...")
            plot_tsne_3d(emb[key], emb['labels'], space_name,
                         os.path.join(fig_dir, f'tsne_3d_{key}.png'))
            print(f"  UMAP 2D for {space_name}...")
            plot_umap_2d(emb[key], emb['labels'], space_name,
                         os.path.join(fig_dir, f'umap_2d_{key}.png'))
            print(f"  UMAP 3D for {space_name}...")
            plot_umap_3d(emb[key], emb['labels'], space_name,
                         os.path.join(fig_dir, f'umap_3d_{key}.png'))

    print("  Class centroid similarity...")
    plot_class_centroid_similarity(emb['fused'], emb['labels'],
        os.path.join(fig_dir, 'class_centroid_similarity.png'))

    print("  Separation indices...")
    indices = compute_separation_indices(emb['fused'], emb['labels'])
    print(f"    Silhouette Score: {indices['silhouette_score']:.4f}")
    print(f"    Davies-Bouldin Index: {indices['davies_bouldin_index']:.4f}")

    print("Embedding visualizations complete.")
    return emb, indices
