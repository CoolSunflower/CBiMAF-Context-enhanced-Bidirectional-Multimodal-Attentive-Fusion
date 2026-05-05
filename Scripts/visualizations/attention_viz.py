"""
Attention and gradient-based visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import torch
import torch.nn.functional as F

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']


def extract_attention_weights(model, batch, device):
    """Extract attention weights from model for a batch.
    Handles both OG (return_features) and reimpl (return_attention) models.
    """
    model.eval()
    images = batch['image'].to(device)
    input_ids = batch['input_ids'].to(device)
    attention_mask = batch['attention_mask'].to(device)

    with torch.no_grad():
        # Try return_attention first (reimpl model)
        try:
            result = model(images, input_ids, attention_mask,
                           return_attention=True)
        except TypeError:
            # OG model doesn't support return_attention
            return None, None

        if isinstance(result, tuple) and len(result) >= 2:
            outputs = result[0]
            extras = result[1]
            # reimpl returns dict with 'attention_weights' key
            if isinstance(extras, dict):
                attn_weights = extras.get('attention_weights')
                if attn_weights is None:
                    return None, outputs
                return attn_weights.cpu().numpy(), outputs
            else:
                # Direct tensor
                return extras.cpu().numpy(), outputs
        else:
            return None, None


def plot_attention_heatmap(attn_weights, text_tokens, sample_idx, output_path,
                           max_text_tokens=30, max_visual_tokens=50):
    """Plot attention heatmap for a single sample."""
    if attn_weights is None:
        return

    # attn_weights shape: [batch, target_len, source_len]
    attn = attn_weights[sample_idx]  # [target_len, source_len]

    # Trim for visualization
    attn = attn[:max_text_tokens, :max_visual_tokens]
    text_labels = text_tokens[:max_text_tokens] if text_tokens else [
        f't{i}' for i in range(attn.shape[0])]
    vis_labels = [f'v{i}' for i in range(attn.shape[1])]

    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(attn, xticklabels=vis_labels, yticklabels=text_labels,
                cmap='viridis', ax=ax)
    ax.set_xlabel('Visual Tokens')
    ax.set_ylabel('Text Tokens')
    ax.set_title(f'Cross-Modal Attention Heatmap (Sample {sample_idx})')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_attention_weight_distribution(all_attn_weights, output_path):
    """Histogram of attention weight values across the dataset."""
    flat_weights = all_attn_weights.flatten()
    # Remove very small weights for cleaner visualization
    flat_weights = flat_weights[flat_weights > 1e-6]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(flat_weights, bins=100, density=True, alpha=0.7, color='steelblue')
    ax.set_xlabel('Attention Weight')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of Cross-Modal Attention Weights')
    ax.axvline(np.mean(flat_weights), color='red', linestyle='--',
               label=f'Mean: {np.mean(flat_weights):.4f}')
    ax.axvline(np.median(flat_weights), color='orange', linestyle='--',
               label=f'Median: {np.median(flat_weights):.4f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_token_importance(attn_weights, text_tokens, sample_idx, output_path,
                          top_k=20):
    """Bar chart of text token importance (mean attention to visual tokens)."""
    if attn_weights is None:
        return

    attn = attn_weights[sample_idx]  # [target_len, source_len]
    # Mean attention each text token gives across all visual tokens
    token_importance = attn.mean(axis=1)

    if text_tokens is None:
        text_tokens = [f'token_{i}' for i in range(len(token_importance))]

    # Filter out padding tokens (very low importance)
    valid_mask = token_importance > 1e-6
    token_importance = token_importance[valid_mask]
    text_tokens = [t for t, v in zip(text_tokens, valid_mask) if v]

    # Sort and take top_k
    sorted_idx = np.argsort(token_importance)[::-1][:top_k]
    top_tokens = [text_tokens[i] for i in sorted_idx]
    top_scores = [token_importance[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_tokens)), top_scores[::-1], color='steelblue')
    ax.set_yticks(range(len(top_tokens)))
    ax.set_yticklabels(top_tokens[::-1])
    ax.set_xlabel('Mean Attention Weight')
    ax.set_title(f'Top-{top_k} Text Token Importance (Sample {sample_idx})')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def compute_gradcam(model, image, input_ids, attention_mask, target_class, device):
    """
    Compute GradCAM-style visualization for the visual encoder.
    Works by computing gradients of target class logit w.r.t. visual features.
    """
    model.eval()
    image = image.unsqueeze(0).to(device) if image.dim() == 3 else image.to(device)
    input_ids = input_ids.unsqueeze(0).to(device) if input_ids.dim() == 1 else input_ids.to(device)
    attention_mask = attention_mask.unsqueeze(0).to(device) if attention_mask.dim() == 1 else attention_mask.to(device)

    # Enable gradients
    image.requires_grad_(True)

    output = model(image, input_ids, attention_mask)
    if isinstance(output, tuple):
        output = output[0]

    # Compute gradient of target class score w.r.t input image
    target_score = output[0, target_class]
    target_score.backward()

    # Get gradient and compute saliency
    gradient = image.grad.data[0]  # [3, 224, 224]
    saliency = gradient.abs().mean(dim=0)  # [224, 224]
    saliency = saliency.cpu().numpy()

    # Normalize
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    return saliency


def plot_gradcam(saliency, original_image, output_path, title='GradCAM'):
    """Overlay saliency map on original image."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    if hasattr(original_image, 'numpy'):
        img = original_image.numpy()
    else:
        img = original_image
    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)
    # Denormalize
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)

    axes[0].imshow(img)
    axes[0].set_title('Original')
    axes[0].axis('off')

    # Saliency
    axes[1].imshow(saliency, cmap='hot')
    axes[1].set_title('Saliency Map')
    axes[1].axis('off')

    # Overlay
    axes[2].imshow(img)
    axes[2].imshow(saliency, cmap='hot', alpha=0.5)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def run_attention_viz(model, dataloader, tokenizer, device, output_dir, n_samples=5):
    """Run all attention visualizations."""
    fig_dir = os.path.join(output_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    print("Generating attention visualizations...")
    all_attn = []

    for i, batch in enumerate(dataloader):
        if i >= (n_samples // dataloader.batch_size + 1):
            break

        attn_weights, outputs = extract_attention_weights(model, batch, device)
        if attn_weights is not None:
            all_attn.append(attn_weights)

            for j in range(min(batch['image'].size(0), n_samples - i * dataloader.batch_size)):
                if i * dataloader.batch_size + j >= n_samples:
                    break
                sample_idx = j
                idx = i * dataloader.batch_size + j

                # Decode text tokens
                tokens = tokenizer.convert_ids_to_tokens(
                    batch['input_ids'][j].tolist())

                plot_attention_heatmap(attn_weights, tokens, sample_idx,
                    os.path.join(fig_dir, f'attention_heatmap_sample_{idx}.png'))
                plot_token_importance(attn_weights, tokens, sample_idx,
                    os.path.join(fig_dir, f'token_importance_sample_{idx}.png'))

                # GradCAM
                try:
                    saliency = compute_gradcam(
                        model, batch['image'][j], batch['input_ids'][j],
                        batch['attention_mask'][j],
                        batch['label'][j].item(), device)
                    plot_gradcam(saliency, batch['image'][j],
                        os.path.join(fig_dir, f'gradcam_sample_{idx}.png'),
                        title=f'GradCAM - Sample {idx} (Class: {CLASS_NAMES[batch["label"][j]]})')
                except Exception as e:
                    print(f"  GradCAM failed for sample {idx}: {e}")

    if all_attn:
        all_attn_concat = np.concatenate(all_attn, axis=0)
        plot_attention_weight_distribution(all_attn_concat,
            os.path.join(fig_dir, 'attention_weight_distribution.png'))

    print("Attention visualizations complete.")
