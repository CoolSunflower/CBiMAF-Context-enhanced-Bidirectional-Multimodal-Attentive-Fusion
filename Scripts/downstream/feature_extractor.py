"""
Extract fused features from a trained MAF model for downstream classification.
"""

import numpy as np
import os
import torch
from tqdm import tqdm


def extract_features(model, dataloader, device):
    """
    Extract fused, visual, and textual features from model.
    Returns dict with 'fused', 'visual', 'textual', 'labels' arrays.
    """
    model.eval()
    all_fused, all_visual, all_textual, all_labels = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            result = model(images, input_ids, attention_mask, return_features=True)
            if isinstance(result, tuple):
                features = result[-1]
            else:
                continue

            all_fused.append(features['fused'].cpu().numpy())
            all_visual.append(features['visual'].cpu().numpy())
            all_textual.append(features['textual'].cpu().numpy())
            all_labels.extend(labels.numpy())

    return {
        'fused': np.concatenate(all_fused, axis=0),
        'visual': np.concatenate(all_visual, axis=0),
        'textual': np.concatenate(all_textual, axis=0),
        'labels': np.array(all_labels)
    }


def load_model_for_extraction(model_dir, variant, model_type, device):
    """Load a trained model for feature extraction."""
    if model_type == 'og':
        import models as m
        model = m.MAF(m.clip_model, num_classes=5, num_heads=16, variant=variant)
        model_path = os.path.join(model_dir, f'maf_model_{variant}.pth')
        if not os.path.exists(model_path):
            model_path = os.path.join(model_dir, 'maf_model.pth')
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        import clip
        from reimpl.models_reimpl import MAFReimpl
        clip_model_full, _ = clip.load("ViT-B/32", device=device)
        clip_visual = clip_model_full.visual.float().to(device)
        model = MAFReimpl(clip_visual, num_classes=5, num_heads=16,
                          variant=variant)
        model_path = os.path.join(model_dir, f'maf_reimpl_{variant}.pth')
        model.load_state_dict(torch.load(model_path, map_location=device))

    model = model.to(device)
    model.eval()
    return model


def save_features(features_dict, output_path):
    """Save extracted features to NPZ file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez(output_path, **features_dict)
    print(f"Features saved to {output_path}")


def load_features(features_path):
    """Load features from NPZ file."""
    data = np.load(features_path)
    return {k: data[k] for k in data.files}
