"""
Unified visualization runner. Works with both OG and reimplemented models.

Usage:
    python Scripts/visualizations/run_all_viz.py --model_type og --variant full
    python Scripts/visualizations/run_all_viz.py --model_type reimpl --variant full
    python Scripts/visualizations/run_all_viz.py --model_type og --variant full --viz_groups basic,error,calibration
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from visualizations.basic_viz import run_basic_viz
from visualizations.embedding_viz import run_all_embedding_viz
from visualizations.attention_viz import run_attention_viz
from visualizations.error_analysis_viz import run_error_analysis
from visualizations.calibration_viz import run_calibration_viz
from visualizations.dataset_cartography import run_cartography
from visualizations.learning_dynamics import run_learning_dynamics


def load_model_and_data(args, device):
    """Load appropriate model and data based on model_type."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../.."))
    dataset_base_path = os.path.join(root_dir, args.dataset_path)
    excel_path = os.path.join(dataset_base_path, '')
    memes_path = os.path.join(dataset_base_path, 'Img')
    saved_models_dir = os.path.join(root_dir, args.model_path)

    if args.model_type == 'og':
        import dataset as d
        import models as m
        import clip

        train_loader, val_loader, test_loader = d.load_dataset(
            excel_path, memes_path, args.max_len, args.batch_size)

        # Load model
        clip_model_vis = m.clip_model
        model = m.MAF(clip_model_vis, num_classes=5,
                      num_heads=args.heads, variant=args.variant)
        model_path = os.path.join(saved_models_dir, f'maf_model_{args.variant}.pth')

        # Backward compat: try loading with variant name, fallback to original name
        if not os.path.exists(model_path):
            model_path = os.path.join(saved_models_dir, 'maf_model.pth')

        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("sagorsarker/bangla-bert-base")

    else:  # reimpl
        from reimpl import dataset_reimpl as d
        from reimpl import models_reimpl as m

        train_loader, val_loader, test_loader = d.load_dataset(
            excel_path, memes_path, args.max_len, args.batch_size)

        import clip
        clip_model, _ = clip.load("ViT-B/32", device=device)
        clip_visual = clip_model.visual.float().to(device)
        model = m.MAFReimpl(clip_visual, num_classes=5,
                            num_heads=args.heads, variant=args.variant)
        model_path = os.path.join(saved_models_dir, f'maf_reimpl_{args.variant}.pth')
        model.load_state_dict(torch.load(model_path, map_location=device))
        model = model.to(device)
        model.eval()

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("sagorsarker/bangla-bert-base")

    return model, train_loader, val_loader, test_loader, tokenizer, dataset_base_path


def get_predictions(model, test_loader, device):
    """Run inference to get predictions and probabilities."""
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label']

            outputs = model(images, input_ids, attention_mask)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()

            all_labels.extend(labels.numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../.."))
    output_dir = os.path.join(root_dir, args.output_dir)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)

    # Parse visualization groups
    viz_groups = set(args.viz_groups.split(',')) if args.viz_groups else \
        {'basic', 'embedding', 'attention', 'error', 'calibration',
         'cartography', 'dynamics'}

    print(f"Loading model ({args.model_type}, variant={args.variant})...")
    model, train_loader, val_loader, test_loader, tokenizer, dataset_path = \
        load_model_and_data(args, device)

    print("Running inference on test set...")
    true_labels, pred_labels, probs = get_predictions(model, test_loader, device)

    print(f"\nVisualization groups to run: {viz_groups}")
    print(f"Output directory: {output_dir}")

    # Run each visualization group
    if 'basic' in viz_groups:
        run_basic_viz(true_labels, pred_labels, probs, None, dataset_path, output_dir)

    if 'embedding' in viz_groups:
        run_all_embedding_viz(model, test_loader, device, output_dir,
                              skip_expensive=args.skip_expensive)

    if 'attention' in viz_groups:
        run_attention_viz(model, test_loader, tokenizer, device, output_dir,
                          n_samples=args.n_samples)

    if 'error' in viz_groups:
        run_error_analysis(true_labels, pred_labels, probs, output_dir)

    if 'calibration' in viz_groups:
        run_calibration_viz(true_labels, pred_labels, probs, output_dir)

    if 'cartography' in viz_groups:
        run_cartography(model, train_loader, device, output_dir)

    if 'dynamics' in viz_groups:
        run_learning_dynamics({}, model, test_loader, device, output_dir,
                              skip_expensive=args.skip_expensive)

    print("\nAll visualizations complete!")
    print(f"Figures saved to: {os.path.join(output_dir, 'figures')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Unified Visualization Runner')
    parser.add_argument('--model_type', choices=['og', 'reimpl'], default='og')
    parser.add_argument('--variant', type=str, default='full',
                        choices=['full', 'no_vf', 'no_tf', 'no_vf_tf'])
    parser.add_argument('--dataset', dest='dataset_path', default='Dataset')
    parser.add_argument('--model', dest='model_path', default='Saved_Models')
    parser.add_argument('--max_len', type=int, default=70)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--heads', type=int, default=16)
    parser.add_argument('--output_dir', default='Outputs')
    parser.add_argument('--viz_groups', type=str, default=None,
                        help='Comma-separated viz groups: basic,embedding,attention,error,calibration,cartography,dynamics')
    parser.add_argument('--n_samples', type=int, default=5,
                        help='Number of samples for per-sample visualizations')
    parser.add_argument('--skip_expensive', action='store_true',
                        help='Skip computationally expensive visualizations')
    args = parser.parse_args()
    main(args)
