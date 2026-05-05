"""
Entry point for paper reimplementation.

Usage:
    python Scripts/reimpl/main_reimpl.py --variant full
    python Scripts/reimpl/main_reimpl.py --run_all_variants
    python Scripts/reimpl/main_reimpl.py --variant full --freeze_clip
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse
import time
import pandas as pd
from reimpl import dataset_reimpl as d
from reimpl import evaluation_reimpl as e
import metrics as met


def main(args):
    start_time = time.time()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.abspath(os.path.join(script_dir, "../.."))
    dataset_base_path = os.path.join(root_dir, args.dataset_path)
    excel_path = os.path.join(dataset_base_path, '')
    memes_path = os.path.join(dataset_base_path, 'Img')
    saved_models_dir = os.path.join(root_dir, args.model_path)
    os.makedirs(saved_models_dir, exist_ok=True)

    output_dir = os.path.join(root_dir, args.output_dir)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)

    train_loader, val_loader, test_loader = d.load_dataset(
        excel_path, memes_path, args.maximum_length, args.batch)

    variants = ['full', 'no_vf', 'no_tf', 'no_vf_tf'] if args.run_all_variants else [args.variant]

    all_results = {}
    for variant in variants:
        print(f"\n{'#'*60}")
        print(f"  Running reimpl variant: {variant}")
        print(f"{'#'*60}")

        variant_start = time.time()
        actual, pred, probs, history = e.pipeline(
            train_loader, val_loader, test_loader,
            saved_models_dir, args.n_heads, args.epochs, args.lr_rate,
            variant=variant, finetune_clip=not args.freeze_clip)

        metrics = met.print_all_metrics(actual, pred, variant=f'reimpl_{variant}')
        met.save_confusion_matrix(actual, pred, output_dir, f'reimpl_{variant}')
        met.save_metrics_to_csv(metrics, output_dir, f'reimpl_{variant}')
        all_results[variant] = metrics
        print(f"Variant {variant} done in {time.time()-variant_start:.2f}s")

    if len(variants) > 1:
        print(f"\n{'='*60}")
        print("Reimplementation Variant Comparision Table")
        print(f"{'='*60}")
        rows = []
        for v in variants:
            m_dict = all_results[v]
            rows.append({
                'Variant': v,
                'Acc': f"{m_dict['accuracy']:.4f}",
                'WF1': f"{m_dict['weighted_f1']:.4f}",
                'MMAE': f"{m_dict['mmae']:.4f}",
            })
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        df.to_csv(os.path.join(output_dir, 'logs', 'reimpl_variant_comparison.csv'), index=False)

    print(f"\nTotal time: {time.time()-start_time:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MAF Reimplementation (Paper-Faithful)')
    parser.add_argument('--dataset', dest='dataset_path', type=str, default='Dataset')
    parser.add_argument('--max_len', dest='maximum_length', type=int, default=70)
    parser.add_argument('--batch_size', dest='batch', type=int, default=4)
    parser.add_argument('--model', dest='model_path', type=str, default='Saved_Models')
    parser.add_argument('--heads', dest='n_heads', type=int, default=16)
    parser.add_argument('--n_iter', dest='epochs', type=int, default=20)
    parser.add_argument('--lrate', dest='lr_rate', type=float, default=5e-5)
    parser.add_argument('--variant', type=str, default='full',
                        choices=['full', 'no_vf', 'no_tf', 'no_vf_tf'])
    parser.add_argument('--run_all_variants', action='store_true')
    parser.add_argument('--freeze_clip', action='store_true',
                        help='Freeze CLIP (default: fine-tune as paper describes)')
    parser.add_argument('--output_dir', type=str, default='Outputs')
    args = parser.parse_args()
    main(args)
