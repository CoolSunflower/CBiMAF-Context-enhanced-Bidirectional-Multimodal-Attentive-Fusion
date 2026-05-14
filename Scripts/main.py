import os
from glob import glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import re,nltk,json
from bs4 import BeautifulSoup
### ML Librarires--------------------
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import confusion_matrix,classification_report
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.metrics import average_precision_score,roc_auc_score, roc_curve, precision_recall_curve
from imblearn.metrics import macro_averaged_mean_absolute_error
###-------------------------------------------
np.random.seed(42)
import random
import warnings
warnings.filterwarnings('ignore')

import sys
import argparse
import time
import dataset as d
import models as m
import evaluation as e
import metrics as met


'''Evaluation Parameters'''

def print_metrices(true, pred, probs=None, output_dir=None, variant='full'):
    """Enhanced metrics printing with optional saving."""
    metrics = met.print_all_metrics(true, pred, variant=variant)
    if output_dir:
        met.save_confusion_matrix(true, pred, output_dir, variant)
        met.save_metrics_to_csv(metrics, output_dir, variant)
    return metrics


def main(args):
    start_time = time.time()
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Assuming the root directory is one levels up from where the script is located
    root_dir = os.path.abspath(os.path.join(script_dir, ".."))
    # Construct the path to the dataset folder relative to the script directory
    dataset_base_path = os.path.join(root_dir, args.dataset_path)
    # Construct the full path by appending the 'Files' folder and the Excel file
    excel_path = os.path.join(dataset_base_path, '')
    memes_path = os.path.join(dataset_base_path, 'Img')
    # create a path model saving
    saved_models_dir = os.path.join(root_dir, args.model_path)
    # Create the folder if it doesn't already exist
    os.makedirs(saved_models_dir, exist_ok=True)

    output_dir = os.path.join(root_dir, args.output_dir)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)

    ## Load the Processed Data Splits
    train_loader, valid_loader, test_loader = d.load_dataset(
        excel_path, memes_path, args.maximum_length, args.batch)

    # Determine which variants to run
    variants = ['full', 'no_vf', 'no_tf', 'no_vf_tf'] if args.run_all_variants else [args.variant]

    all_results = {}
    for variant in variants:
        print(f"\n{'#'*60}")
        print(f"  Running variant: {variant}")
        print(f"{'#'*60}")

        variant_start = time.time()
        actual, pred, probs, history = e.pipline(
            train_loader, valid_loader, test_loader,
            saved_models_dir, args.n_heads, args.epochs,
            args.lr_rate, variant=variant)

        metrics = print_metrices(actual, pred, probs, output_dir, variant)
        all_results[variant] = {
            'metrics': metrics, 'actual': actual, 'pred': pred,
            'probs': probs, 'history': history
        }
        print(f"Variant {variant} done in {time.time()-variant_start:.2f}s")

    # If all variants were run, print comparison table
    if len(variants) > 1:
        print(f"\n{'='*60}")
        print("Variant Comparison Table")
        print(f"{'='*60}")
        rows = []
        for v in variants:
            m_dict = all_results[v]['metrics']
            rows.append({
                'Variant': v,
                'Acc': f"{m_dict['accuracy']:.4f}",
                'WF1': f"{m_dict['weighted_f1']:.4f}",
                'MMAE': f"{m_dict['mmae']:.4f}",
            })
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        df.to_csv(os.path.join(output_dir, 'logs', 'variant_comparison.csv'), index=False)

    end_time = time.time()
    print(f"\nTotal time: {end_time-start_time:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='MAF: Multimodal Attentive Fusion for Meme Aggression Detection')

    parser.add_argument('--dataset', dest='dataset_path', type=str, default='Dataset',
                        help='the directory of the dataset folder')
    parser.add_argument('--max_len', dest='maximum_length', type=int, default=70,
                        help='the maximum text length - default 70')
    parser.add_argument('--batch_size', dest='batch', type=int, default=4,
                        help='Batch Size - default 4')
    parser.add_argument('--model', dest='model_path', type=str, default='Saved_Models',
                        help='the directory of the saved model folder')
    parser.add_argument('--heads', dest='n_heads', type=int, default=16,
                        help='number of heads - default 16')
    parser.add_argument('--n_iter', dest='epochs', type=int, default=20,
                        help='Number of Epochs - default 20')
    parser.add_argument('--lrate', dest='lr_rate', type=float, default=5e-5,
                        help='Learning rate - default 5e-5')
    parser.add_argument('--variant', type=str, default='full',
                        choices=['full', 'no_vf', 'no_tf', 'no_vf_tf'],
                        help='MAF variant for ablation study')
    parser.add_argument('--run_all_variants', action='store_true',
                        help='Train and evaluate all 4 ablation variants')
    parser.add_argument('--output_dir', type=str, default='Outputs_Full_Phase2',
                        help='Directory for output files (figures, logs)')

    args = parser.parse_args()
    main(args)