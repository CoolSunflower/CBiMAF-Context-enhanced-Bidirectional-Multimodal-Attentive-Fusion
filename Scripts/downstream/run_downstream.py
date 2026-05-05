"""
Entry point for downstream classifier experimentation.

Usage:
    # Run all classifiers on OG MAF fused features
    python Scripts/downstream/run_downstream.py --model_type og --variant full --run_all

    # Run specific classifier
    python Scripts/downstream/run_downstream.py --model_type og --variant full --classifier svm

    # Use precomputed features
    python Scripts/downstream/run_downstream.py --features_path Outputs/features/features_og_full.npz --run_all
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import argparse
import numpy as np
import torch
from downstream.feature_extractor import (extract_features,
    load_model_for_extraction, save_features, load_features)
from downstream.classifiers import (run_all_classifiers, get_classifier,
    train_classifier, evaluate_classifier, plot_classifier_comparison)


def main(args):
    root_dir = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../.."))
    output_dir = os.path.join(root_dir, args.output_dir)
    os.makedirs(os.path.join(output_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'features'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'logs'), exist_ok=True)

    features_path = args.features_path
    if features_path and os.path.exists(features_path):
        print(f"Loading precomputed features from {features_path}")
        features = load_features(features_path)
        X_train = features['X_train']
        y_train = features['y_train']
        X_test = features['X_test']
        y_test = features['y_test']
    else:
        print(f"Extracting features from {args.model_type} model (variant={args.variant})...")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Load dataset
        dataset_path = os.path.join(root_dir, 'Dataset')
        memes_path = os.path.join(dataset_path, 'Img')

        if args.model_type == 'og':
            import dataset as d
        else:
            from reimpl import dataset_reimpl as d

        train_loader, val_loader, test_loader = d.load_dataset(
            dataset_path, memes_path, args.max_len, args.batch_size)

        # Load model
        model = load_model_for_extraction(
            os.path.join(root_dir, 'Saved_Models'),
            args.variant, args.model_type, device)

        print("Extracting train features...")
        train_features = extract_features(model, train_loader, device)
        print("Extracting test features...")
        test_features = extract_features(model, test_loader, device)

        X_train = train_features['fused']
        y_train = train_features['labels']
        X_test = test_features['fused']
        y_test = test_features['labels']

        # Save for reuse
        feat_path = os.path.join(output_dir, 'features',
            f'features_{args.model_type}_{args.variant}.npz')
        save_features({
            'X_train': X_train, 'y_train': y_train,
            'X_test': X_test, 'y_test': y_test
        }, feat_path)

    print(f"Train features shape: {X_train.shape}")
    print(f"Test features shape: {X_test.shape}")

    if args.run_all:
        print("\n=== Running All Downstream Classifiers ===")
        results_df = run_all_classifiers(X_train, y_train, X_test, y_test)
        print(f"\n{'='*60}")
        print("DOWNSTREAM CLASSIFIER COMPARISON")
        print(f"{'='*60}")
        print(results_df.to_string())

        # Save results
        csv_path = os.path.join(output_dir, 'logs',
            f'downstream_comparison_{args.model_type}_{args.variant}.csv')
        results_df.to_csv(csv_path)
        print(f"\nResults saved to {csv_path}")

        plot_path = os.path.join(output_dir, 'figures',
            f'downstream_comparison_{args.model_type}_{args.variant}.png')
        plot_classifier_comparison(results_df, plot_path)
        print(f"Plot saved to {plot_path}")
    else:
        print(f"\n=== Running {args.classifier} Classifier ===")
        clf = get_classifier(args.classifier)
        clf = train_classifier(clf, X_train, y_train)
        metrics, y_pred, y_prob = evaluate_classifier(clf, X_test, y_test)
        print(f"\n{args.classifier} Results:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Downstream Classifier Experimentation')
    parser.add_argument('--model_type', choices=['og', 'reimpl'], default='og')
    parser.add_argument('--variant', default='full',
                        choices=['full', 'no_vf', 'no_tf', 'no_vf_tf'])
    parser.add_argument('--classifier', default='svm',
                        choices=['svm', 'rf', 'lr', 'xgboost', 'knn', 'gb'])
    parser.add_argument('--run_all', action='store_true',
                        help='Run all available classifiers')
    parser.add_argument('--features_path', default=None,
                        help='Path to precomputed features NPZ file')
    parser.add_argument('--max_len', type=int, default=70)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--output_dir', default='Outputs')
    args = parser.parse_args()
    main(args)
