"""
Downstream classifiers replacing the NN head.
Supports: SVM, Random Forest, Logistic Regression, XGBoost, KNN, Gradient Boosting.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
    recall_score, classification_report)
from imblearn.metrics import macro_averaged_mean_absolute_error

CLASS_NAMES = ['NoAg', 'GAg', 'PAg', 'RAg', 'Oth']

CLASSIFIER_CONFIGS = {
    'svm': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('clf', SVC(probability=True, kernel='rbf', C=1.0))
    ]),
    'rf': lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    'lr': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, multi_class='multinomial',
                                    random_state=42))
    ]),
    'knn': lambda: Pipeline([
        ('scaler', StandardScaler()),
        ('clf', KNeighborsClassifier(n_neighbors=5))
    ]),
    'gb': lambda: GradientBoostingClassifier(n_estimators=200, random_state=42),
}

# Conditionally add XGBoost
try:
    from xgboost import XGBClassifier
    CLASSIFIER_CONFIGS['xgboost'] = lambda: XGBClassifier(
        n_estimators=200, use_label_encoder=False,
        eval_metric='mlogloss', random_state=42)
except ImportError:
    pass


def get_classifier(name):
    """Get a classifier instance by name."""
    if name not in CLASSIFIER_CONFIGS:
        raise ValueError(f"Unknown classifier: {name}. "
                        f"Available: {list(CLASSIFIER_CONFIGS.keys())}")
    return CLASSIFIER_CONFIGS[name]()


def train_classifier(clf, X_train, y_train):
    """Fit a classifier."""
    clf.fit(X_train, y_train)
    return clf


def evaluate_classifier(clf, X_test, y_test):
    """Evaluate a classifier and return metrics dict, predictions, probabilities."""
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test) if hasattr(clf, 'predict_proba') else None

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'weighted_f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'macro_f1': f1_score(y_test, y_pred, average='macro', zero_division=0),
        'weighted_precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'weighted_recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'mmae': macro_averaged_mean_absolute_error(y_test, y_pred),
    }
    return metrics, y_pred, y_prob


def run_all_classifiers(X_train, y_train, X_test, y_test):
    """Train and evaluate all available classifiers. Returns DataFrame."""
    results = []
    for name in CLASSIFIER_CONFIGS:
        print(f"  Training {name}...")
        clf = get_classifier(name)
        clf = train_classifier(clf, X_train, y_train)
        metrics, y_pred, _ = evaluate_classifier(clf, X_test, y_test)
        metrics['classifier'] = name
        results.append(metrics)
        print(f"    Accuracy: {metrics['accuracy']:.4f}, "
              f"WF1: {metrics['weighted_f1']:.4f}, "
              f"MMAE: {metrics['mmae']:.4f}")

    df = pd.DataFrame(results)
    df = df.set_index('classifier')
    return df


def plot_classifier_comparison(results_df, output_path):
    """Grouped bar chart comparing all classifiers."""
    metrics_to_plot = ['accuracy', 'weighted_f1', 'macro_f1']
    fig, ax = plt.subplots(figsize=(12, 6))
    results_df[metrics_to_plot].plot(kind='bar', ax=ax, width=0.8)
    ax.set_ylabel('Score')
    ax.set_title('Downstream Classifier Comparison on MAF Features')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=7, rotation=90, padding=3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
