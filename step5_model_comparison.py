#!/usr/bin/env python3
"""
Step 5: Train and compare multiple models with rich visualizations

What this script does:
- Builds the dataset from your multi-temporal Sentinel-2 bands and masks (Steps 2–3)
- Trains 5 models: RandomForest, SVM (RBF), SVM (Linear), LogisticRegression, GradientBoosting
- Evaluates on a hold-out test set (accuracy, precision, recall, F1)
- Plots and saves:
  * Metric comparison bar chart
  * Confusion matrices for all models
  * ROC curves for all models
  * Validation curves (RF n_estimators, SVM C)
  * Learning curve for the best model

Outputs are saved under model_artifacts/
"""

import os
import json
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import rasterio
from rasterio.warp import reproject, Resampling

from sklearn.model_selection import train_test_split, validation_curve, learning_curve
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.utils import class_weight


# -------------------- Data utilities (reuse Step 4 logic) --------------------

def compute_indices(bands: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    nir = bands['nir']
    red = bands['red']
    blue = bands['blue']
    green = bands['green']
    red_edge_1 = bands['red_edge_1']

    ndvi = (nir.astype(np.float32) - red.astype(np.float32)) / (
        (nir.astype(np.float32) + red.astype(np.float32)) + 1e-6
    )

    evi = 2.5 * (
        (nir.astype(np.float32) - red.astype(np.float32))
        / (nir.astype(np.float32) + 6.0 * red.astype(np.float32) - 7.5 * blue.astype(np.float32) + 1.0)
    )

    ndre = (nir.astype(np.float32) - red_edge_1.astype(np.float32)) / (
        (nir.astype(np.float32) + red_edge_1.astype(np.float32)) + 1e-6
    )

    gndvi = (nir.astype(np.float32) - green.astype(np.float32)) / (
        (nir.astype(np.float32) + green.astype(np.float32)) + 1e-6
    )

    for arr in (ndvi, evi, ndre, gndvi):
        arr[~np.isfinite(arr)] = 0.0

    return {'NDVI': ndvi, 'EVI': evi, 'NDRE': ndre, 'GNDVI': gndvi}


def read_band_arrays(files: Dict[str, str]) -> Dict[str, np.ndarray]:
    required = ['blue', 'green', 'red', 'nir', 'red_edge_1', 'red_edge_2', 'red_edge_3', 'nir_narrow', 'swir_1', 'swir_2']

    # Reference grid from red (10 m)
    red_path = files.get('red')
    if red_path is None or not os.path.exists(red_path):
        raise FileNotFoundError(f"Missing reference red band: {red_path}")
    with rasterio.open(red_path) as ref:
        target_transform = ref.transform
        target_crs = ref.crs
        target_width = ref.width
        target_height = ref.height

    bands: Dict[str, np.ndarray] = {}
    for key in required:
        path = files.get(key)
        if path is None or not os.path.exists(path):
            raise FileNotFoundError(f"Missing band file for '{key}': {path}")
        with rasterio.open(path) as src:
            same_grid = (
                src.width == target_width and src.height == target_height and src.crs == target_crs and src.transform == target_transform
            )
            if same_grid:
                arr = src.read(1).astype(np.float32)
            else:
                arr = np.zeros((target_height, target_width), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=target_transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )
            bands[key] = arr
    return bands


def extract_samples_for_date(date_name: str, files: Dict[str, str], masks_root: str) -> Tuple[np.ndarray, np.ndarray]:
    bands = read_band_arrays(files)
    mask_path = os.path.join(masks_root, f"date_{date_name}", "mask_combined.tif")
    if not os.path.exists(mask_path):
        mask_path_alt = os.path.join(masks_root, date_name, "mask_combined.tif")
        mask_path = mask_path if os.path.exists(mask_path) else mask_path_alt
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask not found for date {date_name}: {mask_path}")

    with rasterio.open(mask_path) as ds:
        mask = ds.read(1)

    valid = mask > 0
    if not np.any(valid):
        return np.empty((0, 1), dtype=np.float32), np.empty((0,), dtype=np.int64)

    indices = compute_indices(bands)
    feature_stack = [
        bands['blue'], bands['green'], bands['red'], bands['nir'],
        bands['red_edge_1'], bands['red_edge_2'], bands['red_edge_3'],
        bands['nir_narrow'], bands['swir_1'], bands['swir_2'],
        indices['NDVI'], indices['EVI'], indices['NDRE'], indices['GNDVI'],
    ]
    stacked = np.stack(feature_stack, axis=-1)
    X = stacked[valid].astype(np.float32)
    y = (mask[valid].astype(np.int64) - 1)
    return X, y


def build_dataset(metadata_path: str, masks_root: str) -> Tuple[np.ndarray, np.ndarray]:
    with open(metadata_path, 'r') as f:
        meta = json.load(f)
    dates: List[str] = meta.get('dates', [])
    individual = meta.get('individual_images', {})

    all_X: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    print("🗓️ Collecting samples across dates:")
    for d in dates:
        files = individual[str(d)]['files']
        X_d, y_d = extract_samples_for_date(d, files, masks_root)
        print(f"  - date_{d}: {X_d.shape[0]} samples")
        if X_d.shape[0] > 0:
            all_X.append(X_d)
            all_y.append(y_d)

    if not all_X:
        raise RuntimeError("No training samples found. Check masks and metadata.")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, y


# ------------------------------ Modeling -------------------------------------

def train_models(X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, object]:
    cls_weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    weight_map = {cls: w for cls, w in zip(np.unique(y_train), cls_weights)}

    models = {
        'Random Forest': RandomForestClassifier(n_estimators=400, max_features='sqrt', n_jobs=-1, random_state=42, class_weight=weight_map),
        'SVM (RBF)': SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42),
        'SVM (Linear)': SVC(kernel='linear', C=1.0, probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    }

    trained = {}
    for name, model in models.items():
        print(f"🔄 Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


def evaluate_models(models: Dict[str, object], X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    results = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        # Probabilities for ROC
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            # Fallback for models without predict_proba
            if hasattr(model, 'decision_function'):
                dec = model.decision_function(X_test)
                # Min-max scale to [0,1]
                dec = (dec - dec.min()) / (dec.max() - dec.min() + 1e-6)
                y_proba = dec
            else:
                y_proba = None

        if y_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label=1)
            roc_auc = auc(fpr, tpr)
        else:
            fpr, tpr, roc_auc = None, None, None

        results[name] = {
            'accuracy': float(acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr,
            'roc_auc': float(roc_auc) if roc_auc is not None else None,
        }
        print(f"✅ {name}: acc={acc:.4f}, f1={f1:.4f}")
    return results


# ------------------------------ Visualization --------------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_metric_bars(results: Dict, out_dir: str) -> None:
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    names = list(results.keys())
    values = {m: [results[n][m] for n in names] for m in metrics}

    plt.figure(figsize=(10, 6))
    x = np.arange(len(names))
    width = 0.2
    for i, m in enumerate(metrics):
        plt.bar(x + i * width - width*1.5, values[m], width=width, label=m)
    plt.xticks(x, names, rotation=20)
    plt.ylim(0, 1)
    plt.title('Model metric comparison')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'metrics_comparison.png'), dpi=200)
    plt.close()


def plot_confusion_matrices(results: Dict, class_names: List[str], out_dir: str) -> None:
    n = len(results)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = np.atleast_2d(axes)
    for ax in axes.flatten():
        ax.axis('off')

    for idx, (name, res) in enumerate(results.items()):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        cm = res['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
        ax.set_title(name)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrices.png'), dpi=200)
    plt.close()


def plot_roc_curves(results: Dict, out_dir: str) -> None:
    plt.figure(figsize=(7, 6))
    for name, res in results.items():
        if res['fpr'] is not None and res['tpr'] is not None:
            label = f"{name} (AUC={res['roc_auc']:.3f})" if res['roc_auc'] is not None else name
            plt.plot(res['fpr'], res['tpr'], label=label)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.6)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC curves (positive class: SL_284)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'roc_curves.png'), dpi=200)
    plt.close()


def plot_validation_curves(X: np.ndarray, y: np.ndarray, out_dir: str) -> None:
    # RF: n_estimators
    rf = RandomForestClassifier(max_features='sqrt', n_jobs=-1, random_state=42)
    param_range = [100, 200, 400, 600]
    train_scores, test_scores = validation_curve(
        rf, X, y, param_name='n_estimators', param_range=param_range, cv=3, scoring='f1_weighted', n_jobs=-1
    )
    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)
    plt.figure(figsize=(7, 5))
    plt.plot(param_range, train_mean, 'o-', label='Train')
    plt.plot(param_range, test_mean, 'o-', label='CV')
    plt.xlabel('RandomForest n_estimators')
    plt.ylabel('F1 (weighted)')
    plt.title('Validation curve - RandomForest')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'validation_rf_n_estimators.png'), dpi=200)
    plt.close()

    # SVM (RBF): C
    svm = SVC(kernel='rbf', gamma='scale', probability=True, random_state=42)
    c_range = [0.1, 1, 10, 100]
    train_scores, test_scores = validation_curve(
        svm, X, y, param_name='C', param_range=c_range, cv=3, scoring='f1_weighted', n_jobs=-1
    )
    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)
    plt.figure(figsize=(7, 5))
    plt.semilogx(c_range, train_mean, 'o-', label='Train')
    plt.semilogx(c_range, test_mean, 'o-', label='CV')
    plt.xlabel('SVM (RBF) C')
    plt.ylabel('F1 (weighted)')
    plt.title('Validation curve - SVM (RBF)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'validation_svm_C.png'), dpi=200)
    plt.close()


def plot_learning_curve_for_best(model_name: str, model, X: np.ndarray, y: np.ndarray, out_dir: str) -> None:
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=3, scoring='f1_weighted', n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5), shuffle=True, random_state=42
    )
    train_mean = train_scores.mean(axis=1)
    test_mean = test_scores.mean(axis=1)
    plt.figure(figsize=(7, 5))
    plt.plot(train_sizes, train_mean, 'o-', label='Train')
    plt.plot(train_sizes, test_mean, 'o-', label='CV')
    plt.xlabel('Training samples')
    plt.ylabel('F1 (weighted)')
    plt.title(f'Learning curve - {model_name}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'learning_curve_best.png'), dpi=200)
    plt.close()


def main():
    print("Step 5: Multi-model comparison and visualizations")
    print("=" * 60)

    metadata_path = os.path.join('sentinel2_multitemporal', 'multitemporal_metadata.json')
    masks_root = 'training_masks'
    out_dir = 'model_artifacts'
    ensure_dir(out_dir)

    # Build dataset (same as Step 4)
    X, y = build_dataset(metadata_path, masks_root)
    print(f"✅ Dataset ready: {X.shape[0]} samples, {X.shape[1]} features")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Train 5 models
    models = train_models(X_train, y_train)

    # Evaluate
    results = evaluate_models(models, X_test, y_test)

    # Save numeric summary
    with open(os.path.join(out_dir, 'model_comparison_metrics.json'), 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x)

    # Visualizations
    class_names = ['CPF_253', 'SL_284']
    plot_metric_bars(results, out_dir)
    plot_confusion_matrices(results, class_names, out_dir)
    plot_roc_curves(results, out_dir)
    plot_validation_curves(X_train, y_train, out_dir)

    # Pick best model by F1
    best_name = max(results.keys(), key=lambda n: results[n]['f1'])
    best_model = models[best_name]
    plot_learning_curve_for_best(best_name, best_model, X, y, out_dir)

    print("\n📁 Saved figures:")
    print(f" - {os.path.join(out_dir, 'metrics_comparison.png')}")
    print(f" - {os.path.join(out_dir, 'confusion_matrices.png')}")
    print(f" - {os.path.join(out_dir, 'roc_curves.png')}")
    print(f" - {os.path.join(out_dir, 'validation_rf_n_estimators.png')}")
    print(f" - {os.path.join(out_dir, 'validation_svm_C.png')}")
    print(f" - {os.path.join(out_dir, 'learning_curve_best.png')} (best: {best_name})")
    print("\n🎉 Step 5 complete: comparison charts available in model_artifacts/.")


if __name__ == '__main__':
    main()


