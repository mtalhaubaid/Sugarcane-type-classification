#!/usr/bin/env python3
"""
Step 5: Inference and mapping

Runs inference for one or more saved models (from Step 4) on one or more dates,
generates classification GeoTIFFs, and creates color overlays on RGB imagery.

Defaults:
- Uses all models from model_artifacts/model_registry.json
- Uses all dates from sentinel2_multitemporal/multitemporal_metadata.json

Outputs per model/date:
- classification_<date>_<model_safe>.tif (0=CPF_253, 1=SL_284)
- classification_<date>_<model_safe>_overlay.png (colorized overlay)
- Optional: prob_<date>_<model_safe>.tif (if predict_proba available)
- Optional: evaluation_<date>_<model_safe>.txt (if mask exists)
"""

import os
import json
import argparse
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import Affine


# -------------------- Utilities reused from training --------------------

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


def read_band_arrays(files: Dict[str, str]) -> Tuple[Dict[str, np.ndarray], Affine, str, int, int]:
    required = ['blue', 'green', 'red', 'nir', 'red_edge_1', 'red_edge_2', 'red_edge_3', 'nir_narrow', 'swir_1', 'swir_2']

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

    return bands, target_transform, target_crs, target_width, target_height


def build_feature_stack(files: Dict[str, str]) -> Tuple[np.ndarray, Affine, str, int, int, Dict[str, np.ndarray]]:
    bands, transform, crs, width, height = read_band_arrays(files)
    indices = compute_indices(bands)
    feature_stack = [
        bands['blue'], bands['green'], bands['red'], bands['nir'],
        bands['red_edge_1'], bands['red_edge_2'], bands['red_edge_3'],
        bands['nir_narrow'], bands['swir_1'], bands['swir_2'],
        indices['NDVI'], indices['EVI'], indices['NDRE'], indices['GNDVI'],
    ]
    stacked = np.stack(feature_stack, axis=-1).astype(np.float32)
    stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
    return stacked, transform, crs, width, height, bands


def save_geotiff(path: str, arr: np.ndarray, transform: Affine, crs: str, nodata: int = 255) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    height, width = arr.shape
    with rasterio.open(
        path, 'w', driver='GTiff', height=height, width=width, count=1,
        dtype=np.uint8, crs=crs, transform=transform, nodata=nodata
    ) as dst:
        dst.write(arr.astype(np.uint8), 1)


def make_rgb_from_bands(bands: Dict[str, np.ndarray]) -> np.ndarray:
    r = bands['red']
    g = bands['green']
    b = bands['blue']
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    # Simple percentile stretch per channel
    out = np.zeros_like(rgb, dtype=np.float32)
    for i in range(3):
        ch = rgb[..., i]
        p2, p98 = np.percentile(ch, 2), np.percentile(ch, 98)
        if p98 <= p2:
            p2, p98 = ch.min(), ch.max()
        out[..., i] = np.clip((ch - p2) / (p98 - p2 + 1e-6), 0, 1)
    return (out * 255).astype(np.uint8)


# def save_overlay_png(path: str, rgb: np.ndarray, classes: np.ndarray, alpha: float = 0.45) -> None:
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     overlay = rgb.astype(np.float32).copy()

#     # Colors: 0=CPF_253 (red), 1=SL_284 (green)
#     color_map = {
#         0: np.array([255, 0, 0], dtype=np.float32),
#         1: np.array([0, 200, 0], dtype=np.float32),
#     }

#     mask = classes >= 0  # valid pixels
#     for cls_id, color in color_map.items():
#         m = mask & (classes == cls_id)
#         if np.any(m):
#             overlay[m] = (1 - alpha) * overlay[m] + alpha * color

#     from PIL import Image
#     Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(path)



def save_overlay_png(path: str, rgb: np.ndarray, classes: np.ndarray, alpha: float = 0.45) -> None:
    import PIL
    from PIL import Image, ImageDraw, ImageFont

    os.makedirs(os.path.dirname(path), exist_ok=True)
    overlay = rgb.astype(np.float32).copy()

    # Colors: 0=CPF_253 (red), 1=SL_284 (green)
    color_map = {
        0: np.array([255, 0, 0], dtype=np.float32),
        1: np.array([0, 200, 0], dtype=np.float32),
    }

    mask = classes >= 0  # valid pixels
    for cls_id, color in color_map.items():
        m = mask & (classes == cls_id)
        if np.any(m):
            overlay[m] = (1 - alpha) * overlay[m] + alpha * color

    # Convert to PIL Image
    img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))

    # Draw legend box
    draw = ImageDraw.Draw(img)

    # Try to load a default font
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    # Legend position (bottom-left corner)
    legend_x, legend_y = 20, img.height - 80
    box_width, box_height = 180, 60

    # Background rectangle for legend
    draw.rectangle(
        [legend_x, legend_y, legend_x + box_width, legend_y + box_height],
        fill=(255, 255, 255, 200), outline=(0, 0, 0)
    )

    # Draw color boxes + text
    legend_items = [(0, "CPF-253"), (1, "SL-284")]
    for i, (cls_id, label) in enumerate(legend_items):
        color = tuple(color_map[cls_id].astype(int))
        y_offset = legend_y + 10 + i * 25
        # Color square
        draw.rectangle([legend_x + 10, y_offset, legend_x + 30, y_offset + 20], fill=color, outline=(0, 0, 0))
        # Text
        draw.text((legend_x + 40, y_offset), f"{cls_id} = {label}", fill=(0, 0, 0), font=font)

    # Save
    img.save(path)



def evaluate_against_mask(classes: np.ndarray, mask_path: str) -> Tuple[str, Dict[str, float]]:
    if not os.path.exists(mask_path):
        return "", {}
    with rasterio.open(mask_path) as ds:
        mask = ds.read(1)
    valid = mask > 0
    if not np.any(valid):
        return "", {}
    y_true = (mask[valid].astype(np.int64) - 1)
    y_pred = classes[valid].astype(np.int64)
    from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['CPF_253', 'SL_284'], digits=4)
    text = []
    text.append(f"Accuracy: {acc:.4f}")
    text.append(f"F1 (weighted): {f1:.4f}")
    text.append("Confusion matrix:")
    text.append(str(cm))
    text.append("")
    text.append(report)
    return "\n".join(text), {'accuracy': float(acc), 'f1_weighted': float(f1)}


def load_models_from_registry(registry_path: str, models_filter: List[str] = None) -> Dict[str, object]:
    with open(registry_path, 'r') as f:
        registry = json.load(f)
    try:
        import joblib
        use_joblib = True
    except Exception:
        import pickle
        use_joblib = False

    loaded = {}
    for model_name, meta in registry['models'].items():
        if models_filter and model_name not in models_filter:
            continue
        model_file = meta['file']
        if use_joblib and model_file.endswith('.joblib'):
            loaded[model_name] = joblib.load(model_file)
        else:
            import pickle
            with open(model_file, 'rb') as f:
                loaded[model_name] = pickle.load(f)
    return loaded


def main():
    parser = argparse.ArgumentParser(description='Step 5: Inference and mapping for sugarcane classification')
    parser.add_argument('--models', nargs='*', default=None, help='Model names to run (default: all from registry)')
    parser.add_argument('--dates', nargs='*', default=None, help='Dates to run (e.g., 20240703 20240713). Default: all')
    parser.add_argument('--out_dir', default='model_artifacts', help='Output directory')
    args = parser.parse_args()

    registry_path = os.path.join('model_artifacts', 'model_registry.json')
    metadata_path = os.path.join('sentinel2_multitemporal', 'multitemporal_metadata.json')
    masks_root = 'training_masks'

    if not os.path.exists(registry_path):
        raise FileNotFoundError('model_artifacts/model_registry.json not found. Run Step 4 first.')
    if not os.path.exists(metadata_path):
        raise FileNotFoundError('sentinel2_multitemporal/multitemporal_metadata.json not found. Run Step 2 first.')

    with open(metadata_path, 'r') as f:
        meta = json.load(f)
    all_dates = meta.get('dates', [])
    date_to_files = {d: meta['individual_images'][str(d)]['files'] for d in all_dates}

    run_dates = args.dates if args.dates else all_dates
    models = load_models_from_registry(registry_path, args.models)
    if not models:
        raise RuntimeError('No models loaded. Check names or run Step 4.')

    os.makedirs(args.out_dir, exist_ok=True)

    for model_name, model in models.items():
        safe_model = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        for d in run_dates:
            print(f"🔮 Inference: model={model_name}, date={d}")
            files = date_to_files[str(d)]
            stack, transform, crs, width, height, bands = build_feature_stack(files)
            X = stack.reshape(-1, stack.shape[-1])
            # Predict
            y_pred = model.predict(X)
            classes = y_pred.reshape(height, width).astype(np.uint8)

            # Save classification GeoTIFF
            tif_path = os.path.join(args.out_dir, f"classification_{d}_{safe_model}.tif")
            save_geotiff(tif_path, classes, transform, crs)

            # Save probability map if available
            try:
                proba = model.predict_proba(X)[:, 1].reshape(height, width).astype(np.float32)
                prob_path = os.path.join(args.out_dir, f"prob_{d}_{safe_model}.tif")
                # Save as Float32 GeoTIFF
                with rasterio.open(
                    prob_path, 'w', driver='GTiff', height=height, width=width, count=1,
                    dtype=np.float32, crs=crs, transform=transform
                ) as dst:
                    dst.write(proba, 1)
            except Exception:
                pass

            # Overlay PNG
            rgb = make_rgb_from_bands(bands)
            overlay_path = os.path.join(args.out_dir, f"classification_{d}_{safe_model}_overlay.png")
            save_overlay_png(overlay_path, rgb, classes)

            # Optional evaluation vs mask (if available for this date)
            mask_path = os.path.join(masks_root, f"date_{d}", 'mask_combined.tif')
            if not os.path.exists(mask_path):
                alt = os.path.join(masks_root, str(d), 'mask_combined.tif')
                mask_path = alt if os.path.exists(alt) else mask_path
            if os.path.exists(mask_path):
                report_txt, metrics = evaluate_against_mask(classes, mask_path)
                if report_txt:
                    eval_path = os.path.join(args.out_dir, f"evaluation_{d}_{safe_model}.txt")
                    with open(eval_path, 'w') as f:
                        f.write(report_txt)
            print(f"   ✅ Saved: {tif_path} and overlay {overlay_path}")

    print("\n🎉 Inference complete. Outputs saved to:", args.out_dir)


if __name__ == '__main__':
    main()


