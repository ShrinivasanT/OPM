"""
Inference + end-to-end evaluation for the MARIDA marine-debris detector.

Two backends:
  rf  (default) - feature-based RandomForest (models/debris_detector/), meets the
                  >75% per-image accuracy target.
  cnn           - from-scratch CNN (models/debris_classifier/), kept for reference.

Usage:
  # Classify a single GeoTIFF patch:
  python inference.py --image data/MARIDA/patches/S2_1-12-19_48MYU/S2_1-12-19_48MYU_0.tif

  # End-to-end evaluation on a whole split (per-image accuracy + P/R/F1 + confusion):
  python inference.py --evaluate test
  python inference.py --evaluate test --model cnn
"""

import argparse
import json
from pathlib import Path

import numpy as np

from config import MARIDA_DIR, MODELS_DIR
from datasets.marida import (
    load_marida_image,
    add_spectral_indices,
    patch_features,
    MARIDAClassificationLoader,
)

RF_DIR = MODELS_DIR / "debris_detector"
CNN_DIR = MODELS_DIR / "debris_classifier"


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class RFDetector:
    """Feature-based RandomForest detector (the >75% model)."""

    backend = "rf"

    def __init__(self, model_dir: Path = RF_DIR):
        import joblib
        bundle = joblib.load(Path(model_dir) / "model.joblib")
        # Soft-voting ensemble (falls back to a single "model" key for old bundles).
        self.models = bundle.get("models") or [bundle["model"]]
        self.img_size = bundle["img_size"]
        self.with_indices = bundle["with_indices"]
        self.threshold = bundle["threshold"]

    def predict_array(self, X):
        F = patch_features(X)
        return np.mean([m.predict_proba(F)[:, 1] for m in self.models], axis=0)

    def _load_one(self, tif_path):
        import tensorflow as tf
        img = load_marida_image(Path(tif_path))
        if self.with_indices:
            img = add_spectral_indices(img)
        if img.shape[:2] != (self.img_size, self.img_size):
            img = tf.image.resize(img, (self.img_size, self.img_size), method="bilinear").numpy()
        return img


class CNNDetector:
    """From-scratch CNN classifier (reference baseline)."""

    backend = "cnn"

    def __init__(self, model_dir: Path = CNN_DIR):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(Path(model_dir) / "best_model.keras", compile=False)
        st = np.load(Path(model_dir) / "norm_stats.npz")
        self.mean, self.std = st["mean"], st["std"]
        meta = json.loads((Path(model_dir) / "metadata.json").read_text())
        self.img_size = meta["img_size"]
        self.num_bands = meta["num_bands"]
        self.with_indices = self.num_bands > 10
        self.threshold = meta["threshold"]

    def predict_array(self, X):
        return self.model.predict(((X - self.mean) / self.std).astype(np.float32), verbose=0).ravel()

    def _load_one(self, tif_path):
        import tensorflow as tf
        img = load_marida_image(Path(tif_path))
        if self.with_indices:
            img = add_spectral_indices(img)
        if img.shape[:2] != (self.img_size, self.img_size):
            img = tf.image.resize(img, (self.img_size, self.img_size), method="bilinear").numpy()
        return img


def get_detector(name: str):
    return RFDetector() if name == "rf" else CNNDetector()


# --------------------------------------------------------------------------- #
# Single-image + split evaluation
# --------------------------------------------------------------------------- #
def predict_image(det, tif_path: str) -> dict:
    img = det._load_one(tif_path)
    prob = float(det.predict_array(img[None, ...])[0])
    return {
        "image": str(tif_path),
        "backend": det.backend,
        "probability": round(prob, 4),
        "threshold": round(det.threshold, 3),
        "prediction": "DEBRIS" if prob >= det.threshold else "NO_DEBRIS",
    }


def _metrics(y, prob, t):
    pred = (prob >= t).astype(int); y = y.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(len(y), 1)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)


def evaluate(split: str, model: str = "rf"):
    det = get_detector(model)
    loader = MARIDAClassificationLoader(
        data_dir=MARIDA_DIR, target_size=(det.img_size, det.img_size),
        with_indices=det.with_indices,
    )
    X, y = loader.load_dataset(split)
    prob = det.predict_array(X)
    m = _metrics(y, prob, det.threshold)
    baseline = max(y.mean(), 1 - y.mean())
    print("=" * 60)
    print(f"END-TO-END EVALUATION  backend={det.backend}  split='{split}'  n={len(y)}")
    print("=" * 60)
    print(f"Threshold              : {det.threshold:.2f}")
    print(f"Majority baseline acc  : {baseline:.3f}")
    print(f"Accuracy               : {m['accuracy']:.3f}  "
          f"({'PASS' if m['accuracy'] > 0.75 else 'FAIL'} vs 75% target)")
    print(f"Precision / Recall / F1: {m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f}")
    print("Confusion matrix:")
    print("                 pred:NO_DEBRIS  pred:DEBRIS")
    print(f"  true:NO_DEBRIS      {m['tn']:>6}        {m['fp']:>6}")
    print(f"  true:DEBRIS         {m['fn']:>6}        {m['tp']:>6}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, help="Path to a GeoTIFF patch to classify")
    ap.add_argument("--evaluate", type=str, choices=["train", "val", "test"],
                    help="Run end-to-end evaluation on a split")
    ap.add_argument("--model", choices=["rf", "cnn"], default="rf",
                    help="Backend: rf (>75% target model, default) or cnn (reference)")
    args = ap.parse_args()
    if not args.image and not args.evaluate:
        ap.error("Provide --image <tif> or --evaluate <split>")
    if args.image:
        print(json.dumps(predict_image(get_detector(args.model), args.image), indent=2))
    if args.evaluate:
        evaluate(args.evaluate, args.model)


if __name__ == "__main__":
    main()
