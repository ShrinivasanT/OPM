"""
Train an image-level pollutant (marine debris) classifier on MARIDA.

Task: per-image binary classification -> "does this patch contain debris?"
Metric of record: per-image classification ACCURACY (target > 75%).
Note: majority-class baseline is ~72% (test set is 28% positive), so the model
must genuinely learn the positive class to clear the bar.

Outputs (models/debris_classifier/):
  best_model.keras        - best weights by val loss
  norm_stats.npz          - per-channel mean/std used at train time
  metadata.json           - input size, tuned threshold, test metrics
  training_history.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import MARIDA_DIR, MODELS_DIR, MARIDA_NUM_BANDS
from datasets.marida import MARIDAClassificationLoader
from models_cnn.classifier import build_classifier

IMG_SIZE = 128
CACHE_DIR = MARIDA_DIR / "cache"
OUT_DIR = MODELS_DIR / "debris_classifier"


def load_split_cached(loader: MARIDAClassificationLoader, split: str):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"cls_{split}_{IMG_SIZE}.npz"
    if cache.exists():
        d = np.load(cache)
        X, y = d["X"], d["y"]
        pos = int(y.sum())
        print(f"  {split}: {len(y)} patches (cached), debris+={pos} ({pos/max(len(y),1):.1%})")
        return X, y
    X, y = loader.load_dataset(split)
    np.savez_compressed(cache, X=X, y=y)
    return X, y


def make_ds(X, y, batch_size, training, mean, std):
    X = (X - mean) / std
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(X), reshuffle_each_iteration=True)

        def augment(img, lab):
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
            return img, lab

        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def best_threshold(y_true, prob):
    """Threshold (on val) that maximizes accuracy."""
    best_t, best_acc = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 91):
        acc = ((prob >= t).astype(int) == y_true).mean()
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    return best_t, best_acc


def metrics_at(y_true, prob, t):
    pred = (prob >= t).astype(int)
    y = y_true.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(len(y), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 60)
    print("Loading MARIDA classification data")
    print("=" * 60)
    loader = MARIDAClassificationLoader(
        data_dir=MARIDA_DIR, target_size=(IMG_SIZE, IMG_SIZE), num_bands=MARIDA_NUM_BANDS
    )
    t0 = time.time()
    X_train, y_train = load_split_cached(loader, "train")
    X_val, y_val = load_split_cached(loader, "val")
    X_test, y_test = load_split_cached(loader, "test")
    print(f"  loaded in {time.time()-t0:.0f}s")

    # Per-channel standardization (stats from TRAIN only)
    mean = X_train.mean(axis=(0, 1, 2), keepdims=True)
    std = X_train.std(axis=(0, 1, 2), keepdims=True) + 1e-6

    train_ds = make_ds(X_train, y_train, args.batch_size, True, mean, std)
    val_ds = make_ds(X_val, y_val, args.batch_size, False, mean, std)

    # Class weights for imbalance
    pos = y_train.sum()
    neg = len(y_train) - pos
    class_weight = {0: len(y_train) / (2 * neg), 1: len(y_train) / (2 * pos)}
    print(f"  class_weight={ {k: round(v,3) for k,v in class_weight.items()} }")

    print("\n" + "=" * 60)
    print("Building classifier")
    print("=" * 60)
    model = build_classifier((IMG_SIZE, IMG_SIZE, X_train.shape[-1]))
    model.compile(
        optimizer=keras.optimizers.Adam(args.lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / "best_model.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(best_path), monitor="val_loss", save_best_only=True, mode="min", verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6, verbose=1
        ),
    ]

    print("\n" + "=" * 60)
    print("Training")
    print("=" * 60)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # Tune threshold on validation, then report on test
    val_prob = model.predict((X_val - mean) / std, verbose=0).ravel()
    thr, val_acc = best_threshold(y_val.astype(int), val_prob)
    test_prob = model.predict((X_test - mean) / std, verbose=0).ravel()
    test_metrics = metrics_at(y_test.astype(int), test_prob, thr)
    test_metrics_05 = metrics_at(y_test.astype(int), test_prob, 0.5)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    baseline = max(y_test.mean(), 1 - y_test.mean())
    print(f"Majority-class baseline accuracy: {baseline:.3f}")
    print(f"Tuned threshold (on val): {thr:.2f}  (val acc {val_acc:.3f})")
    print(f"TEST @0.50 : acc={test_metrics_05['accuracy']:.3f} "
          f"P={test_metrics_05['precision']:.3f} R={test_metrics_05['recall']:.3f} "
          f"F1={test_metrics_05['f1']:.3f}")
    print(f"TEST @{thr:.2f} : acc={test_metrics['accuracy']:.3f} "
          f"P={test_metrics['precision']:.3f} R={test_metrics['recall']:.3f} "
          f"F1={test_metrics['f1']:.3f}")
    print(f"Confusion @tuned: TP={test_metrics['tp']} TN={test_metrics['tn']} "
          f"FP={test_metrics['fp']} FN={test_metrics['fn']}")
    print(f">75% accuracy target: {'PASS' if test_metrics['accuracy'] > 0.75 else 'FAIL'}")

    # Save artifacts
    np.savez(OUT_DIR / "norm_stats.npz", mean=mean, std=std)
    meta = {
        "img_size": IMG_SIZE,
        "num_bands": int(X_train.shape[-1]),
        "threshold": thr,
        "baseline_accuracy": float(baseline),
        "test_metrics_tuned": test_metrics,
        "test_metrics_0.5": test_metrics_05,
        "val_accuracy": float(val_acc),
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (OUT_DIR / "training_history.json").write_text(json.dumps(hist, indent=2))
    print(f"\nSaved model + metadata to {OUT_DIR}")


if __name__ == "__main__":
    main()
