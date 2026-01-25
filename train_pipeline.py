"""
Unified training pipeline for OPM: plastic debris, algal blooms, oil spills.
Each pollutant has its own dataset and model; all can be trained in one run.

Currently implemented: Plastic debris (MARIDA, binary segmentation).
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import (
    MARIDA_DIR,
    MODELS_DIR,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    MARIDA_IMG_SIZE,
    MARIDA_NUM_BANDS,
)
from datasets.marida import MARIDADataLoader
from models_cnn.unet import build_unet


def _get_plastic_debris_config():
    return {
        "name": "plastic_debris",
        "dataset": "MARIDA",
        "data_dir": MARIDA_DIR,
        "input_shape": (MARIDA_IMG_SIZE, MARIDA_IMG_SIZE, MARIDA_NUM_BANDS),
        "num_classes": 1,  # binary: debris vs background
        "loss": "binary_crossentropy",
        "output_dir": MODELS_DIR / "plastic_debris",
    }


def _train_plastic_debris(cfg: dict, epochs: int, batch_size: int, lr: float) -> keras.Model:
    data_dir = Path(cfg["data_dir"])
    if not data_dir.exists():
        raise FileNotFoundError(f"MARIDA not found at {data_dir}. Run: python scripts/download_datasets.py --marida")

    loader = MARIDADataLoader(data_dir=data_dir, binary_debris=True)
    X_train, y_train = loader.load_dataset("train")
    X_val, y_val = loader.load_dataset("val")

    # Binary: add channel dim (N,H,W) -> (N,H,W,1)
    y_train = np.expand_dims(y_train.astype(np.float32), axis=-1)
    y_val = np.expand_dims(y_val.astype(np.float32), axis=-1)

    print(f"  Train: {X_train.shape}, {y_train.shape}")
    print(f"  Val:   {X_val.shape}, {y_val.shape}")

    model = build_unet(
        input_shape=cfg["input_shape"],
        num_classes=cfg["num_classes"],
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=cfg["loss"],
        metrics=["accuracy"],
    )

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "best_model.keras"
    saved_model_dir = out / "saved_model"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(best_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
    )

    # Save for inference: Keras .keras and TensorFlow SavedModel
    model.save(best_path)
    model.save(saved_model_dir, save_format="tf")

    hist = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    (out / "training_history.json").write_text(json.dumps(hist, indent=2))

    print(f"  Saved: {best_path}, {saved_model_dir}")
    return model


# Registry: pollutant -> (config_getter, train_fn)
_TRAINERS = {
    "plastic_debris": (_get_plastic_debris_config, _train_plastic_debris),
    "oil_spills": (None, None),      # TODO
    "algal_blooms": (None, None),    # TODO
}


def run(
    pollutants: list[str] | None = None,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
):
    if pollutants is None:
        pollutants = ["plastic_debris"]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name in pollutants:
        if name not in _TRAINERS:
            print(f"Unknown pollutant: {name}. Skipping.")
            continue
        get_cfg, train_fn = _TRAINERS[name]
        if get_cfg is None or train_fn is None:
            print(f"  {name}: not implemented yet. Skipping.")
            continue
        print("=" * 60)
        print(f"Training: {name}")
        print("=" * 60)
        cfg = get_cfg()
        train_fn(cfg, epochs=epochs, batch_size=batch_size, lr=lr)
        print()

    print("Pipeline done.")


def main():
    ap = argparse.ArgumentParser(description="OPM training pipeline")
    ap.add_argument(
        "--pollutants",
        nargs="+",
        default=["plastic_debris"],
        choices=list(_TRAINERS),
        help="Which models to train",
    )
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = ap.parse_args()
    run(pollutants=args.pollutants, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
