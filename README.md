# OPM — Ocean Pollutant Monitoring

CNN-based detection of **plastic debris**, **algal blooms**, and **oil spills** from satellite imagery.  
Models are trained per pollutant using the datasets below and run in a single pipeline.

---

## Project layout

```
OPM/
├── config.py              # Paths and training defaults (data, models, MARIDA settings)
├── train_pipeline.py      # Main entry: train one or all pollutant models
├── requirements.txt
├── README.md
│
├── data/                  # Datasets (place after download)
│   └── MARIDA/            # Plastic debris (Sentinel-2, 256×256 patches)
│       ├── patches/       # GeoTIFFs per scene: S2_<scene>/S2_<scene>_<n>.tif, _cl.tif
│       └── splits/        # train_X.txt, val_X.txt, test_X.txt (patch IDs)
│
├── datasets/              # Dataset loaders
│   ├── __init__.py
│   └── marida.py          # MARIDA loader: paths, binary debris masks, resize
│
├── models_cnn/            # Model architectures
│   ├── __init__.py
│   └── unet.py            # U-Net for binary (debris) or multi-class segmentation
│
├── models/                # Trained models (created by train_pipeline)
│   └── plastic_debris/
│       ├── best_model.keras
│       ├── saved_model/   # TensorFlow SavedModel for faster inference
│       └── training_history.json
│
├── debri.py               # Standalone MARIDA scripts (legacy)
├── oil_spills.py          # Oil spills (Pangaea) — to be wired into pipeline
└── algal_blooms.py        # Algal blooms (Kaggle) — to be wired into pipeline
```

---

## How to navigate the code

| Location | Role |
|----------|------|
| **`config.py`** | Central paths (`data/`, `models/`, `MARIDA`, etc.) and constants (image size, bands, batch size, epochs, LR). Edit here to change data or model locations. |
| **`train_pipeline.py`** | Orchestrates training. Defines a small registry (`_TRAINERS`) per pollutant; only **plastic_debris** is implemented. Run from project root. |
| **`datasets/marida.py`** | Loads MARIDA: reads `splits/*_X.txt`, resolves `patches/S2_<scene>/S2_<scene>_<n>.tif` and `*_cl.tif`, normalizes bands, and returns **binary** debris masks (class 1 = debris). |
| **`models_cnn/unet.py`** | U-Net builder: `build_unet(input_shape, num_classes=1 or N)`. For plastic debris we use `num_classes=1` and `binary_crossentropy`. |
| **`models/plastic_debris/`** | After training: `best_model.keras`, `saved_model/` (for fast inference), and `training_history.json`. |

The legacy scripts **`debri.py`**, **`oil_spills.py`**, and **`algal_blooms.py`** implement dataset-specific logic and can be integrated into `train_pipeline` later.

---

## Setup and run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare MARIDA (plastic debris)

- Get **MARIDA** from [Zenodo](https://zenodo.org/records/5151941) and extract so that:
  - `data/MARIDA/patches/` contains scene folders like `S2_1-12-19_48MYU/` with `S2_*_<n>.tif` and `S2_*_<n>_cl.tif`.
  - `data/MARIDA/splits/` contains `train_X.txt`, `val_X.txt`, `test_X.txt` (one patch ID per line, e.g. `1-12-19_48MYU_0`).

### 3. Train the plastic debris model

From the project root:

```bash
python train_pipeline.py --pollutants plastic_debris
```

Options:

- `--pollutants plastic_debris` (default), or later `oil_spills`, `algal_blooms` when added.
- `--epochs`, `--batch-size`, `--lr` to override `config.py`.

Outputs go to `models/plastic_debris/` (`best_model.keras`, `saved_model/`, `training_history.json`).

### 4. Inference

Load the **SavedModel** for faster inference:

```python
import tensorflow as tf
model = tf.keras.models.load_model("models/plastic_debris/saved_model")
# Preprocess image like datasets/marida.load_marida_image (bands, normalize, resize to 256×256)
# pred = model.predict(img_batch)  # (N, 256, 256, 1), values in [0,1]
```

---

## Datasets

| Pollutant     | Dataset | Link |
|---------------|---------|------|
| Plastic debris | MARIDA  | [Zenodo](https://zenodo.org/records/5151941) |
| Oil spills     | Pangaea | [Pangaea](https://doi.pangaea.de/10.1594/PANGAEA.980773?format=html#download) |
| Algal blooms   | Kaggle  | [Kaggle](https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies) |

Put each dataset under `data/` as in `config.py` (`MARIDA`, `oil_spills`, `algal_blooms`). MARIDA is required for the current plastic debris pipeline.
