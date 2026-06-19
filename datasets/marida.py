"""
MARIDA dataset loader for plastic (marine) debris detection.
MARIDA: MARIne Debris Archive - Sentinel-2, 256x256 patches, pixel-level masks.
Class 1 = Marine Debris. We produce binary masks: debris (1) vs background (0).
"""

import json
import numpy as np
import rasterio
from pathlib import Path
from typing import Tuple, List, Optional

from config import (
    MARIDA_DIR,
    MARIDA_PATCHES,
    MARIDA_SPLITS,
    MARIDA_DEBRIS_CLASS,
    MARIDA_IMG_SIZE,
    MARIDA_NUM_BANDS,
)


def _resolve_marida_paths(patches_dir: Path, img_id: str) -> Tuple[Path, Path]:
    """
    Resolve image and mask paths from MARIDA split ID.
    Split ID format: e.g. '1-12-19_48MYU_0' -> patches/S2_1-12-19_48MYU/S2_1-12-19_48MYU_0.tif
    """
    parts = img_id.rsplit("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Invalid MARIDA ID: {img_id}")
    scene, patch = parts[0], parts[1]
    folder = patches_dir / f"S2_{scene}"
    base = f"S2_{scene}_{patch}"
    img_path = folder / f"{base}.tif"
    mask_path = folder / f"{base}_cl.tif"
    return img_path, mask_path


def load_marida_image(path: Path) -> np.ndarray:
    """
    Load a MARIDA GeoTIFF patch as (H, W, bands) float32.

    MARIDA patches are stored as *surface reflectance already in [0,1]*, so we do
    NOT divide by 10000 (that's only for raw Sentinel-2 integer DN, and applying it
    here collapses every value to ~0 and kills all signal). We also replace nodata
    NaNs (present in some patches) with 0 so they don't poison normalization/training.
    """
    with rasterio.open(path) as src:
        img = src.read()
    img = np.transpose(img, (1, 2, 0)).astype(np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    img = np.clip(img, 0, 1)
    if img.shape[2] > MARIDA_NUM_BANDS:
        img = img[:, :, :MARIDA_NUM_BANDS]
    return img


# MARIDA band order (first 10 of 11): B1,B2,B3,B4,B5,B6,B7,B8,B8A,B11
_B4_RED, _B6_RE2, _B8_NIR, _B11_SWIR1 = 3, 5, 7, 9


def add_spectral_indices(img: np.ndarray) -> np.ndarray:
    """
    Append NDVI and FDI channels to a (H,W,>=10) reflectance image.
    These indices are standard for floating-material / marine-debris detection
    and make the (subtle) debris signal far more separable for the CNN.
      NDVI = (NIR - Red) / (NIR + Red)
      FDI  = NIR - [RE2 + (SWIR1 - RE2) * (833-740)/(1610-740)]   (Biermann 2020)
    """
    red = img[..., _B4_RED]
    re2 = img[..., _B6_RE2]
    nir = img[..., _B8_NIR]
    swir1 = img[..., _B11_SWIR1]
    ndvi = (nir - red) / (nir + red + 1e-6)
    baseline = re2 + (swir1 - re2) * ((833.0 - 740.0) / (1610.0 - 740.0))
    fdi = nir - baseline
    extra = np.stack([ndvi, fdi], axis=-1).astype(np.float32)
    return np.concatenate([img, extra], axis=-1)


def _spectral_index_stack(b: np.ndarray) -> np.ndarray:
    """
    Compute marine-debris spectral indices from the 10 reflectance bands.
    b: (...,>=10). Returns (...,5): NDVI, NDWI, FDI, FAI, PI.
    """
    eps = 1e-6
    g, red, re2, nir, swir1 = b[..., 2], b[..., 3], b[..., 5], b[..., 7], b[..., 9]
    ndvi = (nir - red) / (nir + red + eps)
    ndwi = (g - nir) / (g + nir + eps)
    fdi = nir - (re2 + (swir1 - re2) * ((833 - 740) / (1610 - 740)))
    fai = nir - (red + (swir1 - red) * ((833 - 665) / (1610 - 665)))
    pi = nir / (nir + red + eps)
    return np.stack([ndvi, ndwi, fdi, fai, pi], axis=-1).astype(np.float32)


def patch_features(X: np.ndarray) -> np.ndarray:
    """
    Per-image summary features used by the feature-based detector. Self-contained:
    derives spectral indices from the first 10 bands (ignores any extra channels),
    then summarizes each of the 15 channels (10 bands + 5 indices).

    For each channel: mean/std/max/min and the 10/50/90/95/99th percentiles. Plus a
    'peakiness' feature per debris index (FDI/FAI/NDVI) = fraction of pixels above
    mean+2*std, which captures small/localized floating-debris signals that survive
    even when debris covers only a few pixels. Works on (H,W,C) or (N,H,W,C).
    """
    single = X.ndim == 3
    if single:
        X = X[None, ...]
    b = X[..., :10]
    chans = np.concatenate([b, _spectral_index_stack(b)], axis=-1)  # (N,H,W,15)
    ax = (1, 2)
    parts = [chans.mean(ax), chans.std(ax), chans.max(ax), chans.min(ax)]
    for p in (10, 50, 90, 95, 99):
        parts.append(np.percentile(chans, p, ax))
    for ci in (12, 13, 10):  # FDI, FAI, NDVI within the 15-channel stack
        c = chans[..., ci]
        thr = c.mean(ax) + 2 * c.std(ax)
        parts.append((c > thr[:, None, None]).mean(ax)[:, None])
    feats = np.concatenate(parts, axis=1).astype(np.float32)
    return feats[0] if single else feats


def load_marida_mask(path: Path, binary_debris: bool = True) -> np.ndarray:
    """Load class mask. If binary_debris: 1=debris, 0=background."""
    with rasterio.open(path) as src:
        mask = src.read(1).astype(np.int32)
    if binary_debris:
        mask = (mask == MARIDA_DEBRIS_CLASS).astype(np.int32)
    return mask


class MARIDADataLoader:
    """Load MARIDA splits for plastic debris (binary) segmentation."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        patches_dir: Optional[Path] = None,
        splits_dir: Optional[Path] = None,
        binary_debris: bool = True,
        target_size: Optional[Tuple[int, int]] = None,
    ):
        self.data_dir = Path(data_dir) if data_dir else MARIDA_PATCHES.parent
        self.patches_dir = Path(patches_dir) if patches_dir else (self.data_dir / "patches")
        self.splits_dir = Path(splits_dir) if splits_dir else (self.data_dir / "splits")
        self.binary_debris = binary_debris
        self.target_size = target_size or (MARIDA_IMG_SIZE, MARIDA_IMG_SIZE)

    def _get_split_ids(self, split: str) -> List[str]:
        path = self.splits_dir / f"{split}_X.txt"
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        return [line.strip() for line in path.read_text().strip().splitlines() if line.strip()]

    def load_pair(self, img_id: str) -> Tuple[np.ndarray, np.ndarray]:
        img_path, mask_path = _resolve_marida_paths(self.patches_dir, img_id)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found: {mask_path}")
        img = load_marida_image(img_path)
        mask = load_marida_mask(mask_path, binary_debris=self.binary_debris)
        if img.shape[:2] != self.target_size:
            import tensorflow as tf
            img = tf.image.resize(img, self.target_size, method="bilinear").numpy()
            mask = (
                tf.image.resize(
                    mask.astype(np.float32)[..., None],
                    self.target_size,
                    method="nearest",
                ).numpy()
                .squeeze(-1)
                .astype(np.int32)
            )
        return img, mask

    def load_dataset(
        self, split: str, max_samples: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        ids = self._get_split_ids(split)
        if max_samples is not None:
            ids = ids[:max_samples]
        images, masks = [], []
        for i, img_id in enumerate(ids):
            try:
                img, mask = self.load_pair(img_id)
                images.append(img)
                masks.append(mask)
            except Exception as e:
                print(f"Skip {img_id}: {e}")
        return np.array(images), np.array(masks)


# ---------------------------------------------------------------------------
# Image-level classification: does a patch CONTAIN the target pollutant?
# Uses labels_mapping.txt (per-patch multi-label presence vector). Index 0 of
# the 15-class vector is "Marine Debris" (the pollutant of record for OPM).
# ---------------------------------------------------------------------------

MARIDA_LABELS_FILE = MARIDA_DIR / "labels_mapping.txt"
DEBRIS_LABEL_INDEX = 0  # position of "Marine Debris" in the presence vector


def load_image_labels(labels_file: Optional[Path] = None) -> dict:
    """Load labels_mapping.txt -> {'S2_<id>.tif': [15 presence flags]}."""
    path = Path(labels_file) if labels_file else MARIDA_LABELS_FILE
    return json.loads(path.read_text())


class MARIDAClassificationLoader:
    """
    Load MARIDA patches with an image-level binary label:
    1 = patch contains the target pollutant (marine debris), 0 = it does not.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        target_size: Tuple[int, int] = (128, 128),
        label_index: int = DEBRIS_LABEL_INDEX,
        num_bands: int = MARIDA_NUM_BANDS,
        with_indices: bool = True,
    ):
        self.data_dir = Path(data_dir) if data_dir else MARIDA_PATCHES.parent
        self.patches_dir = self.data_dir / "patches"
        self.splits_dir = self.data_dir / "splits"
        self.target_size = target_size
        self.label_index = label_index
        self.num_bands = num_bands
        self.with_indices = with_indices
        self.labels = load_image_labels(self.data_dir / "labels_mapping.txt")

    def _get_split_ids(self, split: str) -> List[str]:
        path = self.splits_dir / f"{split}_X.txt"
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        return [l.strip() for l in path.read_text().splitlines() if l.strip()]

    def load_dataset(
        self, split: str, max_samples: Optional[int] = None, verbose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        import tensorflow as tf

        ids = self._get_split_ids(split)
        if max_samples is not None:
            ids = ids[:max_samples]
        images, labels = [], []
        for img_id in ids:
            key = f"S2_{img_id}.tif"
            presence = self.labels.get(key)
            if presence is None:
                continue
            img_path, _ = _resolve_marida_paths(self.patches_dir, img_id)
            if not img_path.exists():
                continue
            img = load_marida_image(img_path)  # (H,W,num_bands), [0,1]
            if self.with_indices:
                img = add_spectral_indices(img)
            if img.shape[:2] != self.target_size:
                img = tf.image.resize(img, self.target_size, method="bilinear").numpy()
            images.append(img.astype(np.float32))
            labels.append(int(presence[self.label_index] == 1))
        X = np.array(images, dtype=np.float32)
        y = np.array(labels, dtype=np.float32)
        if verbose:
            pos = int(y.sum())
            print(f"  {split}: {len(y)} patches, debris+={pos} ({pos/max(len(y),1):.1%})")
        return X, y
