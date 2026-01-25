"""
MARIDA dataset loader for plastic (marine) debris detection.
MARIDA: MARIne Debris Archive - Sentinel-2, 256x256 patches, pixel-level masks.
Class 1 = Marine Debris. We produce binary masks: debris (1) vs background (0).
"""

import numpy as np
import rasterio
from pathlib import Path
from typing import Tuple, List, Optional

from config import MARIDA_PATCHES, MARIDA_SPLITS, MARIDA_DEBRIS_CLASS, MARIDA_IMG_SIZE, MARIDA_NUM_BANDS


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
    """Load GeoTIFF, normalize to [0,1], optionally limit bands."""
    with rasterio.open(path) as src:
        img = src.read()
    img = np.transpose(img, (1, 2, 0)).astype(np.float32) / 10000.0
    img = np.clip(img, 0, 1)
    if img.shape[2] > MARIDA_NUM_BANDS:
        img = img[:, :, :MARIDA_NUM_BANDS]
    return img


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
