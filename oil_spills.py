"""
Oil Spill Detection CNN for Sentinel-1 SAR Data
Dataset: Eastern Mediterranean Sea (PANGAEA 980773)
Detects oil slicks and distinguishes from look-alikes
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import cv2
from pathlib import Path
import json
import xml.etree.ElementTree as ET
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
import pandas as pd

# Configuration
IMG_SIZE = 640  # Dataset default size
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_CLASSES = 2  # Oil vs Background (binary detection)

# For object detection, we'll use anchor-based approach
ANCHORS = [
    [10, 13], [16, 30], [33, 23],  # Small objects
    [30, 61], [62, 45], [59, 119],  # Medium objects
    [116, 90], [156, 198], [373, 326]  # Large objects
]


class OilSpillDataLoader:
    """Load and preprocess oil spill SAR dataset from PANGAEA"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.oil_dir = self.data_dir / "oil"
        self.no_oil_dir = self.data_dir / "no_oil"
        
    def parse_voc_xml(self, xml_path: str) -> List[Dict]:
        """Parse Pascal VOC XML annotation"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        objects = []
        for obj in root.findall('object'):
            bbox = obj.find('bndbox')
            objects.append({
                'name': obj.find('name').text,
                'xmin': int(bbox.find('xmin').text),
                'ymin': int(bbox.find('ymin').text),
                'xmax': int(bbox.find('xmax').text),
                'ymax': int(bbox.find('ymax').text)
            })
        return objects
    
    def load_image(self, img_path: str) -> np.ndarray:
        """Load and normalize SAR image"""
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Add channel dimension
        img = np.expand_dims(img, axis=-1)
        
        return img
    
    def create_segmentation_mask(self, img_shape: Tuple, objects: List[Dict]) -> np.ndarray:
        """Create binary segmentation mask from bounding boxes"""
        mask = np.zeros(img_shape[:2], dtype=np.float32)
        
        for obj in objects:
            if obj['name'] == 'oil':
                mask[obj['ymin']:obj['ymax'], obj['xmin']:obj['xmax']] = 1.0
        
        return mask
    
    def load_dataset(self, subset: str = 'water', split: str = 'train', 
                     train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
        """Load oil and no-oil datasets"""
        
        oil_subset_dir = self.oil_dir / subset
        no_oil_subset_dir = self.no_oil_dir / subset
        
        images = []
        masks = []
        
        # Load oil images
        if oil_subset_dir.exists():
            print(f"Loading oil images from {oil_subset_dir}...")
            img_files = sorted(oil_subset_dir.glob("*.jpg"))
            
            for img_path in img_files:
                xml_path = img_path.with_suffix('.xml')
                
                if xml_path.exists():
                    img = self.load_image(img_path)
                    objects = self.parse_voc_xml(xml_path)
                    mask = self.create_segmentation_mask(img.shape, objects)
                    
                    images.append(img)
                    masks.append(mask)
        
        # Load no-oil images (negative samples)
        if no_oil_subset_dir.exists():
            print(f"Loading no-oil images from {no_oil_subset_dir}...")
            img_files = sorted(no_oil_subset_dir.glob("*.jpg"))
            
            # Balance dataset - use similar number of no-oil images
            num_no_oil = min(len(img_files), len(images))
            
            for img_path in img_files[:num_no_oil]:
                img = self.load_image(img_path)
                # Create empty mask (no oil)
                mask = np.zeros(img.shape[:2], dtype=np.float32)
                
                images.append(img)
                masks.append(mask)
        
        images = np.array(images)
        masks = np.array(masks)
        
        # Train/validation split
        n = len(images)
        indices = np.random.permutation(n)
        split_idx = int(n * train_ratio)
        
        if split == 'train':
            indices = indices[:split_idx]
        else:
            indices = indices[split_idx:]
        
        return images[indices], masks[indices]


def build_unet_segmentation(input_shape: Tuple[int, int, int]) -> keras.Model:
    """Build U-Net for oil spill segmentation"""
    
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.BatchNormalization()(c1)
    c1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.BatchNormalization()(c2)
    c2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.BatchNormalization()(c3)
    c3 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.BatchNormalization()(c4)
    c4 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    
    # Bottleneck
    c5 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.BatchNormalization()(c5)
    c5 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c5)
    
    # Decoder
    u6 = layers.UpSampling2D((2, 2))(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.BatchNormalization()(c6)
    c6 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c6)
    
    u7 = layers.UpSampling2D((2, 2))(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.BatchNormalization()(c7)
    c7 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c7)
    
    u8 = layers.UpSampling2D((2, 2))(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u8)
    c8 = layers.BatchNormalization()(c8)
    c8 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c8)
    
    u9 = layers.UpSampling2D((2, 2))(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(u9)
    c9 = layers.BatchNormalization()(c9)
    c9 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(c9)
    
    # Output layer - binary segmentation
    outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(c9)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


def dice_loss(y_true, y_pred, smooth=1e-6):
    """Dice loss for segmentation"""
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def combined_loss(y_true, y_pred):
    """Combined BCE and Dice loss"""
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return bce + dice


def iou_metric(y_true, y_pred, threshold=0.5):
    """IoU metric for segmentation"""
    y_pred_binary = tf.cast(y_pred > threshold, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred_binary)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred_binary) - intersection
    return intersection / (union + 1e-6)


def create_callbacks(model_path: str) -> List:
    """Create training callbacks"""
    return [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir='./logs',
            histogram_freq=1
        )
    ]


def train_model(data_dir: str, output_dir: str = './models'):
    """Main training pipeline"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*60)
    print("LOADING SAR OIL SPILL DATASET")
    print("="*60)
    
    loader = OilSpillDataLoader(data_dir)
    
    # Load both water and coast subsets
    X_train_w, y_train_w = loader.load_dataset('water', 'train')
    X_val_w, y_val_w = loader.load_dataset('water', 'val')
    
    X_train_c, y_train_c = loader.load_dataset('coast', 'train')
    X_val_c, y_val_c = loader.load_dataset('coast', 'val')
    
    # Combine water and coast
    X_train = np.concatenate([X_train_w, X_train_c], axis=0)
    y_train = np.concatenate([y_train_w, y_train_c], axis=0)
    X_val = np.concatenate([X_val_w, X_val_c], axis=0)
    y_val = np.concatenate([y_val_w, y_val_c], axis=0)
    
    print(f"Train data shape: {X_train.shape}, {y_train.shape}")
    print(f"Val data shape: {X_val.shape}, {y_val.shape}")
    
    # Expand mask dimensions
    y_train = np.expand_dims(y_train, axis=-1)
    y_val = np.expand_dims(y_val, axis=-1)
    
    # Data augmentation
    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
    ])
    
    print("\n" + "="*60)
    print("BUILDING U-NET MODEL")
    print("="*60)
    
    input_shape = (IMG_SIZE, IMG_SIZE, 1)
    model = build_unet_segmentation(input_shape)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=combined_loss,
        metrics=['accuracy', iou_metric, 'binary_crossentropy']
    )
    
    print(model.summary())
    
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=create_callbacks(f'{output_dir}/best_oil_spill_model.h5'),
        verbose=1
    )
    
    # Save final model
    model.save(f'{output_dir}/final_oil_spill_model.h5')
    
    # Save as TensorFlow SavedModel for faster inference
    model.save(f'{output_dir}/oil_spill_saved_model', save_format='tf')
    
    # Save training history
    with open(f'{output_dir}/training_history.json', 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
        json.dump(history_dict, f)
    
    # Plot training history
    plot_training_history(history, output_dir)
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"Models saved to: {output_dir}/")
    print(f"  - best_oil_spill_model.h5 (best validation loss)")
    print(f"  - final_oil_spill_model.h5 (final epoch)")
    print(f"  - oil_spill_saved_model/ (TensorFlow SavedModel for fast inference)")
    
    return model, history


def plot_training_history(history, output_dir: str):
    """Plot and save training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0, 1].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0, 1].set_title('Model Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # IoU
    axes[1, 0].plot(history.history['iou_metric'], label='Train IoU')
    axes[1, 0].plot(history.history['val_iou_metric'], label='Val IoU')
    axes[1, 0].set_title('IoU Metric')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Binary Crossentropy
    axes[1, 1].plot(history.history['binary_crossentropy'], label='Train BCE')
    axes[1, 1].plot(history.history['val_binary_crossentropy'], label='Val BCE')
    axes[1, 1].set_title('Binary Crossentropy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('BCE')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=150, bbox_inches='tight')
    print(f"Training history plot saved to {output_dir}/training_history.png")


def predict_oil_spill(model_path: str, image_path: str, output_path: str = None, 
                      threshold: float = 0.5) -> np.ndarray:
    """Fast inference on a single SAR image"""
    
    # Load model
    if os.path.isdir(model_path):
        model = keras.models.load_model(model_path, custom_objects={
            'combined_loss': combined_loss,
            'iou_metric': iou_metric
        })
    else:
        model = keras.models.load_model(model_path, custom_objects={
            'combined_loss': combined_loss,
            'iou_metric': iou_metric
        })
    
    # Load and preprocess image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    original_shape = img.shape
    
    # Resize if needed
    if img.shape != (IMG_SIZE, IMG_SIZE):
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=(0, -1))
    
    # Predict
    pred = model.predict(img, verbose=0)[0, :, :, 0]
    
    # Resize back to original if needed
    if original_shape != (IMG_SIZE, IMG_SIZE):
        pred = cv2.resize(pred, (original_shape[1], original_shape[0]))
    
    # Apply threshold
    pred_binary = (pred > threshold).astype(np.uint8)
    
    # Visualize and save
    if output_path:
        original_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        axes[0].imshow(original_img, cmap='gray')
        axes[0].set_title('Original SAR Image')
        axes[0].axis('off')
        
        axes[1].imshow(pred, cmap='hot')
        axes[1].set_title('Oil Spill Probability')
        axes[1].axis('off')
        
        # Overlay
        overlay = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
        oil_mask = np.zeros_like(overlay)
        oil_mask[pred_binary == 1] = [255, 0, 0]  # Red for oil
        overlay = cv2.addWeighted(overlay, 0.7, oil_mask, 0.3, 0)
        
        axes[2].imshow(overlay)
        axes[2].set_title('Oil Spill Detection Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Prediction saved to {output_path}")
    
    return pred_binary


if __name__ == "__main__":
    """
    Dataset Download Instructions:
    1. Visit: https://doi.pangaea.de/10.1594/PANGAEA.980773
    2. Download the dataset (contains oil and no_oil folders with water/coast subsets)
    3. Extract to a directory (e.g., ./OilSpillDataset/)
    
    Expected structure:
    OilSpillDataset/
        oil/
            water/
                *.jpg (images)
                *.xml (annotations)
            coast/
                *.jpg
                *.xml
        no_oil/
            water/
                *.jpg
            coast/
                *.jpg
    """
    
    # Update this path after downloading the dataset
    DATA_DIR = "./OilSpillDataset"  # Change to your dataset path
    OUTPUT_DIR = "./models/oil_spill"
    
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Dataset not found at {DATA_DIR}")
        print("\nPlease download the dataset from:")
        print("https://doi.pangaea.de/10.1594/PANGAEA.980773")
        print("\nDataset Information:")
        print("  - 3,225 oil objects across 1,365 image patches")
        print("  - 2,290 no-oil image patches (look-alikes)")
        print("  - Sentinel-1 SAR imagery")
        print("  - Eastern Mediterranean Sea (2019)")
    else:
        # Train the model
        model, history = train_model(DATA_DIR, OUTPUT_DIR)
        
        # Example inference
        print("\n" + "="*60)
        print("INFERENCE EXAMPLE")
        print("="*60)
        
        # Test on a sample image from the dataset
        test_img = Path(DATA_DIR) / "oil/water"
        test_images = list(test_img.glob("*.jpg"))
        
        if test_images:
            predict_oil_spill(
                f'{OUTPUT_DIR}/oil_spill_saved_model',
                str(test_images[0]),
                './oil_spill_prediction.png'
            )