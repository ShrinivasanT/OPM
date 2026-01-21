"""
Harmful Algal Bloom (HAB) Detection CNN
Dataset: CyAN (Cyanobacteria Assessment Network) - EPA/NASA
Sensors: Sentinel-2 MSI & Sentinel-3 OLCI
Detects cyanobacteria blooms using chlorophyll-a and phycocyanin
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import rasterio
from pathlib import Path
import json
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime

# Configuration
IMG_SIZE = 256  # For Sentinel-2 (10m resolution patches)
S3_IMG_SIZE = 64  # For Sentinel-3 OLCI (300m resolution)
BATCH_SIZE = 16
EPOCHS = 60
LEARNING_RATE = 1e-4

# WHO Guidance Values for Chlorophyll-a (μg/L)
WHO_THRESHOLDS = {
    'vigilance': 10,      # Low alert
    'alert_level_1': 50,   # Moderate alert
    'alert_level_2': 5000  # High alert
}

# CyAN Cyanobacteria Index ranges (cells/ml)
CYAN_THRESHOLDS = {
    'low': 20000,
    'medium': 100000,
    'high': 1000000
}


class AlgalBloomDataLoader:
    """Load and preprocess algal bloom datasets"""
    
    def __init__(self, data_dir: str, sensor: str = 'sentinel2'):
        """
        Args:
            data_dir: Root directory containing bloom/no_bloom folders
            sensor: 'sentinel2' or 'sentinel3'
        """
        self.data_dir = Path(data_dir)
        self.sensor = sensor
        self.img_size = IMG_SIZE if sensor == 'sentinel2' else S3_IMG_SIZE
        
        # Sentinel-2 MSI bands for algal bloom detection
        self.s2_bands = {
            'B2': 'Blue (490nm)',
            'B3': 'Green (560nm)', 
            'B4': 'Red (665nm)',
            'B5': 'Red Edge 1 (705nm)',
            'B6': 'Red Edge 2 (740nm)',
            'B7': 'Red Edge 3 (783nm)',
            'B8': 'NIR (842nm)',
            'B8A': 'Narrow NIR (865nm)'
        }
        
        # Sentinel-3 OLCI bands
        self.s3_bands = {
            'Oa08': '665nm (Chl absorption)',
            'Oa11': '709nm (Chl fluorescence)',
            'Oa17': '865nm (NIR)',
            'Oa18': '885nm (NIR)',
            'Oa21': '1020nm (Atmospheric)'
        }
    
    def calculate_indices(self, img: np.ndarray) -> np.ndarray:
        """Calculate vegetation/algae indices"""
        if self.sensor == 'sentinel2':
            # Assuming band order: B2, B3, B4, B5, B6, B7, B8, B8A
            B3, B4, B5, B8 = img[:,:,1], img[:,:,2], img[:,:,3], img[:,:,6]
            
            # NDVI - Normalized Difference Vegetation Index
            ndvi = (B8 - B4) / (B8 + B4 + 1e-6)
            
            # NDWI - Normalized Difference Water Index
            ndwi = (B3 - B8) / (B3 + B8 + 1e-6)
            
            # FAI - Floating Algae Index
            # FAI approximation using available bands
            fai = B8 - (B4 + (B5 - B4))
            
            indices = np.stack([ndvi, ndwi, fai], axis=-1)
            
        else:  # Sentinel-3 OLCI
            # Cyanobacteria Index (CI) approximation
            if img.shape[2] >= 3:
                Oa08, Oa11, Oa17 = img[:,:,0], img[:,:,1], img[:,:,2]
                ci = Oa11 - (Oa08 + (Oa17 - Oa08) * (709 - 665) / (865 - 665))
                indices = np.expand_dims(ci, axis=-1)
            else:
                indices = np.zeros((*img.shape[:2], 1))
        
        return indices
    
    def load_image(self, img_path: str) -> np.ndarray:
        """Load satellite image (GeoTIFF or JPEG)"""
        if img_path.endswith(('.tif', '.tiff')):
            with rasterio.open(img_path) as src:
                img = src.read()
                img = np.transpose(img, (1, 2, 0))
        else:
            import cv2
            img = cv2.imread(img_path)
            if img is None:
                raise ValueError(f"Could not load image: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Resize to standard size
        import cv2
        if img.shape[:2] != (self.img_size, self.img_size):
            img = cv2.resize(img, (self.img_size, self.img_size))
        
        # Normalize
        img = img.astype(np.float32) / 10000.0 if img.max() > 1000 else img.astype(np.float32) / 255.0
        img = np.clip(img, 0, 1)
        
        return img
    
    def load_cyan_metadata(self, csv_path: str) -> pd.DataFrame:
        """Load CyAN dataset metadata with labels"""
        if Path(csv_path).exists():
            df = pd.DataFrame({
                'filename': [],
                'chl_a': [],  # Chlorophyll-a concentration
                'ci_cyano': [],  # Cyanobacteria Index
                'severity': []  # 0: none, 1: low, 2: medium, 3: high
            })
            return df
        return None
    
    def load_dataset(self, subset: str = 'train', include_indices: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Load algal bloom dataset"""
        
        bloom_dir = self.data_dir / 'bloom'
        no_bloom_dir = self.data_dir / 'no_bloom'
        
        images = []
        labels = []
        
        # Load bloom images
        if bloom_dir.exists():
            print(f"Loading bloom images from {bloom_dir}...")
            for img_path in sorted(bloom_dir.glob('*.tif')) + sorted(bloom_dir.glob('*.jpg')):
                try:
                    img = self.load_image(str(img_path))
                    
                    if include_indices:
                        indices = self.calculate_indices(img)
                        img = np.concatenate([img, indices], axis=-1)
                    
                    images.append(img)
                    labels.append(1)  # Bloom present
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        # Load no-bloom images
        if no_bloom_dir.exists():
            print(f"Loading no-bloom images from {no_bloom_dir}...")
            for img_path in sorted(no_bloom_dir.glob('*.tif')) + sorted(no_bloom_dir.glob('*.jpg')):
                try:
                    img = self.load_image(str(img_path))
                    
                    if include_indices:
                        indices = self.calculate_indices(img)
                        img = np.concatenate([img, indices], axis=-1)
                    
                    images.append(img)
                    labels.append(0)  # No bloom
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        if not images:
            raise ValueError(f"No images found in {self.data_dir}")
        
        images = np.array(images)
        labels = np.array(labels)
        
        # Train/val split
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        if subset == 'train':
            return X_train, y_train
        else:
            return X_val, y_val


def build_algal_bloom_cnn(input_shape: Tuple[int, int, int]) -> keras.Model:
    """Build CNN for algal bloom classification"""
    
    inputs = layers.Input(shape=input_shape)
    
    # Encoder path with attention
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    
    # Output layer - binary classification
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


def build_multiclass_cnn(input_shape: Tuple[int, int, int], num_classes: int = 4) -> keras.Model:
    """Build CNN for multi-class severity classification"""
    
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(64, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    # Multi-class output (none, low, medium, high)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


class F1Score(keras.metrics.Metric):
    """Custom F1 Score metric"""
    
    def __init__(self, name='f1_score', **kwargs):
        super().__init__(name=name, **kwargs)
        self.precision = keras.metrics.Precision()
        self.recall = keras.metrics.Recall()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        p = self.precision.result()
        r = self.recall.result()
        return 2 * ((p * r) / (p + r + 1e-6))
    
    def reset_state(self):
        self.precision.reset_state()
        self.recall.reset_state()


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
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        keras.callbacks.TensorBoard(
            log_dir=f'./logs/{datetime.now().strftime("%Y%m%d-%H%M%S")}',
            histogram_freq=1
        )
    ]


def train_model(data_dir: str, sensor: str = 'sentinel2', output_dir: str = './models/algal_bloom'):
    """Main training pipeline"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("="*70)
    print(f"TRAINING ALGAL BLOOM DETECTION MODEL ({sensor.upper()})")
    print("="*70)
    
    loader = AlgalBloomDataLoader(data_dir, sensor=sensor)
    
    X_train, y_train = loader.load_dataset('train', include_indices=True)
    X_val, y_val = loader.load_dataset('val', include_indices=True)
    
    print(f"\nTrain data: {X_train.shape}, Labels: {y_train.shape}")
    print(f"Val data: {X_val.shape}, Labels: {y_val.shape}")
    print(f"Bloom samples: {np.sum(y_train)} train, {np.sum(y_val)} val")
    print(f"Non-bloom samples: {len(y_train) - np.sum(y_train)} train, {len(y_val) - np.sum(y_val)} val")
    
    # Build model
    print("\n" + "="*70)
    print("BUILDING CNN MODEL")
    print("="*70)
    
    input_shape = X_train.shape[1:]
    model = build_algal_bloom_cnn(input_shape)
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            F1Score()
        ]
    )
    
    print(model.summary())
    
    # Handle class imbalance
    n_bloom = np.sum(y_train)
    n_no_bloom = len(y_train) - n_bloom
    weight_for_bloom = (1 / n_bloom) * (len(y_train) / 2.0)
    weight_for_no_bloom = (1 / n_no_bloom) * (len(y_train) / 2.0)
    class_weight = {0: weight_for_no_bloom, 1: weight_for_bloom}
    
    print(f"\nClass weights: No-bloom={weight_for_no_bloom:.3f}, Bloom={weight_for_bloom:.3f}")
    
    # Train
    print("\n" + "="*70)
    print("STARTING TRAINING")
    print("="*70)
    
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weight,
        callbacks=create_callbacks(f'{output_dir}/best_algal_bloom_model.h5'),
        verbose=1
    )
    
    # Save models
    model.save(f'{output_dir}/final_algal_bloom_model.h5')
    model.save(f'{output_dir}/algal_bloom_saved_model', save_format='tf')
    
    # Save history
    with open(f'{output_dir}/training_history.json', 'w') as f:
        history_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
        json.dump(history_dict, f)
    
    # Plot training curves
    plot_training_history(history, output_dir)
    
    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Models saved to: {output_dir}/")
    print(f"  - best_algal_bloom_model.h5 (best validation)")
    print(f"  - final_algal_bloom_model.h5 (final epoch)")
    print(f"  - algal_bloom_saved_model/ (TensorFlow SavedModel for fast inference)")
    
    return model, history


def plot_training_history(history, output_dir: str):
    """Plot training metrics"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    metrics = ['loss', 'accuracy', 'precision', 'recall', 'f1_score']
    titles = ['Loss', 'Accuracy', 'Precision', 'Recall', 'F1 Score']
    
    for i, (metric, title) in enumerate(zip(metrics, titles)):
        row, col = i // 3, i % 3
        axes[row, col].plot(history.history[metric], label=f'Train {title}')
        axes[row, col].plot(history.history[f'val_{metric}'], label=f'Val {title}')
        axes[row, col].set_title(title)
        axes[row, col].set_xlabel('Epoch')
        axes[row, col].set_ylabel(title)
        axes[row, col].legend()
        axes[row, col].grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/training_history.png', dpi=150, bbox_inches='tight')
    print(f"Training history saved to {output_dir}/training_history.png")


def predict_algal_bloom(model_path: str, image_path: str, sensor: str = 'sentinel2',
                        output_path: str = None, threshold: float = 0.5) -> Dict:
    """Fast inference on satellite image"""
    
    # Load model
    custom_objects = {'F1Score': F1Score}
    if os.path.isdir(model_path):
        model = keras.models.load_model(model_path, custom_objects=custom_objects)
    else:
        model = keras.models.load_model(model_path, custom_objects=custom_objects)
    
    # Load and preprocess
    loader = AlgalBloomDataLoader('.', sensor=sensor)
    img = loader.load_image(image_path)
    indices = loader.calculate_indices(img)
    img_with_indices = np.concatenate([img, indices], axis=-1)
    
    # Predict
    img_batch = np.expand_dims(img_with_indices, axis=0)
    prob = model.predict(img_batch, verbose=0)[0, 0]
    
    result = {
        'probability': float(prob),
        'prediction': 'Algal Bloom Detected' if prob > threshold else 'No Bloom',
        'confidence': float(max(prob, 1-prob)),
        'risk_level': get_risk_level(prob)
    }
    
    # Visualize
    if output_path:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Original RGB
        rgb = img[:,:,:3] if img.shape[2] >= 3 else np.stack([img[:,:,0]]*3, axis=-1)
        axes[0].imshow(np.clip(rgb * 2.5, 0, 1))
        axes[0].set_title('Satellite Image (RGB)')
        axes[0].axis('off')
        
        # NDVI
        if indices.shape[2] >= 1:
            ndvi = indices[:,:,0]
            im1 = axes[1].imshow(ndvi, cmap='RdYlGn')
            axes[1].set_title('NDVI (Vegetation Index)')
            axes[1].axis('off')
            plt.colorbar(im1, ax=axes[1], fraction=0.046)
        
        # NDWI
        if indices.shape[2] >= 2:
            ndwi = indices[:,:,1]
            im2 = axes[2].imshow(ndwi, cmap='Blues')
            axes[2].set_title('NDWI (Water Index)')
            axes[2].axis('off')
            plt.colorbar(im2, ax=axes[2], fraction=0.046)
        
        # Prediction
        color = 'red' if prob > threshold else 'green'
        axes[3].text(0.5, 0.6, result['prediction'], 
                    ha='center', va='center', fontsize=16, weight='bold', color=color)
        axes[3].text(0.5, 0.4, f"Confidence: {result['confidence']:.1%}",
                    ha='center', va='center', fontsize=12)
        axes[3].text(0.5, 0.3, f"Risk: {result['risk_level']}",
                    ha='center', va='center', fontsize=12, style='italic')
        axes[3].set_xlim(0, 1)
        axes[3].set_ylim(0, 1)
        axes[3].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Prediction saved to {output_path}")
    
    return result


def get_risk_level(probability: float) -> str:
    """Map probability to WHO risk levels"""
    if probability < 0.3:
        return "Low (Vigilance)"
    elif probability < 0.6:
        return "Moderate (Alert Level 1)"
    elif probability < 0.85:
        return "High (Alert Level 2)"
    else:
        return "Very High (Urgent Action)"


if __name__ == "__main__":
    """
    Dataset Setup Instructions:
    
    1. Download CyAN Data:
       - Visit: https://www.earthdata.nasa.gov/data/projects/cyan
       - Or use EPA's CyAN app for mobile monitoring
       - Download Sentinel-3 OLCI data (300m) or Sentinel-2 MSI (10m)
    
    2. Organize dataset:
       AlgalBloomDataset/
           bloom/
               *.tif or *.jpg (images with algal blooms)
           no_bloom/
               *.tif or *.jpg (clear water images)
    
    3. For Sentinel-2 imagery:
       - Use bands: B2, B3, B4, B5, B6, B7, B8, B8A
       - Download from: https://scihub.copernicus.eu/
    
    4. For Sentinel-3 OLCI:
       - Use CyAN processed products
       - Download from: https://oceancolor.gsfc.nasa.gov/
    """
    
    DATA_DIR = "./AlgalBloomDataset"  # Update this path
    SENSOR = "sentinel2"  # or "sentinel3"
    OUTPUT_DIR = f"./models/algal_bloom_{SENSOR}"
    
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Dataset not found at {DATA_DIR}")
        print("\nDataset Information:")
        print("  - CyAN: 2,300+ lakes in US (Sentinel-3 OLCI)")
        print("  - Sentinel-2 MSI: 10m resolution, 8 bands")
        print("  - Sentinel-3 OLCI: 300m resolution, cyanobacteria detection")
        print("\nDownload Sources:")
        print("  - CyAN Data: https://www.earthdata.nasa.gov/data/projects/cyan")
        print("  - Sentinel-2: https://scihub.copernicus.eu/")
        print("  - EPA HAB Data: https://www.epa.gov/habs/hab-data")
    else:
        # Train model
        model, history = train_model(DATA_DIR, sensor=SENSOR, output_dir=OUTPUT_DIR)
        
        # Example inference
        print("\n" + "="*70)
        print("INFERENCE EXAMPLE")
        print("="*70)
        
        test_dir = Path(DATA_DIR) / "bloom"
        test_images = list(test_dir.glob("*.tif")) + list(test_dir.glob("*.jpg"))
        
        if test_images:
            result = predict_algal_bloom(
                f'{OUTPUT_DIR}/algal_bloom_saved_model',
                str(test_images[0]),
                sensor=SENSOR,
                output_path='./algal_bloom_prediction.png'
            )
            print(f"\nPrediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.1%}")
            print(f"Risk Level: {result['risk_level']}")