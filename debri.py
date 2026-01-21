"""
MARIDA Dataset CNN for Ocean Pollutant Detection
Detects marine debris, algae (Sargassum), and other ocean features
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import rasterio
from pathlib import Path
import json
from typing import Tuple, List
import matplotlib.pyplot as plt

# Dataset configuration
CLASS_MAPPING = {
    0: "Background",
    1: "Marine Debris",
    2: "Dense Sargassum",
    3: "Sparse Sargassum",
    4: "Natural Organic Material",
    5: "Ship",
    6: "Clouds",
    7: "Marine Water",
    8: "Sediment-Laden Water",
    9: "Foam",
    10: "Turbid Water",
    11: "Shallow Water",
    12: "Waves",
    13: "Cloud Shadows",
    14: "Wakes",
    15: "Mixed Water"
}

NUM_CLASSES = 16
IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4


class MARIDADataLoader:
    """Load and preprocess MARIDA dataset"""
    
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.patches_dir = self.data_dir / "patches"
        
    def load_image(self, img_path: str) -> np.ndarray:
        """Load GeoTIFF image"""
        with rasterio.open(img_path) as src:
            img = src.read()
            # Transpose to (H, W, C)
            img = np.transpose(img, (1, 2, 0))
            # Normalize to [0, 1]
            img = img.astype(np.float32) / 10000.0
            img = np.clip(img, 0, 1)
        return img
    
    def load_mask(self, mask_path: str) -> np.ndarray:
        """Load segmentation mask"""
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
            mask = mask.astype(np.int32)
        return mask
    
    def load_dataset(self, split: str = 'train') -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset split"""
        split_file = self.data_dir / f"{split}_X.txt"
        
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        with open(split_file, 'r') as f:
            image_ids = [line.strip() for line in f.readlines()]
        
        images = []
        masks = []
        
        print(f"Loading {split} data...")
        for img_id in image_ids:
            img_path = self.patches_dir / f"{img_id}.tif"
            mask_path = self.patches_dir / f"{img_id}_cl.tif"
            
            if img_path.exists() and mask_path.exists():
                img = self.load_image(str(img_path))
                mask = self.load_mask(str(mask_path))
                
                # Use first 10 bands (RGB + 7 additional Sentinel-2 bands)
                if img.shape[2] > 10:
                    img = img[:, :, :10]
                
                images.append(img)
                masks.append(mask)
        
        return np.array(images), np.array(masks)


def build_unet_cnn(input_shape: Tuple[int, int, int], num_classes: int) -> keras.Model:
    """Build U-Net CNN for semantic segmentation"""
    
    inputs = layers.Input(shape=input_shape)
    
    # Encoder
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    c1 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)
    
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(p1)
    c2 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)
    
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(p2)
    c3 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)
    
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(p3)
    c4 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c4)
    p4 = layers.MaxPooling2D((2, 2))(c4)
    
    # Bottleneck
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(p4)
    c5 = layers.Conv2D(1024, (3, 3), activation='relu', padding='same')(c5)
    
    # Decoder
    u6 = layers.UpSampling2D((2, 2))(c5)
    u6 = layers.concatenate([u6, c4])
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(u6)
    c6 = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(c6)
    
    u7 = layers.UpSampling2D((2, 2))(c6)
    u7 = layers.concatenate([u7, c3])
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(u7)
    c7 = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(c7)
    
    u8 = layers.UpSampling2D((2, 2))(c7)
    u8 = layers.concatenate([u8, c2])
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(u8)
    c8 = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(c8)
    
    u9 = layers.UpSampling2D((2, 2))(c8)
    u9 = layers.concatenate([u9, c1])
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(u9)
    c9 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(c9)
    
    outputs = layers.Conv2D(num_classes, (1, 1), activation='softmax')(c9)
    
    model = keras.Model(inputs=[inputs], outputs=[outputs])
    return model


def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """Dice coefficient for multi-class segmentation"""
    y_true_f = tf.cast(tf.reshape(y_true, [-1]), tf.float32)
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)


def create_callbacks(model_path: str) -> List:
    """Create training callbacks"""
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            model_path,
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    return callbacks


def train_model(data_dir: str, output_dir: str = './models'):
    """Main training pipeline"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("Loading MARIDA dataset...")
    loader = MARIDADataLoader(data_dir)
    
    X_train, y_train = loader.load_dataset('train')
    X_val, y_val = loader.load_dataset('val')
    
    print(f"Train data shape: {X_train.shape}, {y_train.shape}")
    print(f"Val data shape: {X_val.shape}, {y_val.shape}")
    
    # Convert masks to one-hot encoding
    y_train_cat = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
    y_val_cat = keras.utils.to_categorical(y_val, num_classes=NUM_CLASSES)
    
    # Build model
    print("Building U-Net model...")
    input_shape = (IMG_SIZE, IMG_SIZE, X_train.shape[3])
    model = build_unet_cnn(input_shape, NUM_CLASSES)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.MeanIoU(num_classes=NUM_CLASSES)]
    )
    
    print(model.summary())
    
    # Train model
    print("Starting training...")
    history = model.fit(
        X_train, y_train_cat,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val_cat),
        callbacks=create_callbacks(f'{output_dir}/best_model.h5'),
        verbose=1
    )
    
    # Save final model
    model.save(f'{output_dir}/final_model.h5')
    
    # Save as TensorFlow SavedModel for faster inference
    model.save(f'{output_dir}/saved_model', save_format='tf')
    
    # Save training history
    with open(f'{output_dir}/training_history.json', 'w') as f:
        json.dump(history.history, f)
    
    print(f"\nTraining complete!")
    print(f"Models saved to: {output_dir}/")
    print(f"  - best_model.h5 (best validation loss)")
    print(f"  - final_model.h5 (final epoch)")
    print(f"  - saved_model/ (TensorFlow SavedModel format for fast inference)")
    
    return model, history


def evaluate_model(model_path: str, data_dir: str):
    """Evaluate model on test set"""
    
    print("Loading test data...")
    loader = MARIDADataLoader(data_dir)
    X_test, y_test = loader.load_dataset('test')
    
    y_test_cat = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)
    
    print("Loading model...")
    model = keras.models.load_model(model_path)
    
    print("Evaluating...")
    results = model.evaluate(X_test, y_test_cat, batch_size=BATCH_SIZE, verbose=1)
    
    print(f"\nTest Results:")
    print(f"  Loss: {results[0]:.4f}")
    print(f"  Accuracy: {results[1]:.4f}")
    print(f"  Mean IoU: {results[2]:.4f}")
    
    return results


def predict_inference(model_path: str, image_path: str, output_path: str = None):
    """Fast inference on a single image"""
    
    # Load model (TensorFlow SavedModel is faster)
    if os.path.isdir(model_path):
        model = keras.models.load_model(model_path)
    else:
        model = keras.models.load_model(model_path)
    
    # Load and preprocess image
    with rasterio.open(image_path) as src:
        img = src.read()
        img = np.transpose(img, (1, 2, 0))
        img = img.astype(np.float32) / 10000.0
        img = np.clip(img, 0, 1)
        
        if img.shape[2] > 10:
            img = img[:, :, :10]
    
    # Predict
    img_batch = np.expand_dims(img, axis=0)
    pred = model.predict(img_batch, verbose=0)[0]
    pred_class = np.argmax(pred, axis=-1)
    
    # Save or display
    if output_path:
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.imshow(img[:, :, :3])
        plt.title('Original Image (RGB)')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(pred_class, cmap='tab20')
        plt.title('Predicted Segmentation')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        # Show marine debris only
        debris_mask = (pred_class == 1).astype(float)
        plt.imshow(debris_mask, cmap='Reds', alpha=0.7)
        plt.title('Marine Debris Detection')
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Prediction saved to {output_path}")
    
    return pred_class


if __name__ == "__main__":
    # Example usage
    
    # 1. Download and extract MARIDA dataset to a directory
    DATA_DIR = "./MARIDA"  # Update this path
    OUTPUT_DIR = "./models"
    
    # 2. Train the model
    print("="*60)
    print("TRAINING OCEAN POLLUTANT DETECTION MODEL")
    print("="*60)
    
    model, history = train_model(DATA_DIR, OUTPUT_DIR)
    
    # 3. Evaluate on test set
    print("\n" + "="*60)
    print("EVALUATING MODEL")
    print("="*60)
    
    evaluate_model(f'{OUTPUT_DIR}/best_model.h5', DATA_DIR)
    
    # 4. Fast inference example
    print("\n" + "="*60)
    print("INFERENCE EXAMPLE")
    print("="*60)
    
    # Use TensorFlow SavedModel for faster inference
    test_image = "./MARIDA/patches/S2_1-1-18_29SMC_0.tif"  # Example path
    if os.path.exists(test_image):
        predict_inference(
            f'{OUTPUT_DIR}/saved_model',  # Use SavedModel format
            test_image,
            './prediction_output.png'
        )