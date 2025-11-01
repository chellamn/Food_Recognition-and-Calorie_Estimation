#!/usr/bin/env python3
"""
Multi-Food Image Classifier with Calorie Estimation
===================================================
Detects MULTIPLE foods in a single image (multi-label classification).

Data Format
-----------
Expects a CSV file (train_labels.csv) with format:
    image_path,labels
    data/image1.jpg,"pizza,steak"
    data/image2.jpg,"pizza"
    
Or you can use the original directory structure and it will convert to single-label format.

Run in three modes:
1) TRAIN:
   python multi_food_classifier.py train --data_dir data --epochs 20
   # OR with CSV:
   python multi_food_classifier.py train --labels_csv train_labels.csv --images_dir images --epochs 20

2) PREDICT:
   python multi_food_classifier.py predict --image "test_image.jpg" --tta

3) EVAL on validation split:
   python multi_food_classifier.py eval --labels_csv val_labels.csv --images_dir images
"""

import argparse
import json
import os
import sys
from typing import List, Dict, Tuple
from collections import Counter
import numpy as np
import pandas as pd
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------
# GLOBAL SETTINGS
# -----------------------------
IMG_SIZE = 224
BATCH_SIZE = 16
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE
THRESHOLD = 0.5  # Probability threshold for multi-label prediction


# -----------------------------
# UTILITIES
# -----------------------------
def debug_class_mapping(class_names: List[str]):
    print("[DEBUG] Class index mapping:")
    for i, name in enumerate(class_names):
        print(f"  {i}: {name}")


def create_csv_from_directory(data_dir: str, output_csv: str) -> str:
    """
    Convert directory structure to CSV format for multi-label training.
    For single-label datasets, each image will have one label.
    """
    if not os.path.isdir(data_dir):
        print(f"[ERROR] data_dir does not exist: {data_dir}")
        sys.exit(1)
    
    classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    if not classes:
        print(f"[ERROR] No class directories found in {data_dir}")
        sys.exit(1)
    
    rows = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
    
    for cls in classes:
        cls_dir = os.path.join(data_dir, cls)
        for fname in os.listdir(cls_dir):
            if os.path.splitext(fname.lower())[1] in exts:
                img_path = os.path.join(cls_dir, fname)
                rows.append({"image_path": img_path, "labels": cls})
    
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"[INFO] Created CSV with {len(df)} images from directory structure")
    print(f"[INFO] Saved to: {output_csv}")
    return output_csv


def load_multilabel_data(csv_path: str, images_dir: str = None) -> Tuple[List[str], List[List[str]], List[str]]:
    """
    Load multi-label data from CSV.
    Returns: (image_paths, label_lists, all_unique_classes)
    """
    if not os.path.isfile(csv_path):
        print(f"[ERROR] CSV file not found: {csv_path}")
        sys.exit(1)
    
    df = pd.read_csv(csv_path)
    if "image_path" not in df.columns or "labels" not in df.columns:
        print(f"[ERROR] CSV must have 'image_path' and 'labels' columns")
        sys.exit(1)
    
    image_paths = []
    label_lists = []
    all_labels = set()
    
    for _, row in df.iterrows():
        img_path = row["image_path"]
        if images_dir:
            img_path = os.path.join(images_dir, os.path.basename(img_path))
        
        if not os.path.isfile(img_path):
            print(f"[WARNING] Image not found: {img_path}, skipping...")
            continue
        
        # Parse labels (comma-separated or single label)
        labels_str = str(row["labels"]).strip()
        labels = [l.strip() for l in labels_str.split(",") if l.strip()]
        
        if not labels:
            continue
        
        image_paths.append(img_path)
        label_lists.append(labels)
        all_labels.update(labels)
    
    all_classes = sorted(list(all_labels))
    print(f"[INFO] Loaded {len(image_paths)} images with {len(all_classes)} unique classes")
    print(f"[INFO] Classes: {all_classes}")
    
    return image_paths, label_lists, all_classes


# -----------------------------
# DATA PIPELINE
# -----------------------------
def create_multilabel_dataset(image_paths: List[str], label_lists: List[List[str]], 
                              class_names: List[str], shuffle: bool = True):
    """Create a tf.data.Dataset for multi-label classification."""
    
    # Create label encoder
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    # Convert to multi-hot encoding
    def encode_labels(label_list):
        encoding = np.zeros(len(class_names), dtype=np.float32)
        for label in label_list:
            if label in class_to_idx:
                encoding[class_to_idx[label]] = 1.0
        return encoding
    
    multi_hot_labels = np.array([encode_labels(labels) for labels in label_lists])
    
    # Create dataset
    def load_and_preprocess_image(img_path):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        return img
    
    paths_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    images_ds = paths_ds.map(load_and_preprocess_image, num_parallel_calls=AUTOTUNE)
    labels_ds = tf.data.Dataset.from_tensor_slices(multi_hot_labels)
    
    dataset = tf.data.Dataset.zip((images_ds, labels_ds))
    
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(image_paths), seed=SEED)
    
    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.cache().prefetch(AUTOTUNE)
    
    return dataset


def build_datasets_from_csv(csv_path: str, images_dir: str = None, val_split: float = 0.2):
    """Build train/val datasets from CSV file."""
    image_paths, label_lists, class_names = load_multilabel_data(csv_path, images_dir)
    
    # Split into train/val
    n_samples = len(image_paths)
    indices = np.arange(n_samples)
    np.random.seed(SEED)
    np.random.shuffle(indices)
    
    split_idx = int(n_samples * (1 - val_split))
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]
    
    train_paths = [image_paths[i] for i in train_indices]
    train_labels = [label_lists[i] for i in train_indices]
    val_paths = [image_paths[i] for i in val_indices]
    val_labels = [label_lists[i] for i in val_indices]
    
    print(f"[INFO] Train samples: {len(train_paths)}, Val samples: {len(val_paths)}")
    
    train_ds = create_multilabel_dataset(train_paths, train_labels, class_names, shuffle=True)
    val_ds = create_multilabel_dataset(val_paths, val_labels, class_names, shuffle=False)
    
    return train_ds, val_ds, class_names


def build_datasets_from_directory(data_dir: str):
    """Build datasets from directory structure (converts to single-label multi-label format)."""
    temp_csv = "temp_train_labels.csv"
    csv_path = create_csv_from_directory(data_dir, temp_csv)
    return build_datasets_from_csv(csv_path, images_dir=None)


# -----------------------------
# MODEL CREATION
# -----------------------------
def build_multilabel_model(num_classes: int) -> tf.keras.Model:
    """
    Build a MobileNetV2 classifier for MULTI-LABEL classification.
    Key difference: uses sigmoid activation instead of softmax.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ],
        name="augmentation",
    )
    
    # MobileNetV2 preprocessing: x/127.5 - 1
    preprocess_layer = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="preprocess_mobilenetv2")
    
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = preprocess_layer(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    # SIGMOID for multi-label (each class is independent)
    outputs = layers.Dense(num_classes, activation="sigmoid")(x)
    
    model = models.Model(inputs, outputs, name="multi_food_classifier")
    return model


def get_backbone(model: tf.keras.Model):
    """Return the MobileNetV2 backbone from the assembled model."""
    for l in model.layers:
        if isinstance(l, tf.keras.Model) and ("MobileNetV2" in l.name or "mobilenetv2" in l.name):
            return l
    for name in ("MobilenetV2", "mobilenetv2_1.00_224"):
        try:
            return model.get_layer(name)
        except Exception:
            pass
    return None


# -----------------------------
# TRAINING
# -----------------------------
def train(data_source: str, epochs: int, out_model_path: str, labels_path: str, 
          use_csv: bool = False, images_dir: str = None):
    """
    Train multi-label food classifier.
    
    Args:
        data_source: Either data_dir (directory) or CSV path
        use_csv: If True, data_source is a CSV file
        images_dir: Base directory for images (used with CSV)
    """
    if use_csv:
        train_ds, val_ds, class_names = build_datasets_from_csv(data_source, images_dir)
    else:
        train_ds, val_ds, class_names = build_datasets_from_directory(data_source)
    
    num_classes = len(class_names)
    model = build_multilabel_model(num_classes)
    
    debug_class_mapping(class_names)
    
    # Stage 1: Train top layers
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.BinaryCrossentropy(),  # Multi-label loss
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name='accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
    
    print("\n[INFO] Stage 1/2: Training top layers...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(1, epochs // 2),
    )
    
    # Stage 2: Fine-tune backbone
    backbone = get_backbone(model)
    if backbone is not None:
        backbone.trainable = True
        if hasattr(backbone, "layers") and len(backbone.layers) > 60:
            for l in backbone.layers[:-60]:
                l.trainable = False
    else:
        for l in model.layers[-80:]:
            l.trainable = True
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name='accuracy'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ],
    )
    
    print("\n[INFO] Stage 2/2: Fine-tuning with low LR...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs - max(1, epochs // 2),
    )
    
    # Save model and labels
    model.save(out_model_path)
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    
    print(f"\n✅ Multi-label model saved at: {out_model_path}")
    print(f"✅ Class labels saved at: {labels_path}")
    print(f"Classes: {class_names}")


# -----------------------------
# LOAD LABELS
# -----------------------------
def load_labels(labels_path: str) -> List[str]:
    if not os.path.isfile(labels_path):
        print(f"[ERROR] Labels file not found: {labels_path}")
        sys.exit(1)
    with open(labels_path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# PREDICT + TTA (Multi-label)
# -----------------------------
def _predict_one(model: tf.keras.Model, pil_img) -> np.ndarray:
    """Predict probabilities for each class independently."""
    arr = tf.keras.utils.img_to_array(pil_img)
    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0]
    return probs


def _tta_predict(model: tf.keras.Model, pil_img) -> np.ndarray:
    """TTA for multi-label prediction."""
    base = tf.keras.utils.img_to_array(pil_img)
    aug = np.flip(base, axis=1)
    batch = np.stack([base, aug], axis=0)
    probs = model.predict(batch, verbose=0)
    return probs.mean(axis=0)


def predict(image_path: str, model_path: str, labels_path: str, 
            threshold: float = THRESHOLD, tta: bool = False, show_all: bool = False):
    """
    Predict multiple foods in an image.
    
    Args:
        threshold: Probability threshold for positive prediction
        show_all: If True, show all classes with their probabilities
    """
    if not os.path.isfile(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)
    
    model = tf.keras.models.load_model(model_path)
    class_names = load_labels(labels_path)
    print(f"[INFO] Loaded multi-label model: {model_path}")
    print(f"[INFO] Detection threshold: {threshold}")
    debug_class_mapping(class_names)
    
    img = tf.keras.utils.load_img(image_path, target_size=(IMG_SIZE, IMG_SIZE))
    probs = _tta_predict(model, img) if tta else _predict_one(model, img)
    
    # Get predictions above threshold
    detected_indices = np.where(probs >= threshold)[0]
    
    print("\n" + "="*50)
    print("MULTI-FOOD DETECTION RESULTS")
    print("="*50)
    
    if len(detected_indices) == 0:
        print(f"❌ No food detected above threshold {threshold}")
        print("\nTop probabilities (below threshold):")
        top_indices = probs.argsort()[-3:][::-1]
        for idx in top_indices:
            print(f"  {class_names[idx]:15s}  prob={probs[idx]:.3f}")
    else:
        print(f"✅ Detected {len(detected_indices)} food item(s):\n")
        
        # Sort detected foods by probability
        sorted_detected = sorted(detected_indices, key=lambda i: probs[i], reverse=True)
        
        calories_info = {
            "aloo_paratha": "320 calories per piece",
            "dhokla": "150 calories per 100g",
            "dosa": "168 calories per dosa",
            "idli": "58 calories per idli",
            "malai_kofta": "360 calories per serving (150g)",
            "pizza": "266 calories per slice (100g)",
            "puran_poli": "290 calories per piece",
            "samosa": "262 calories per piece",
            "steak": "271 calories per 100g",
            "coconut_chutney": "90 calories per 2 tbsp",
            "tomato_chutney": "100 calories per 2 tbsp",
            "sambar": "120 calories per 150 ml serving"
        }
        
        for rank, idx in enumerate(sorted_detected, start=1):
            label = class_names[idx]
            confidence = float(probs[idx])
            cal_text = calories_info.get(label.lower(), "Calories info not available")
            
            print(f"{rank}. 🍽️  {label.upper()}")
            print(f"   Confidence: {confidence:.1%}")
            print(f"   🔥 Calories: {cal_text}")
            print()
    
    if show_all:
        print("\n" + "-"*50)
        print("ALL CLASS PROBABILITIES:")
        print("-"*50)
        sorted_indices = probs.argsort()[::-1]
        for idx in sorted_indices:
            marker = "✓" if probs[idx] >= threshold else " "
            print(f"{marker} {class_names[idx]:15s}  prob={probs[idx]:.3f}")


# -----------------------------
# EVALUATION
# -----------------------------
def eval_multilabel(model_path: str, labels_path: str, csv_path: str, images_dir: str = None):
    """Evaluate multi-label model."""
    image_paths, label_lists, _ = load_multilabel_data(csv_path, images_dir)
    class_names = load_labels(labels_path)
    model = tf.keras.models.load_model(model_path)
    
    print(f"[INFO] Evaluating on {len(image_paths)} images...")
    
    # Create dataset
    dataset = create_multilabel_dataset(image_paths, label_lists, class_names, shuffle=False)
    
    # Get predictions
    y_true_list = []
    y_pred_list = []
    
    for batch_imgs, batch_labels in dataset:
        preds = model.predict(batch_imgs, verbose=0)
        y_true_list.append(batch_labels.numpy())
        y_pred_list.append((preds >= THRESHOLD).astype(np.float32))
    
    y_true = np.vstack(y_true_list)
    y_pred = np.vstack(y_pred_list)
    
    # Calculate metrics
    accuracy = (y_true == y_pred).mean()
    precision = tf.keras.metrics.Precision()
    recall = tf.keras.metrics.Recall()
    
    precision.update_state(y_true, y_pred)
    recall.update_state(y_true, y_pred)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Overall Accuracy: {accuracy:.3f}")
    print(f"Precision: {precision.result().numpy():.3f}")
    print(f"Recall: {recall.result().numpy():.3f}")
    
    # Per-class metrics
    print("\nPer-class metrics:")
    print(f"{'Class':<15} {'Support':>8} {'Precision':>10} {'Recall':>10}")
    print("-"*50)
    
    for i, name in enumerate(class_names):
        true_positives = ((y_true[:, i] == 1) & (y_pred[:, i] == 1)).sum()
        false_positives = ((y_true[:, i] == 0) & (y_pred[:, i] == 1)).sum()
        false_negatives = ((y_true[:, i] == 1) & (y_pred[:, i] == 0)).sum()
        support = (y_true[:, i] == 1).sum()
        
        prec = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        rec = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        
        print(f"{name:<15} {support:>8} {prec:>10.3f} {rec:>10.3f}")


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Multi-label food image classifier")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # TRAIN
    p_train = subparsers.add_parser("train", help="Train the multi-label model")
    train_group = p_train.add_mutually_exclusive_group(required=True)
    train_group.add_argument("--data_dir", type=str, help="Directory with class subdirectories")
    train_group.add_argument("--labels_csv", type=str, help="CSV file with image_path,labels columns")
    p_train.add_argument("--images_dir", type=str, help="Base directory for images (used with CSV)")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--model_path", type=str, default="multi_food_model.keras")
    p_train.add_argument("--labels_path", type=str, default="multi_class_names.json")
    
    # PREDICT
    p_pred = subparsers.add_parser("predict", help="Predict multiple foods in an image")
    p_pred.add_argument("--image", type=str, required=True)
    p_pred.add_argument("--model_path", type=str, default="multi_food_model.keras")
    p_pred.add_argument("--labels_path", type=str, default="multi_class_names.json")
    p_pred.add_argument("--threshold", type=float, default=THRESHOLD, help="Detection threshold (0-1)")
    p_pred.add_argument("--tta", action="store_true", help="Enable test-time augmentation")
    p_pred.add_argument("--show_all", action="store_true", help="Show all class probabilities")
    
    # EVAL
    p_eval = subparsers.add_parser("eval", help="Evaluate on validation data")
    p_eval.add_argument("--labels_csv", type=str, required=True, help="CSV file with validation data")
    p_eval.add_argument("--images_dir", type=str, help="Base directory for images")
    p_eval.add_argument("--model_path", type=str, default="multi_food_model.keras")
    p_eval.add_argument("--labels_path", type=str, default="multi_class_names.json")
    
    return parser.parse_args()


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    args = parse_args()
    print(f"[INFO] Command: {args.command}")
    
    if args.command == "train":
        if args.data_dir:
            train(
                data_source=args.data_dir,
                epochs=args.epochs,
                out_model_path=args.model_path,
                labels_path=args.labels_path,
                use_csv=False,
            )
        else:
            train(
                data_source=args.labels_csv,
                epochs=args.epochs,
                out_model_path=args.model_path,
                labels_path=args.labels_path,
                use_csv=True,
                images_dir=args.images_dir,
            )
    
    elif args.command == "predict":
        predict(
            image_path=args.image,
            model_path=args.model_path,
            labels_path=args.labels_path,
            threshold=args.threshold,
            tta=args.tta,
            show_all=args.show_all,
        )
    
    elif args.command == "eval":
        eval_multilabel(
            model_path=args.model_path,
            labels_path=args.labels_path,
            csv_path=args.labels_csv,
            images_dir=args.images_dir,
        )
    
    else:
        print("Unknown command. Use 'train', 'predict', or 'eval'.")
        sys.exit(1)

