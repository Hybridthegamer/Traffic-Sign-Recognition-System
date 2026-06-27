"""
train.py
--------
Main training script.
Run: python train.py --data_dir data/raw --epochs 50 --batch_size 64
"""

import argparse
import os
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


def parse_args():
    p = argparse.ArgumentParser(description='Train Traffic Sign CNN')
    p.add_argument('--data_dir',    type=str,   default='data/raw',
                   help='Path to GTSRB dataset root')
    p.add_argument('--model_path',  type=str,   default='models/best_model.h5',
                   help='Where to save the best model')
    p.add_argument('--results_dir', type=str,   default='results',
                   help='Directory for plots and metrics')
    p.add_argument('--epochs',      type=int,   default=50)
    p.add_argument('--batch_size',  type=int,   default=64)
    p.add_argument('--lr',          type=float, default=0.001)
    p.add_argument('--augment',     action='store_true', default=True,
                   help='Apply data augmentation')
    p.add_argument('--no_augment',  dest='augment', action='store_false')
    return p.parse_args()


def main():
    args = parse_args()

    # ── Reproducibility ────────────────────────────────────────────────────────
    tf.random.set_seed(42)
    np.random.seed(42)

    # ── Imports (deferred so argparse help works without TF) ──────────────────
    from src.utils.data_loader import (
        load_gtsrb_from_directory, encode_labels,
        get_augmentation_generator, NUM_CLASSES,
    )
    from src.model.cnn_model import build_cnn_model, compile_model, train_model
    from src.model.evaluate import (
        evaluate_model, plot_confusion_matrix,
        plot_training_history, plot_sample_predictions,
    )

    print("\n" + "="*60)
    print("  Smart Traffic Sign Recognition System — Training")
    print("="*60)

    # ── Load data ──────────────────────────────────────────────────────────────
    print(f"\nLoading dataset from: {args.data_dir}")
    X_train, X_val, X_test, y_train, y_val, y_test = load_gtsrb_from_directory(args.data_dir)

    y_train_enc = encode_labels(y_train)
    y_val_enc   = encode_labels(y_val)
    y_test_enc  = encode_labels(y_test)

    # ── Build model ────────────────────────────────────────────────────────────
    print("\nBuilding CNN model...")
    model = build_cnn_model(input_shape=(32, 32, 3), num_classes=NUM_CLASSES)
    model = compile_model(model, learning_rate=args.lr)
    model.summary()

    # ── Augmentation ───────────────────────────────────────────────────────────
    auggen = get_augmentation_generator() if args.augment else None

    # ── Train ──────────────────────────────────────────────────────────────────
    print(f"\nTraining for up to {args.epochs} epochs (batch={args.batch_size})...")
    Path(args.model_path).parent.mkdir(parents=True, exist_ok=True)
    history = train_model(
        model, X_train, y_train_enc, X_val, y_val_enc,
        augment_gen=auggen,
        epochs=args.epochs,
        batch_size=args.batch_size,
        model_save_path=args.model_path,
    )

    # ── Evaluate ───────────────────────────────────────────────────────────────
    print("\nEvaluating on test set...")
    metrics = evaluate_model(model, X_test, y_test, y_test_enc)

    # ── Save plots ─────────────────────────────────────────────────────────────
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    plot_training_history(history, save_dir=args.results_dir)
    plot_confusion_matrix(y_test, metrics['y_pred'],
                          save_path=f"{args.results_dir}/confusion_matrix.png")
    plot_sample_predictions(model, X_test, y_test,
                             save_path=f"{args.results_dir}/sample_predictions.png")

    # ── Save metrics JSON ──────────────────────────────────────────────────────
    metrics_out = {
        'test_loss':      round(float(metrics['loss']), 4),
        'test_accuracy':  round(float(metrics['accuracy']), 4),
        'top5_accuracy':  round(float(metrics['top5_accuracy']), 4),
        'epochs_trained': len(history.history['accuracy']),
    }
    metrics_path = Path(args.results_dir) / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
