"""
evaluate.py
-----------
Model evaluation module.
Implements Chapter 3 evaluation strategy:
  - Accuracy metric
  - Confusion matrix analysis
  - Per-class precision, recall, F1-score
  - Loss curves
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, top_k_accuracy_score,
)
from pathlib import Path

from src.utils.data_loader import CLASS_NAMES, NUM_CLASSES


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray,
                   y_test_enc: np.ndarray) -> dict:
    """
    Evaluate the trained CNN model.
    Returns a dict of metrics: loss, accuracy, top5_accuracy.
    """
    loss, acc = model.evaluate(X_test, y_test_enc, verbose=0)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    top5_acc = top_k_accuracy_score(y_test, y_pred_probs, k=5,
                                     labels=list(range(NUM_CLASSES)))

    print(f"\n{'='*50}")
    print(f"  Test Loss     : {loss:.4f}")
    print(f"  Test Accuracy : {acc * 100:.2f}%")
    print(f"  Top-5 Accuracy: {top5_acc * 100:.2f}%")
    print(f"{'='*50}\n")

    print("Classification Report:")
    labels = list(range(NUM_CLASSES))
    target_names = [CLASS_NAMES.get(i, str(i)) for i in labels]
    print(classification_report(y_test, y_pred, labels=labels,
                                 target_names=target_names, zero_division=0))

    return {
        'loss': loss,
        'accuracy': acc,
        'top5_accuracy': top5_acc,
        'y_pred': y_pred,
        'y_pred_probs': y_pred_probs,
    }


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           save_path: str = 'results/confusion_matrix.png',
                           figsize: tuple = (20, 18)) -> None:
    """
    Plot and save confusion matrix.
    Chapter 3 requires confusion matrix analysis for evaluation.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    # Normalise to percentage
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(cm_norm, annot=False, fmt='.0%', cmap='Blues',
                xticklabels=range(NUM_CLASSES),
                yticklabels=range(NUM_CLASSES), ax=ax)
    ax.set_title('Normalised Confusion Matrix — Traffic Sign Recognition CNN',
                 fontsize=14, pad=15)
    ax.set_xlabel('Predicted Class', fontsize=12)
    ax.set_ylabel('True Class', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_training_history(history, save_dir: str = 'results/') -> None:
    """Plot training and validation accuracy/loss curves."""
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    hist = history.history

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(hist['accuracy'], label='Train Accuracy', color='royalblue')
    axes[0].plot(hist['val_accuracy'], label='Val Accuracy', color='tomato')
    axes[0].set_title('Model Accuracy', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(hist['loss'], label='Train Loss', color='royalblue')
    axes[1].plot(hist['val_loss'], label='Val Loss', color='tomato')
    axes[1].set_title('Model Loss', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('CNN Training History — Traffic Sign Recognition', fontsize=14)
    plt.tight_layout()
    save_path = Path(save_dir) / 'training_history.png'
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history saved to {save_path}")


def plot_sample_predictions(model, X_test: np.ndarray, y_test: np.ndarray,
                             n_samples: int = 16,
                             save_path: str = 'results/sample_predictions.png') -> None:
    """Show a grid of sample predictions with true/predicted labels."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    imgs = X_test[indices]
    true_labels = y_test[indices]

    preds = model.predict(imgs, verbose=0)
    pred_labels = np.argmax(preds, axis=1)
    confidences = np.max(preds, axis=1)

    rows = n_samples // 4
    fig, axes = plt.subplots(rows, 4, figsize=(16, rows * 4))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        ax.imshow(imgs[i])
        correct = pred_labels[i] == true_labels[i]
        color = 'green' if correct else 'red'
        true_name = CLASS_NAMES.get(true_labels[i], str(true_labels[i]))
        pred_name = CLASS_NAMES.get(pred_labels[i], str(pred_labels[i]))
        ax.set_title(
            f"True: {true_name[:20]}\nPred: {pred_name[:20]} ({confidences[i]:.1%})",
            fontsize=8, color=color
        )
        ax.axis('off')

    plt.suptitle('Sample Predictions (Green=Correct, Red=Wrong)', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Sample predictions saved to {save_path}")
