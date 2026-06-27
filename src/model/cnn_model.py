"""
cnn_model.py
------------
Convolutional Neural Network for Traffic Sign Recognition.
Implements Chapter 3 (Section 3.1 Methodology):
  - CNN with convolution + pooling layers for automatic feature extraction
    (edges, shapes, colors)
  - Fully connected layers for classification into 43 GTSRB categories
  - Trained using labeled data

Architecture follows a LeNet-inspired multi-scale design shown effective
on GTSRB (Sermanet & LeCun, 2011), enhanced with BatchNormalization and
Dropout for improved generalisation.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.regularizers import l2

from src.utils.data_loader import NUM_CLASSES, IMG_SIZE


def build_cnn_model(input_shape: tuple = (IMG_SIZE, IMG_SIZE, 3),
                    num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    Build the CNN model architecture as per Chapter 3 specs.

    Layer structure:
      Block 1: Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU → MaxPool → Dropout
      Block 2: Conv2D(64) → BN → ReLU → Conv2D(64) → BN → ReLU → MaxPool → Dropout
      Block 3: Conv2D(128) → BN → ReLU → MaxPool → Dropout
      Flatten → Dense(512) → BN → ReLU → Dropout → Dense(num_classes, softmax)

    The CNN automatically extracts features (edges, shapes, colors) through
    convolution layers — as described in Chapter 3, Section 3.1.
    """
    inp = layers.Input(shape=input_shape, name='input_image')

    # ── Block 1 ───────────────────────────────────────────────────────────────
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(1e-4), name='conv1_1')(inp)
    x = layers.BatchNormalization(name='bn1_1')(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same', kernel_regularizer=l2(1e-4), name='conv1_2')(x)
    x = layers.BatchNormalization(name='bn1_2')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2), name='pool1')(x)
    x = layers.Dropout(0.25, name='drop1')(x)

    # ── Block 2 ───────────────────────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(1e-4), name='conv2_1')(x)
    x = layers.BatchNormalization(name='bn2_1')(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same', kernel_regularizer=l2(1e-4), name='conv2_2')(x)
    x = layers.BatchNormalization(name='bn2_2')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2), name='pool2')(x)
    x = layers.Dropout(0.25, name='drop2')(x)

    # ── Block 3 ───────────────────────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding='same', kernel_regularizer=l2(1e-4), name='conv3_1')(x)
    x = layers.BatchNormalization(name='bn3_1')(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2), name='pool3')(x)
    x = layers.Dropout(0.25, name='drop3')(x)

    # ── Classifier Head ───────────────────────────────────────────────────────
    x = layers.Flatten(name='flatten')(x)
    x = layers.Dense(512, kernel_regularizer=l2(1e-4), name='fc1')(x)
    x = layers.BatchNormalization(name='bn_fc1')(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5, name='drop_fc')(x)
    out = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    model = models.Model(inputs=inp, outputs=out, name='TrafficSignCNN')
    return model


def compile_model(model: tf.keras.Model,
                  learning_rate: float = 0.001) -> tf.keras.Model:
    """Compile with Adam optimiser, categorical cross-entropy loss."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def get_callbacks(model_save_path: str = 'models/best_model.h5') -> list:
    """
    Training callbacks:
      - ModelCheckpoint: save best validation accuracy model
      - EarlyStopping: halt when val_accuracy stops improving
      - ReduceLROnPlateau: reduce LR when val_loss plateaus
    """
    import os
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_model(model, X_train, y_train_enc, X_val, y_val_enc,
                augment_gen=None, epochs: int = 50, batch_size: int = 64,
                model_save_path: str = 'models/best_model.h5'):
    """
    Train the CNN model.
    Dataset split: training set / validation set as per Chapter 3, Section 3.1.
    """
    cb = get_callbacks(model_save_path)

    if augment_gen is not None:
        history = model.fit(
            augment_gen.flow(X_train, y_train_enc, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            validation_data=(X_val, y_val_enc),
            epochs=epochs,
            callbacks=cb,
        )
    else:
        history = model.fit(
            X_train, y_train_enc,
            batch_size=batch_size,
            validation_data=(X_val, y_val_enc),
            epochs=epochs,
            callbacks=cb,
        )
    return history


def load_trained_model(model_path: str) -> tf.keras.Model:
    """Load a saved model from disk."""
    return tf.keras.models.load_model(model_path)


def predict_single(model: tf.keras.Model,
                   img: np.ndarray) -> tuple:
    """
    Run inference on a single preprocessed image.
    Returns (class_id, confidence_score).
    """
    if img.ndim == 3:
        img = np.expand_dims(img, axis=0)
    probs = model.predict(img, verbose=0)[0]
    class_id = int(np.argmax(probs))
    confidence = float(probs[class_id])
    return class_id, confidence, probs
