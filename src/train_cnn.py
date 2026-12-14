"""
train_cnn.py
Model 2: a small Convolutional Neural Network (TensorFlow / Keras).

The architecture is fixed in EXPERIMENT_PLAN.md (no architecture search).
Trained once per seed (42, 123, 2026) with early stopping on validation loss.
The test set is NOT touched here.

Run:  python src/train_cnn.py            (all seeds)
      python src/train_cnn.py 42         (one seed)
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import f1_score, accuracy_score

from config import (PROCESSED_DIR, MODELS_DIR, TABLES_DIR, LOGS_DIR, IMAGE_SIZE, NUM_CLASSES,
                    MODEL_SEEDS, CNN_BATCH_SIZE, CNN_MAX_EPOCHS, CNN_LEARNING_RATE,
                    CNN_EARLY_STOP_PATIENCE)


def build_cnn():
    """Two convolution blocks + a small classifier head."""
    model = keras.Sequential([
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
        # block 1: learns simple patterns (edges, colour blobs)
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),            # 32x32 -> 16x16
        # block 2: combines them into larger shapes (circles, triangles, digits)
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=2),            # 16x16 -> 8x8
        # classifier head
        layers.Flatten(),                            # 8*8*64 = 4096 numbers
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),                         # randomly drop 50% during training
        layers.Dense(NUM_CLASSES, activation="softmax"),  # 43 probabilities
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=CNN_LEARNING_RATE),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def train_one_seed(seed, X_train, y_train, X_val, y_val):
    keras.utils.set_random_seed(seed)        # same seed -> same initial weights & shuffling
    model = build_cnn()
    checkpoint_path = MODELS_DIR / f"cnn_seed{seed}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=CNN_EARLY_STOP_PATIENCE,
                                      restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(LOGS_DIR / f"cnn_seed{seed}_history.csv"),
    ]
    start = time.time()
    history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                        epochs=CNN_MAX_EPOCHS, batch_size=CNN_BATCH_SIZE,
                        callbacks=callbacks, verbose=2)
    seconds = time.time() - start

    best_model = keras.models.load_model(checkpoint_path)
    val_pred = np.argmax(best_model.predict(X_val, verbose=0), axis=1)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    return {"seed": seed,
            "val_macro_f1": f1_score(y_val, val_pred, average="macro"),
            "val_accuracy": accuracy_score(y_val, val_pred),
            "epochs_run": len(history.history["loss"]), "best_epoch": best_epoch,
            "train_seconds": seconds}, model


def main():
    MODELS_DIR.mkdir(exist_ok=True); LOGS_DIR.mkdir(exist_ok=True)
    seeds = [int(s) for s in sys.argv[1:]] or MODEL_SEEDS

    data = np.load(PROCESSED_DIR / f"gtsrb_{IMAGE_SIZE}.npz")
    # normalisation: divide by a fixed constant -> nothing is "learned" from any data split
    X_train = data["X_train"].astype("float32") / 255.0
    X_val = data["X_val"].astype("float32") / 255.0
    y_train, y_val = data["y_train"], data["y_val"]

    rows = []
    for seed in seeds:
        row, model = train_one_seed(seed, X_train, y_train, X_val, y_val)
        rows.append(row)
        print(row)
        # save the results after EVERY seed (progress is not lost if the run stops)
        results_file = TABLES_DIR / "cnn_final_validation.csv"
        old = pd.read_csv(results_file) if results_file.exists() else pd.DataFrame()
        if len(old):
            old = old[old["seed"] != seed]
        pd.concat([old, pd.DataFrame([row])]).sort_values("seed").to_csv(results_file, index=False)

    # model summary + configuration (same for every seed)
    lines = []
    model.summary(print_fn=lambda line, **kwargs: lines.append(line))
    (MODELS_DIR / "cnn_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    with open(MODELS_DIR / "cnn_config.json", "w") as f:
        json.dump({"input": f"RGB {IMAGE_SIZE}x{IMAGE_SIZE}, pixels / 255",
                   "layers": "Conv32-Conv32-Pool-Conv64-Conv64-Pool-Flatten-Dense128-Dropout0.5-Dense43",
                   "trainable_parameters": int(model.count_params()),
                   "loss": "sparse_categorical_crossentropy", "optimizer": "Adam",
                   "learning_rate": CNN_LEARNING_RATE, "batch_size": CNN_BATCH_SIZE,
                   "max_epochs": CNN_MAX_EPOCHS,
                   "early_stopping": f"val_loss, patience {CNN_EARLY_STOP_PATIENCE}, restore best",
                   "checkpoint": "best val_loss", "augmentation": "none",
                   "seeds": MODEL_SEEDS,
                   # TensorFlow uses a GPU automatically when one is available (e.g. on Colab)
                   "device": "GPU" if tf.config.list_physical_devices("GPU") else "CPU",
                   "tensorflow": tf.__version__}, f, indent=2)


if __name__ == "__main__":
    main()
