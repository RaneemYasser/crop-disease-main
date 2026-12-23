
"""Training entrypoint: two-phase transfer learning + fine-tuning."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

import config
from src.data_loader import load_datasets, save_class_names
from src.model import (
    build_model,
    compile_for_fine_tune,
    compile_for_head,
)


def _plot_history(histories: list) -> None:
    """Save training accuracy and loss curves."""

    acc, val_acc, loss, val_loss = [], [], [], []

    for history in histories:
        acc.extend(history.history.get("accuracy", []))
        val_acc.extend(history.history.get("val_accuracy", []))
        loss.extend(history.history.get("loss", []))
        val_loss.extend(history.history.get("val_loss", []))

    epochs = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, acc, "o-", label="Training")
    ax1.plot(epochs, val_acc, "o-", label="Validation")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(epochs, loss, "o-", label="Training")
    ax2.plot(epochs, val_loss, "o-", label="Validation")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(config.HISTORY_PLOT_PATH, dpi=120)
    plt.close(fig)

    print(f"Training history saved to: {config.HISTORY_PLOT_PATH}")


def train() -> None:

    config.ensure_dirs()
    tf.random.set_seed(config.SEED)

    # 1. Load datasets
    print("\nLoading datasets...")

    train_ds, val_ds, class_names = load_datasets()

    num_classes = len(class_names)

    print(f"\nNumber of classes: {num_classes}")

    for index, class_name in enumerate(class_names):
        print(f"{index}: {class_name}")

    save_class_names(class_names)

    # 2. Build model
    print("\nBuilding MobileNetV2 model...")

    model = build_model(num_classes)
    model.summary()

    # 3. Early stopping callback
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    callbacks = [early_stop]

    histories = []

    # 4. Phase 1: Train classifier head
    print("\n======================================")
    print("PHASE 1: TRAINING CLASSIFIER HEAD")
    print("======================================")

    compile_for_head(model)

    history_head = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.HEAD_EPOCHS,
        callbacks=callbacks,
    )

    histories.append(history_head)

    # 5. Phase 2: Fine-tuning
    if config.FINE_TUNE_EPOCHS > 0:

        print("\n======================================")
        print("PHASE 2: FINE-TUNING MOBILENETV2")
        print("======================================")

        compile_for_fine_tune(model)

        total_epochs = (
            config.HEAD_EPOCHS + config.FINE_TUNE_EPOCHS
        )

        history_fine = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs,
            initial_epoch=len(history_head.history["loss"]),
            callbacks=callbacks,
        )

        histories.append(history_fine)

    # 6. Save final model
    print("\nSaving final model...")

    model.save(str(config.MODEL_PATH))

    print(f"Model saved to: {config.MODEL_PATH}")

    # 7. Save training curves
    _plot_history(histories)

    # 8. Evaluate model
    print("\nEvaluating model...")

    val_loss, val_acc = model.evaluate(val_ds, verbose=1)

    print("\n======================================")
    print("TRAINING COMPLETED")
    print("======================================")

    print(f"Validation Accuracy: {val_acc * 100:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")

    print("\nGenerated files:")
    print(f"1. Model: {config.MODEL_PATH}")
    print(f"2. Class names: {config.CLASS_NAMES_PATH}")
    print(f"3. Training plot: {config.HISTORY_PLOT_PATH}")


if __name__ == "__main__":
    train()
