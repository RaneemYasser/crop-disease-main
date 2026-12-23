
"""Dataset loading and augmentation pipelines."""

from __future__ import annotations

import json
from typing import Tuple

import tensorflow as tf
import config


def _check_dir(path) -> None:
    if not path.exists() or not any(path.iterdir()):
        raise FileNotFoundError(
            f"Dataset directory '{path}' is missing or empty. "
            "Please prepare the dataset first."
        )


def load_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Load training and validation datasets."""

    _check_dir(config.TRAIN_DIR)
    _check_dir(config.VAL_DIR)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.TRAIN_DIR,
        labels="inferred",
        label_mode="int",
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        seed=config.SEED,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        config.VAL_DIR,
        labels="inferred",
        label_mode="int",
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        seed=config.SEED,
    )

    class_names = list(train_ds.class_names)

    # Prefetch a single batch to reduce memory usage.
    train_ds = train_ds.prefetch(1)
    val_ds = val_ds.prefetch(1)

    return train_ds, val_ds, class_names


def build_augmentation() -> tf.keras.Sequential:
    """Return a data-augmentation block for leaf images."""

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip(
                "horizontal_and_vertical", seed=config.SEED
            ),
            tf.keras.layers.RandomRotation(0.2, seed=config.SEED),
            tf.keras.layers.RandomZoom(0.2, seed=config.SEED),
            tf.keras.layers.RandomContrast(0.2, seed=config.SEED),
        ],
        name="data_augmentation",
    )


def save_class_names(class_names: list[str]) -> None:
    """Save class names for prediction."""

    config.ensure_dirs()

    with open(config.CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)


def load_class_names() -> list[str]:
    """Load saved class names."""

    if not config.CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found at '{config.CLASS_NAMES_PATH}'. "
            "Train the model first with `python -m src.train`."
        )

    with open(config.CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
