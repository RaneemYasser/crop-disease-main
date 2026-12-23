
from __future__ import annotations

import tensorflow as tf

import config
from src.data_loader import build_augmentation


def build_model(num_classes: int) -> tf.keras.Model:
    inputs = tf.keras.Input(
        shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.CHANNELS)
    )

    x = build_augmentation()(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(config.IMG_HEIGHT, config.IMG_WIDTH, config.CHANNELS),
        include_top=False,
        weights="imagenet",
        name="mobilenetv2_base",
    )

    base_model.trainable = False

    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(config.DROPOUT_RATE)(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="predictions"
    )(x)

    return tf.keras.Model(inputs, outputs, name="crop_disease_classifier")


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    return model.get_layer("mobilenetv2_base")


def compile_for_head(model: tf.keras.Model) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.HEAD_LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )


def compile_for_fine_tune(model: tf.keras.Model) -> None:
    base_model = get_base_model(model)
    base_model.trainable = True

    for layer in base_model.layers[:config.FINE_TUNE_AT]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.FINE_TUNE_LEARNING_RATE
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
