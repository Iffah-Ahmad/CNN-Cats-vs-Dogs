
import tensorflow as tf

from tensorflow.keras import layers, models

from src.data.preprocessing import (
    IMAGE_SIZE,
    get_data_augmentation
)


def build_cnn_model():

    model = models.Sequential([

        # Input layer
        layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),

        # Data augmentation
        get_data_augmentation(),

        # Convolution Block 1
        layers.Conv2D(
            32, (3, 3),
            padding="same",
            use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Convolution Block 2
        layers.Conv2D(
            64, (3, 3),
            padding="same",
            use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Convolution Block 3
        layers.Conv2D(
            128, (3, 3),
            padding="same",
            use_bias=False
        ),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Classification head
        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),

        layers.Dropout(0.4),

        # Binary classification output
        layers.Dense(1, activation="sigmoid")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn_model()
    model.summary()
