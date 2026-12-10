
import tensorflow as tf
from pathlib import Path

from src.models.cnn_model import build_cnn_model
from src.data.preprocessing import load_datasets


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

EPOCHS = 10


def compile_model():

    model = build_cnn_model()

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model():

    # Load datasets
    train_ds, val_ds, test_ds, class_names = load_datasets()

    print("\nClass names:", class_names)

    # Build and compile model
    model = compile_model()

    # Create model directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Training callbacks
    callbacks = [

        # Stop if validation loss stops improving
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),

        # Save the best model
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_DIR / "best_tensorboard.keras",
            monitor="val_loss",
            save_best_only=True
        ),

        # Reduce learning rate when validation loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001
        )
    ]

    print("\nStarting Experiment 5...\n")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    print("\nTraining completed!")
    print("Best model saved in:", MODEL_DIR / "best_tensorboard.keras")

    return model, history


if __name__ == "__main__":

    model, history = train_model()
