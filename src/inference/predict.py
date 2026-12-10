
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best_tensorboard.keras"

IMAGE_SIZE = (128, 128)

CLASS_NAMES = ["Cat", "Dog"]

THRESHOLD = 0.5


def load_model():
    """Load the trained Cats vs Dogs model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


def preprocess_image(image_path):
    """Load and preprocess an image for prediction."""

    image = Image.open(image_path).convert("RGB")

    resized_image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    # Normalize pixels to [0, 1]
    image_array = image_array / 255.0

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array, image


def predict_image(image_path, model, show_image=True):
    """Predict whether an image contains a cat or dog."""

    image_array, original_image = preprocess_image(image_path)

    prediction = model.predict(image_array, verbose=0)

    probability = float(prediction[0][0])

    if probability >= THRESHOLD:
        predicted_class = "Dog"
        confidence = probability * 100
    else:
        predicted_class = "Cat"
        confidence = (1 - probability) * 100

    print("\nPrediction Results")
    print("------------------")
    print(f"Image: {image_path}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")

    if show_image:
        plt.figure(figsize=(6, 6))
        plt.imshow(original_image)
        plt.title(
            f"{predicted_class} ({confidence:.2f}%)"
        )
        plt.axis("off")
        plt.show()

    return predicted_class, confidence


if __name__ == "__main__":

    model = load_model()

    image_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "cats_and_dogs_filtered"
        / "test"
        / "dogs"
    )

    image_files = list(image_path.glob("*"))

    if not image_files:
        raise FileNotFoundError(
            f"No images found in {image_path}"
        )

    predict_image(image_files[0], model)
