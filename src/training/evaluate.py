
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

from src.data.preprocessing import load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_tensorboard.keras"


def evaluate_model():

    _, _, test_ds, class_names = load_datasets()

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating Experiment 3...\n")

    test_loss, test_accuracy = model.evaluate(test_ds)

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Collect actual labels
    actual_labels = np.concatenate([
        labels.numpy().flatten()
        for images, labels in test_ds
    ]).astype(int)

    # Generate predictions
    predictions = model.predict(test_ds).flatten()

    predicted_labels = (predictions >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(actual_labels, predicted_labels)

    print("\nConfusion Matrix:")
    print(cm)

    # Classification report
    print("\nClassification Report:")

    print(classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names,
        zero_division=0
    ))

    # Error analysis: collect misclassified images
    misclassified_images = []
    misclassified_actual = []
    misclassified_predicted = []
    misclassified_confidence = []

    index = 0

    for images, labels in test_ds:

        batch_labels = labels.numpy().flatten().astype(int)
        batch_size = len(batch_labels)

        batch_predictions = predicted_labels[index:index + batch_size]
        batch_confidences = predictions[index:index + batch_size]

        for i in range(batch_size):

            if batch_labels[i] != batch_predictions[i]:

                misclassified_images.append(images[i].numpy())
                misclassified_actual.append(batch_labels[i])
                misclassified_predicted.append(batch_predictions[i])

                confidence = (
                    batch_confidences[i]
                    if batch_predictions[i] == 1
                    else 1 - batch_confidences[i]
                )

                misclassified_confidence.append(confidence)

        index += batch_size

    print(f"\nTotal misclassified images: {len(misclassified_images)}")

    # Display first 16 errors
    num_images = min(16, len(misclassified_images))

    if num_images == 0:
        print("No misclassified images found.")
        return

    plt.figure(figsize=(14, 12))

    for i in range(num_images):

        plt.subplot(4, 4, i + 1)

        plt.imshow(misclassified_images[i])

        actual = class_names[misclassified_actual[i]]
        predicted = class_names[misclassified_predicted[i]]
        confidence = misclassified_confidence[i] * 100

        plt.title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence:.1f}%",
            fontsize=9
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate_model()
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report

from src.data.preprocessing import load_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_tensorboard.keras"


def evaluate_model():

    _, _, test_ds, class_names = load_datasets()

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nEvaluating Experiment 3...\n")

    test_loss, test_accuracy = model.evaluate(test_ds)

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Collect actual labels
    actual_labels = np.concatenate([
        labels.numpy().flatten()
        for images, labels in test_ds
    ]).astype(int)

    # Generate predictions
    predictions = model.predict(test_ds).flatten()

    predicted_labels = (predictions >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(actual_labels, predicted_labels)

    print("\nConfusion Matrix:")
    print(cm)

    # Classification report
    print("\nClassification Report:")

    print(classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names,
        zero_division=0
    ))

    # Error analysis: collect misclassified images
    misclassified_images = []
    misclassified_actual = []
    misclassified_predicted = []
    misclassified_confidence = []

    index = 0

    for images, labels in test_ds:

        batch_labels = labels.numpy().flatten().astype(int)
        batch_size = len(batch_labels)

        batch_predictions = predicted_labels[index:index + batch_size]
        batch_confidences = predictions[index:index + batch_size]

        for i in range(batch_size):

            if batch_labels[i] != batch_predictions[i]:

                misclassified_images.append(images[i].numpy())
                misclassified_actual.append(batch_labels[i])
                misclassified_predicted.append(batch_predictions[i])

                confidence = (
                    batch_confidences[i]
                    if batch_predictions[i] == 1
                    else 1 - batch_confidences[i]
                )

                misclassified_confidence.append(confidence)

        index += batch_size

    print(f"\nTotal misclassified images: {len(misclassified_images)}")

    # Select 8 errors from each actual class
    cat_errors = [
        i for i, label in enumerate(misclassified_actual)
        if label == 0
    ][:8]

    dog_errors = [
        i for i, label in enumerate(misclassified_actual)
        if label == 1
    ][:8]

    selected_indices = cat_errors + dog_errors
    num_images = len(selected_indices)

    if num_images == 0:
        print("No misclassified images found.")
        return

    # Display selected errors
    plt.figure(figsize=(14, 12))

    for i, idx in enumerate(selected_indices):

        plt.subplot(4, 4, i + 1)

        plt.imshow(misclassified_images[idx])

        actual = class_names[misclassified_actual[idx]]
        predicted = class_names[misclassified_predicted[idx]]
        confidence = misclassified_confidence[idx] * 100

        plt.title(
            f"Actual: {actual}\n"
            f"Predicted: {predicted}\n"
            f"Confidence: {confidence:.1f}%",
            fontsize=9
        )

        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    evaluate_model()

