
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_tensorboard.keras"

TEST_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "cats_and_dogs_filtered"
    / "test"
)

IMAGE_SIZE = (128, 128)
THRESHOLD = 0.5

CLASS_NAMES = ["Cat", "Dog"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cats vs Dogs Classifier",
    page_icon="🐱",
    layout="wide"
)

st.title("🐱 Cats vs Dogs Classifier")

st.write(
    "CNN-powered image classification and evaluation dashboard."
)

st.divider()


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(IMAGE_SIZE)

    image_array = np.array(
        image,
        dtype=np.float32
    )

    # Model already contains Rescaling(1/255).
    # Do not normalize again.

    return image_array


# ==========================================
# PREDICTION
# ==========================================

def predict_batch(model, images):

    image_batch = np.stack(images, axis=0)

    predictions = model.predict(
        image_batch,
        batch_size=32,
        verbose=0
    ).flatten()

    results = []

    for dog_probability in predictions:

        cat_probability = 1.0 - float(dog_probability)

        if dog_probability >= THRESHOLD:
            predicted_class = "Dog"
            confidence = float(dog_probability)
        else:
            predicted_class = "Cat"
            confidence = cat_probability

        results.append({
            "Prediction": predicted_class,
            "Confidence": confidence * 100,
            "Cat Probability": cat_probability * 100,
            "Dog Probability": float(dog_probability) * 100
        })

    return results


# ==========================================
# SINGLE IMAGE PREDICTION
# ==========================================

def single_image_tab(model):

    st.subheader("Single Image Prediction")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        key="single_image"
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Uploaded Image",
            width=350
        )

        if st.button(
            "Classify Image",
            type="primary",
            key="single_predict"
        ):

            image_array = preprocess_image(image)

            results = predict_batch(
                model,
                [image_array]
            )

            result = results[0]

            st.divider()

            st.success(
                f"Prediction: {result['Prediction']}"
            )

            st.metric(
                "Confidence",
                f"{result['Confidence']:.2f}%"
            )

            st.write("Cat Probability")
            st.progress(result["Cat Probability"] / 100)

            st.write(
                f"{result['Cat Probability']:.2f}%"
            )

            st.write("Dog Probability")
            st.progress(result["Dog Probability"] / 100)

            st.write(
                f"{result['Dog Probability']:.2f}%"
            )


# ==========================================
# BATCH IMAGE PREDICTION
# ==========================================

def batch_prediction_tab(model):

    st.subheader("Batch Image Prediction")

    st.write(
        "Upload multiple images to classify them together."
    )

    uploaded_files = st.file_uploader(
        "Choose multiple images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_images"
    )

    if uploaded_files:

        st.info(
            f"{len(uploaded_files)} images uploaded."
        )

        if st.button(
            "Predict All Images",
            type="primary",
            key="batch_predict"
        ):

            images = []

            for file in uploaded_files:
                image = Image.open(file)
                images.append(preprocess_image(image))

            with st.spinner("Classifying images..."):

                results = predict_batch(model, images)

            dataframe = pd.DataFrame(results)

            dataframe.insert(
                0,
                "Image",
                [file.name for file in uploaded_files]
            )

            dataframe["Confidence"] = (
                dataframe["Confidence"].map(
                    lambda x: f"{x:.2f}%"
                )
            )

            dataframe["Cat Probability"] = (
                dataframe["Cat Probability"].map(
                    lambda x: f"{x:.2f}%"
                )
            )

            dataframe["Dog Probability"] = (
                dataframe["Dog Probability"].map(
                    lambda x: f"{x:.2f}%"
                )
            )

            st.success(
                f"Successfully classified {len(results)} images."
            )

            st.dataframe(
                dataframe,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Results CSV",
                dataframe.to_csv(index=False),
                file_name="prediction_results.csv",
                mime="text/csv"
            )


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluation_tab(model):

    st.subheader("Model Evaluation")

    st.write(
        "Evaluate the model using our prepared local test dataset."
    )

    if not TEST_DIR.exists():

        st.error(
            f"Test dataset not found: {TEST_DIR}"
        )
        return

    if st.button(
        "Evaluate Model",
        type="primary",
        key="evaluate_model"
    ):

        image_paths = []
        actual_labels = []

        # cats = 0, dogs = 1

        for class_name, label in [
            ("cats", 0),
            ("dogs", 1)
        ]:

            class_dir = TEST_DIR / class_name

            if not class_dir.exists():
                st.error(
                    f"Missing directory: {class_dir}"
                )
                return

            files = sorted(
                path for path in class_dir.iterdir()
                if path.suffix.lower() in IMAGE_EXTENSIONS
            )

            image_paths.extend(files)
            actual_labels.extend(
                [label] * len(files)
            )

        if not image_paths:
            st.error("No test images found.")
            return

        st.info(
            f"Found {len(image_paths)} test images."
        )

        try:

            with st.spinner(
                "Evaluating all test images..."
            ):

                images = []

                for path in image_paths:
                    with Image.open(path) as image:
                        images.append(
                            preprocess_image(image)
                        )

                results = predict_batch(model, images)

                predicted_labels = [
                    1 if result["Prediction"] == "Dog" else 0
                    for result in results
                ]

                actual_labels = np.array(actual_labels)
                predicted_labels = np.array(predicted_labels)

                accuracy = np.mean(
                    actual_labels == predicted_labels
                )

                cm = confusion_matrix(
                    actual_labels,
                    predicted_labels,
                    labels=[0, 1]
                )

                report = classification_report(
                    actual_labels,
                    predicted_labels,
                    labels=[0, 1],
                    target_names=CLASS_NAMES,
                    output_dict=True,
                    zero_division=0
                )

            st.success("Evaluation completed!")

            # --------------------------
            # Metrics
            # --------------------------

            st.subheader("Evaluation Metrics")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                f"{report['weighted avg']['precision'] * 100:.2f}%"
            )

            col3.metric(
                "Recall",
                f"{report['weighted avg']['recall'] * 100:.2f}%"
            )

            col4.metric(
                "F1-Score",
                f"{report['weighted avg']['f1-score'] * 100:.2f}%"
            )

            # --------------------------
            # Classification Report
            # --------------------------

            st.subheader("Classification Report")

            report_df = pd.DataFrame(
                report
            ).transpose()

            st.dataframe(
                report_df.round(4),
                use_container_width=True
            )

            # --------------------------
            # Confusion Matrix
            # --------------------------

            st.subheader("Confusion Matrix")

            fig, ax = plt.subplots(figsize=(6, 5))

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=CLASS_NAMES
            )

            display.plot(
                ax=ax,
                values_format="d",
                colorbar=False
            )

            ax.set_title("Cats vs Dogs Confusion Matrix")

            st.pyplot(fig)

            plt.close(fig)

            # --------------------------
            # Misclassified Images
            # --------------------------

            st.subheader("Misclassified Images")

            wrong_indices = np.where(
                actual_labels != predicted_labels
            )[0]

            st.write(
                f"Total misclassified images: {len(wrong_indices)}"
            )

            if len(wrong_indices) > 0:

                with st.expander(
                    "View misclassified images"
                ):

                    for idx in wrong_indices[:20]:

                        actual = CLASS_NAMES[
                            actual_labels[idx]
                        ]

                        predicted = CLASS_NAMES[
                            predicted_labels[idx]
                        ]

                        col1, col2 = st.columns([1, 2])

                        with col1:
                            st.image(
                                str(image_paths[idx]),
                                width=130
                            )

                        with col2:
                            st.write(
                                f"**Image:** {image_paths[idx].name}"
                            )

                            st.write(
                                f"Actual: {actual}"
                            )

                            st.write(
                                f"Predicted: {predicted}"
                            )

                            st.write(
                                f"Confidence: "
                                f"{results[idx]['Confidence']:.2f}%"
                            )

                        st.divider()

            # --------------------------
            # Download Results
            # --------------------------

            evaluation_df = pd.DataFrame({
                "Image": [
                    path.name for path in image_paths
                ],
                "Actual": [
                    CLASS_NAMES[label]
                    for label in actual_labels
                ],
                "Predicted": [
                    CLASS_NAMES[label]
                    for label in predicted_labels
                ],
                "Confidence": [
                    result["Confidence"]
                    for result in results
                ]
            })

            st.download_button(
                "Download Evaluation Results",
                evaluation_df.to_csv(index=False),
                file_name="evaluation_results.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Evaluation failed: {e}")


# ==========================================
# MAIN APPLICATION
# ==========================================

try:

    model = load_model()

    tab1, tab2, tab3 = st.tabs([
        "Single Prediction",
        "Batch Prediction",
        "Model Evaluation"
    ])

    with tab1:
        single_image_tab(model)

    with tab2:
        batch_prediction_tab(model)

    with tab3:
        evaluation_tab(model)

except Exception as e:

    st.error(f"Application error: {e}")
