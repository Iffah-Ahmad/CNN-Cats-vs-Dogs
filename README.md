# 🐱 Cats vs Dogs Image Classification

A deep learning project for binary image classification using Convolutional Neural Networks (CNNs) and a custom Residual CNN architecture built with TensorFlow and Keras.

## 📌 Project Overview

The objective of this project is to classify images into two categories:

- **Cat**
- **Dog**

The project explores different CNN architectures, training strategies, data augmentation techniques, and model evaluation methods to improve classification performance.

## 🧪 Experiments

The project was developed through multiple experiments:

| Experiment | Architecture / Approach |
|---|---|
| 1–2 | Baseline Sequential CNN |
| 3 | CNN with Batch Normalization, Dropout and Data Augmentation |
| 4 | Lightweight CNN with reduced input resolution |
| 5 | Improved Sequential CNN |
| 6 | Custom Residual CNN |

Experiment 6 was developed and trained using Google Colab.

## 🏗️ Final Model Architecture

The final experiment uses a custom Residual CNN.

**Architecture overview:**

1. Input layer (128 × 128 × 3)
2. Data augmentation
3. Rescaling
4. Initial convolution block (32 filters)
5. Four residual blocks (64, 128, 256, 256 filters)
6. Global Average Pooling
7. Dropout (0.3)
8. Dense output layer with sigmoid activation

Residual connections allow information to bypass convolution layers, helping information and gradients flow through the network.

## 📊 Dataset

The project uses the Cats vs Dogs dataset from TensorFlow Datasets (TFDS).

For Experiment 6, the dataset was divided into:

| Split | Percentage |
|---|---:|
| Training | 80% |
| Validation | 10% |
| Testing | 10% |

- Input image size: 128 × 128 pixels
- Batch size: 64
- Classification: Binary (Cat / Dog)
- 1,738 corrupted images were skipped by TFDS.

## ⚙️ Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | TensorFlow / Keras |
| Optimizer | AdamW |
| Learning rate | Cosine Decay |
| Initial learning rate | 0.002 |
| Loss function | Binary Crossentropy |
| Label smoothing | 0.05 |
| Weight decay | 0.0001 |
| Epochs | 40 |
| Mixed precision | float16 |

## 📈 Results

**Experiment 6 – Custom Residual CNN**

| Metric | Result |
|---|---:|
| Training accuracy (final epoch) | 96.20% |
| Best validation accuracy (rounded) | 93.68% |
| Test accuracy | **93.55%** |
| Test loss | 0.2416 |

The final test accuracy was measured using the held-out test split.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- TensorFlow Datasets
- NumPy
- Matplotlib
- Streamlit
- scikit-learn
- Git and GitHub
- Google Colab

## 📁 Project Structure

```text
CNN_Cats_vs_Dogs/
│
├── notebooks/
│   └── cat_vs_dog_residual_network.ipynb
│
├── src/
│   ├── models/
│   │   └── cnn_model.py
│   ├── training/
│   │   ├── train.py
│   │   └── evaluate.py
│   └── inference/
│       └── predict.py
│
├── models/
│   └── best_tensorboard.keras
│
├── app.py
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

The trained model is distributed separately through GitHub Releases rather than committed directly to the repository.

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/Iffah-Ahmad/CNN-Cats-vs-Dogs.git
cd CNN-Cats-vs-Dogs
```

### 2. Install dependencies

Using uv:

```bash
uv sync
```

### 3. Download the trained model

Download `best_tensorboard.keras` from the repository's Releases section and place it inside the `models/` directory.

### 4. Run the application

```bash
uv run streamlit run app.py
```

## 📓 Experiment Notebook

The Google Colab notebook for Experiment 6 is available in the `notebooks/` directory. It contains the dataset preparation, model architecture, training, evaluation, and TensorBoard logging workflow.

