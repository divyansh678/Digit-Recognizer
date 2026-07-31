# Handwritten Digit Recognizer

Trains a neural network to recognize handwritten digits (0-9) using scikit-learn's built-in `digits` dataset — a smaller, offline-friendly cousin of MNIST (1,797 images, 8x8 pixels each, no download required).

## What it does

1. Loads the `digits` dataset from scikit-learn.
2. Splits it into training and test sets.
3. Scales pixel values with `StandardScaler` for better training convergence.
4. Trains an `MLPClassifier` (a small feedforward neural network).
5. Evaluates accuracy and prints a per-digit classification report.
6. Saves a visual grid of 10 sample predictions to `digit_predictions.png` (green title = correct, red = wrong).

## Requirements

```bash
pip install scikit-learn matplotlib
```

## Usage

```bash
python3 digit_recognizer.py
```

Example output:

```
Dataset size: 1797 images, 64 pixels each
Classes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

Accuracy: 0.9667

Classification Report:
              precision    recall  f1-score   support
           0       1.00      0.97      0.99        36
           1       0.92      0.92      0.92        36
           ...

Saved sample predictions to digit_predictions.png
```

## How it works

- **load_digits()**: ships with scikit-learn, so there's zero setup — each image is an 8x8 grayscale grid flattened into a 64-value vector.
- **StandardScaler**: normalizes pixel values so no single feature dominates training.
- **MLPClassifier**: a small neural network with two hidden layers (64 and 32 neurons). It learns to map pixel patterns to digit classes.
- The final block visualizes 10 test images alongside their true and predicted labels.

## Using real MNIST instead

The bundled `digits` dataset (8x8, ~1,800 images) is a lightweight stand-in for the classic MNIST dataset (28x28, 70,000 images). To use real MNIST with a CNN:

```python
from tensorflow.keras.datasets import mnist
from tensorflow.keras import layers, models

(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train, X_test = X_train / 255.0, X_test / 255.0

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train.reshape(-1, 28, 28, 1), y_train, epochs=5, validation_split=0.1)
```

This requires `tensorflow` and an internet connection to download the MNIST dataset the first time.

## Ideas for extending

- Swap `MLPClassifier` for `sklearn.svm.SVC` and compare accuracy.
- Add a confusion matrix plot (`sklearn.metrics.ConfusionMatrixDisplay`) to see which digits get confused most often.
- Wrap the trained model in a simple drawing-canvas web app so you can draw a digit and get a live prediction.
