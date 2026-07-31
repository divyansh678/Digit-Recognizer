"""
Handwritten Digit Recognizer
------------------------------
Trains a classifier to recognize handwritten digits (0-9) using
scikit-learn's built-in `digits` dataset (1,797 8x8 pixel images -
a smaller cousin of MNIST that requires no external download).

Uses an MLP (small neural network) classifier. Swap in
sklearn.svm.SVC or a Keras CNN for other approaches.
"""

import matplotlib
matplotlib.use("Agg")  # no display needed, just save to file
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# 1. Load the dataset (built into scikit-learn, no download needed)
# ---------------------------------------------------------------------------
digits = load_digits()
X, y = digits.data, digits.target  # X: (1797, 64) flattened 8x8 images

print(f"Dataset size: {X.shape[0]} images, {X.shape[1]} pixels each")
print(f"Classes: {sorted(set(y))}\n")

# ---------------------------------------------------------------------------
# 2. Split into train/test sets
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------------
# 3. Scale features (helps neural network training converge)
# ---------------------------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 4. Train a simple neural network classifier
# ---------------------------------------------------------------------------
model = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    max_iter=500,
    random_state=42,
)
model.fit(X_train_scaled, y_train)

# ---------------------------------------------------------------------------
# 5. Evaluate
# ---------------------------------------------------------------------------
y_pred = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------------------------
# 6. Visualize some predictions
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for ax, image, true_label, pred_label in zip(
    axes.ravel(), X_test[:10].reshape(-1, 8, 8), y_test[:10], y_pred[:10]
):
    ax.imshow(image, cmap="gray_r")
    color = "green" if true_label == pred_label else "red"
    ax.set_title(f"True: {true_label}\nPred: {pred_label}", color=color, fontsize=9)
    ax.axis("off")

plt.tight_layout()
plt.savefig("/home/claude/digit_predictions.png", dpi=120)
print("\nSaved sample predictions to digit_predictions.png")
