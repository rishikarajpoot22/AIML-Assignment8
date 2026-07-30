# ============================================================
# Assignment 8
# Handwritten Digit Recognition using Artificial Neural Network
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import confusion_matrix, classification_report

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# ============================================================
# Task 1 : Data Understanding
# ============================================================

train_df = pd.read_csv("mnist_train.csv")
test_df = pd.read_csv("mnist_test.csv")

print("=" * 60)
print("FIRST FIVE RECORDS (TRAIN DATA)")
print("=" * 60)
print(train_df.head())

print("\nInput Features : Pixel Values (0-783)")
print("Target Variable : label")

print("\n" + "=" * 60)
print("TRAIN DATA INFORMATION")
print("=" * 60)
train_df.info()

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(train_df.describe())

# ============================================================
# Task 2 : Data Preprocessing
# ============================================================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(train_df.isnull().sum())

# Separate features and target
X_train = train_df.drop("label", axis=1)
y_train = train_df["label"]

X_test = test_df.drop("label", axis=1)
y_test = test_df["label"]

# Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# One-hot encoding
y_train = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

print("\nData preprocessing completed successfully.")

# ============================================================
# Task 3 : Model Development
# ============================================================

model = Sequential()

model.add(Dense(128, activation="relu", input_shape=(784,)))
model.add(Dense(64, activation="relu"))
model.add(Dense(10, activation="softmax"))

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nANN Model Created Successfully.")

# ============================================================
# Model Training
# ============================================================

print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

history = model.fit(
    X_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# ============================================================
# Model Evaluation
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

loss, accuracy = model.evaluate(X_test, y_test_cat, verbose=0)

print(f"Test Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy:.4f}")

# ============================================================
# Predictions
# ============================================================

y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

# ============================================================
# Classification Report
# ============================================================

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ============================================================
# Accuracy Graph
# ============================================================

plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# Loss Graph
# ============================================================

plt.figure(figsize=(8,5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# Observations
# ============================================================

print("\n" + "=" * 60)
print("OBSERVATIONS")
print("=" * 60)

print("1. The ANN model successfully classified handwritten digits from 0 to 9.")
print("2. The model achieved high classification accuracy after training.")
print("3. Accuracy improved while loss decreased across epochs, indicating effective learning.")

# ============================================================
# Conclusion
# ============================================================

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)

print("""
This project successfully implemented an Artificial Neural Network
(ANN) for handwritten digit recognition using the MNIST dataset.
The images were normalized and the labels were converted into
one-hot encoded vectors before training. The neural network
consisted of two hidden layers with ReLU activation and an output
layer with Softmax activation. After training for 10 epochs, the
model achieved high classification accuracy on the test dataset.
ANNs are highly effective for image classification because they
can learn complex patterns from data. However, they require
sufficient training data and computational resources to achieve
good performance.
""")