# Handwritten Digit Recognition using Artificial Neural Network (ANN)

## Objective

The objective of this project is to develop an Artificial Neural Network (ANN) model to recognize handwritten digits (0–9) using the MNIST dataset. The model is trained using TensorFlow/Keras to classify handwritten digit images with high accuracy.

## Dataset Link

https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

## Libraries Used

- pandas
- numpy
- matplotlib
- scikit-learn
- tensorflow
- keras

## Methodology

1. Loaded the MNIST training and testing datasets using Pandas.
2. Displayed the first five records, dataset information, and summary statistics.
3. Checked for missing values.
4. Separated input features (pixel values) and target labels.
5. Normalized pixel values by dividing them by 255.
6. Applied One-Hot Encoding to the target labels.
7. Built an Artificial Neural Network (ANN) with:
   - Input Layer: 784 neurons
   - Hidden Layer 1: 128 neurons (ReLU)
   - Hidden Layer 2: 64 neurons (ReLU)
   - Output Layer: 10 neurons (Softmax)
8. Compiled the model using the Adam optimizer and Categorical Crossentropy loss function.
9. Trained the model for 10 epochs.
10. Evaluated the model using Test Accuracy, Confusion Matrix, and Classification Report.
11. Plotted Accuracy and Loss graphs for training and validation.

## Results

- Successfully trained an Artificial Neural Network on the MNIST handwritten digit dataset.
- The model achieved high classification accuracy on the test dataset.
- The confusion matrix showed accurate predictions for most digit classes.
- The training and validation accuracy increased consistently while the loss decreased, indicating effective learning.

## Conclusion

This project successfully implemented an Artificial Neural Network (ANN) for handwritten digit recognition using the MNIST dataset. The images were normalized and the labels were converted into one-hot encoded vectors before training. The ANN learned meaningful patterns from handwritten digit images and achieved high prediction accuracy. The confusion matrix and classification report demonstrated strong classification performance across all digit classes. One major advantage of ANN is its ability to learn complex patterns from image data automatically, making it highly suitable for image classification tasks. However, ANN models require sufficient training data and computational resources for optimal performance. Overall, the developed model effectively recognized handwritten digits with excellent accuracy.
