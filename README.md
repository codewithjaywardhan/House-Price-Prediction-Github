# House Price Prediction & Neural Network Exploration

A foundational machine learning project demonstrating end-to-end ML pipelines, data preprocessing, and neural network implementation and tuning.

## 🎯 Overview

This project covers two complementary ML tasks:
1. **House Price Prediction**: Regression using scikit-learn pipelines
2. **Neural Networks**: Deep learning fundamentals using Keras on MNIST dataset

Together, they provide a comprehensive understanding of traditional ML and deep learning workflows.

## ✨ Key Features

### House Price Prediction
- **California Housing Dataset**: Proven benchmark for regression
- **scikit-learn Pipelines**: Modular, reusable ML workflows
- **Feature Engineering**: Scaling and categorical encoding
- **Model Persistence**: joblib serialization for production use
- **Hyperparameter Tuning**: Optimized model performance

### Neural Networks
- **MNIST Digit Classification**: Handwritten digit recognition
- **Keras Implementation**: High-level neural network API
- **Hyperparameter Exploration**: Layer sizing, activation functions, optimizers
- **Model Evaluation**: Accuracy metrics and loss tracking

## 🛠️ Tech Stack

- **Language**: Python
- **ML Framework**: scikit-learn
- **Deep Learning**: Keras (TensorFlow backend)
- **Data Handling**: NumPy, Pandas
- **Model Serialization**: joblib
- **Datasets**: California Housing, MNIST

## 📋 Project Structure

### House Price Prediction Pipeline

```
1. Data Loading: California Housing dataset
2. Preprocessing:
   - Feature scaling (StandardScaler)
   - Categorical encoding (OneHotEncoder)
3. Model Training:
   - Linear regression or ensemble methods
   - Pipeline architecture for reproducibility
4. Persistence:
   - Save model with joblib
   - Load and predict on new data
```

### Neural Networks (MNIST)

```
1. Data Preparation:
   - Load MNIST handwritten digits
   - Normalize pixel values (0-255 → 0-1)
   - One-hot encode labels
2. Model Architecture:
   - Multiple dense layers
   - Activation functions (ReLU, Softmax)
   - Dropout for regularization
3. Training:
   - Adam optimizer
   - Categorical crossentropy loss
   - Batch processing
4. Evaluation:
   - Accuracy on test set
   - Confusion matrix analysis
```

## 🚀 Results

- **House Price Model**: Reusable, persisted regression model achieving reliable predictions
- **MNIST Classifier**: Accurate handwritten digit classifier demonstrating neural network effectiveness
- **Deep Learning Understanding**: Practical knowledge of preprocessing, hyperparameter tuning, and model architecture

## 🔧 Installation

```bash
# Install dependencies
pip install scikit-learn keras tensorflow numpy pandas joblib matplotlib

# Optional: GPU support for faster training
pip install tensorflow-gpu
```

## 📖 Usage

### House Price Prediction

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing
import joblib

# Load data
housing = fetch_california_housing()
X, y = housing.data, housing.target

# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

# Train model
pipeline.fit(X, y)

# Save model
joblib.dump(pipeline, 'house_price_model.pkl')

# Load and predict
loaded_model = joblib.load('house_price_model.pkl')
predictions = loaded_model.predict(X_new)
```

### Neural Network (MNIST)

```python
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam

# Load MNIST
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 784).astype('float32') / 255
X_test = X_test.reshape(-1, 784).astype('float32') / 255

# Build model
model = Sequential([
    Dense(128, activation='relu', input_shape=(784,)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(10, activation='softmax')
])

# Compile
model.compile(
    optimizer=Adam(),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")
```

## 📊 Key Learning Outcomes

- **ML Pipelines**: Building modular, reproducible workflows
- **Data Preprocessing**: Feature scaling and normalization
- **Model Persistence**: Saving and loading trained models
- **Neural Network Fundamentals**: Architecture, training, and tuning
- **Hyperparameter Optimization**: Impact on model performance
- **Evaluation Metrics**: Accuracy, loss, and validation strategies

## 🎓 Concepts Covered

- Supervised learning (regression and classification)
- Feature engineering and preprocessing
- Train-test split and validation
- Overfitting and regularization (dropout)
- Activation functions and optimizers
- Loss functions and metrics
- Model serialization


## 🔗 Connect

- GitHub: [codewithjaywardhan](https://github.com/codewithjaywardhan)
- LinkedIn: [jaywardhanpagar](https://linkedin.com/in/jaywardhanpagar)
