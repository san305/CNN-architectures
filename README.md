# LeNet-5 — Handwritten Digit Classification

A TensorFlow/Keras implementation of the LeNet-5 convolutional neural network for classifying handwritten digits from 0 to 9 using the MNIST dataset.

The goal of this project is to understand how a CNN learns visual features, how tensor dimensions change between layers, and how the network learns to classify an image through forward propagation and backpropagation.

## Dataset and preprocessing

MNIST contains 60,000 training images and 10,000 test images. Each image is a 28 × 28 grayscale image with an integer label from 0 to 9.

For the 32 × 32 LeNet-style input used in the architecture below, the preprocessing is:

- Normalize pixel values from 0–255 to 0–1.
- Pad the image with two zero-valued pixels on each side: 28 × 28 → 32 × 32.
- Add a single grayscale channel: 32 × 32 → 32 × 32 × 1.

The same preprocessing must be used during inference. Padding is an explicit preprocessing operation; defining the input shape alone does not resize images.

## Model architecture

The following is the modern, fully connected convolutional variant of LeNet-5 with valid 5 × 5 convolutions, stride 1, and 2 × 2 pooling with stride 2.

```mermaid
flowchart TD
    A["Input image · 32 × 32 × 1"] --> B["Conv2D · 6 filters · 28 × 28 × 6"]
    B --> C["Pooling · 14 × 14 × 6"]
    C --> D["Conv2D · 16 filters · 10 × 10 × 16"]
    D --> E["Pooling · 5 × 5 × 16"]
    E --> F["Flatten · 400"]
    F --> G["Dense · 120"]
    G --> H["Dense · 84"]
    H --> I["Dense + Softmax · 10"]
```

| Layer | Configuration | Output shape | Trainable parameters |
|---|---|---|---:|
| Input | Grayscale image | 32 × 32 × 1 | 0 |
| Conv2D (C1) | 6 filters, 5 × 5 | 28 × 28 × 6 | 156 |
| Pooling (S2) | 2 × 2, stride 2 | 14 × 14 × 6 | 0 |
| Conv2D (C3) | 16 filters, 5 × 5 | 10 × 10 × 16 | 2,416 |
| Pooling (S4) | 2 × 2, stride 2 | 5 × 5 × 16 | 0 |
| Flatten | Convert tensor to vector | 400 | 0 |
| Dense (F5) | 120 neurons | 120 | 48,120 |
| Dense (F6) | 84 neurons | 84 | 10,164 |
| Output | 10 neurons, Softmax | 10 | 850 |
| **Total** | | | **61,706** |

The table assumes biases are enabled in the convolutional and dense layers and the pooling layers have no trained parameters. The original historical LeNet-5 has some architectural differences; this table describes a common Keras adaptation. The notebook's model summary is the authoritative configuration for this project.

## What each layer does

### 1. Convolutional layer (C1)

Six learnable 5 × 5 filters slide over the input image. Each filter combines nearby pixels using learned weights and a bias to produce a feature map. Early layers can learn patterns such as edges, strokes and curves.

With valid convolution, the spatial dimension is calculated as:

```
Output = (Input - Kernel) / Stride + 1
       = (32 - 5) / 1 + 1 = 28
```

Six filters therefore produce six 28 × 28 feature maps.

### 2. Activation

A nonlinear activation is applied element-wise to convolutional and hidden dense outputs (as configured in the notebook). It preserves the tensor shape while allowing the network to learn nonlinear relationships. Without nonlinear operations, stacked affine layers would collapse to a single affine transformation.

### 3. Pooling layer (S2)

Pooling summarizes each 2 × 2 region of each feature map. Max pooling selects the largest value; average pooling computes the mean. The choice is defined in the notebook.

With stride 2, the height and width are halved from 28 to 14. Pooling does not change the channel count.

### 4. Convolutional layer (C3)

This layer learns 16 filters, each spanning all six incoming channels (5 × 5 × 6). It combines lower-level features into more useful representations, such as combinations of strokes and curves.

The output is 10 × 10 × 16.

### 5. Pooling layer (S4)

The second pooling operation reduces the feature maps to 5 × 5 × 16, keeping 16 channels while reducing their spatial size.

### 6. Flatten

Flatten rearranges the 5 × 5 × 16 tensor into a vector of 400 values. No features are averaged or learned during this operation.

### 7. Fully connected layers

The 120-neuron and 84-neuron dense layers combine the extracted spatial features into representations useful for digit classification. Every neuron receives information from every element of the previous layer.

### 8. Output layer and Softmax

Ten output neurons represent digits 0–9. Their logits are converted into probabilities using Softmax, and all ten probabilities sum to 1.

The digit with the largest probability is the model's predicted class.

## Loss function and training

Sparse Categorical Cross-Entropy is used because MNIST labels are integers rather than one-hot vectors.

For one training example:

```math
L = -\ln(p_y)
```

Here, $p_y$ is the probability assigned to the true class $y$.

For example, if the actual digit is 3 and the predicted probability for digit 3 is 0.70, then the loss is approximately 0.357.

Training follows this sequence:

1. Pass a batch of preprocessed images through the CNN.
2. Calculate the predicted probabilities for each image.
3. Calculate cross-entropy and average the loss over the batch.
4. Use backpropagation to calculate the gradients of the loss.
5. Update the trainable weights using the optimizer.
6. Repeat across batches and epochs.

Although the loss selects the true class's probability, the Softmax operation connects all output logits, so gradients can update all output neurons.

## Parameter calculation

A convolutional filter has one weight per kernel position and input channel, plus one bias:

```
Conv parameters = (kernel_height × kernel_width × input_channels + 1) × filters
C1 = (5 × 5 × 1 + 1) × 6 = 156
C3 = (5 × 5 × 6 + 1) × 16 = 2,416

Dense parameters = (input_features + 1) × output_neurons
Dense 1 = (400 + 1) × 120 = 48,120
```

## Running the project

1. Install the required packages (or open the notebook in Google Colab):

   ```bash
   pip install tensorflow numpy matplotlib jupyter
   ```

2. Open `LeNet5_MNIST.ipynb` and run the cells in order.
3. Load and preprocess the dataset, build the CNN, train the model, and evaluate it on the test set.

If the trained model has been saved as `lenet5_mnist.keras`, it can be loaded without training again:

```python
import tensorflow as tf

model = tf.keras.models.load_model("lenet5_mnist.keras")
```

## Results

The notebook contains the training and evaluation outputs. Report the measured test accuracy and loss from the notebook rather than assuming a benchmark result.

## Technologies

Python · TensorFlow · Keras · NumPy · Matplotlib

## Learning outcomes

- Convolution and feature-map generation
- Spatial dimension and trainable parameter calculations
- Activation functions and pooling
- Flattening and fully connected layers
- Softmax and sparse categorical cross-entropy
- Forward propagation, backpropagation and model evaluation

## Reference

Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, 1998.

---

**Author:** Punit Kumar


# AlexNet — Image Classification using CIFAR-10

## Overview

This project implements the AlexNet Convolutional Neural Network (CNN) using TensorFlow and Keras to classify RGB images into 10 different categories.

The objective is to understand deep CNN architectures, feature extraction, activation functions, pooling, dropout, and image classification.

## Dataset

- Dataset: CIFAR-10
- Training images: 50,000
- Testing images: 10,000
- Original image size: 32 × 32 × 3
- Number of classes: 10

## Data Preprocessing

- Resize images from 32 × 32 × 3 to 227 × 227 × 3.
- Normalize pixel values from 0–255 to 0–1.
- Use integer class labels for Sparse Categorical Cross-Entropy.

## Model Architecture

```mermaid
flowchart TD
    A["Input: 227 × 227 × 3"] --> B["Conv1: 55 × 55 × 96"]
    B --> C["MaxPool: 27 × 27 × 96"]
    C --> D["Conv2: 27 × 27 × 256"]
    D --> E["MaxPool: 13 × 13 × 256"]
    E --> F["Conv3: 13 × 13 × 384"]
    F --> G["Conv4: 13 × 13 × 384"]
    G --> H["Conv5: 13 × 13 × 256"]
    H --> I["MaxPool: 6 × 6 × 256"]
    I --> J["Flatten: 9216"]
    J --> K["Dense + Dropout: 4096"]
    K --> L["Dense + Dropout: 4096"]
    L --> M["Softmax: 10 Classes"]
```

| Layer | Kernel Size | Stride | Output Shape |
|---|---|---|---|
| Input | - | - | 227 × 227 × 3 |
| Conv1 + ReLU | 11 × 11 | 4 | 55 × 55 × 96 |
| Max Pooling | 3 × 3 | 2 | 27 × 27 × 96 |
| Conv2 + ReLU | 5 × 5 | 1 | 27 × 27 × 256 |
| Max Pooling | 3 × 3 | 2 | 13 × 13 × 256 |
| Conv3 + ReLU | 3 × 3 | 1 | 13 × 13 × 384 |
| Conv4 + ReLU | 3 × 3 | 1 | 13 × 13 × 384 |
| Conv5 + ReLU | 3 × 3 | 1 | 13 × 13 × 256 |
| Max Pooling | 3 × 3 | 2 | 6 × 6 × 256 |
| Flatten | - | - | 9216 |
| Dense + Dropout | - | - | 4096 |
| Dense + Dropout | - | - | 4096 |
| Softmax | - | - | 10 |

## Layer Explanations

### 1. Convolutional Layers

Convolutional layers use learnable filters to extract spatial features from images.

Initial layers learn basic features such as edges and textures, while deeper layers can learn more complex patterns and shapes.

### 2. ReLU Activation

ReLU introduces nonlinearity into the network.

$$ReLU(x) = \max(0,x)$$

It is applied element-wise without changing the tensor dimensions.

### 3. Max Pooling

Max pooling selects the maximum value within each local window.

It reduces spatial dimensions, computational requirements, and preserves strong feature responses.

### 4. Flatten Layer

Converts the final three-dimensional tensor into a one-dimensional feature vector.

$$6 \times 6 \times 256 = 9216$$

### 5. Fully Connected Layers

Two fully connected layers containing 4096 neurons each combine extracted features for image classification.

### 6. Dropout

A dropout rate of 0.5 is used to randomly deactivate 50% of the activations during training.

This helps reduce overfitting. Dropout is inactive during inference.

### 7. Softmax Output Layer

The final layer contains 10 neurons representing the 10 CIFAR-10 classes.

Softmax converts the output logits into probabilities whose sum is equal to 1.

## Trainable Parameters

| Layer | Parameters |
|---|---:|
| Conv1 | 34,944 |
| Conv2 | 614,656 |
| Conv3 | 885,120 |
| Conv4 | 1,327,488 |
| Conv5 | 884,992 |
| Dense1 | 37,752,832 |
| Dense2 | 16,781,312 |
| Output | 40,970 |
| **Total** | **58,322,314** |

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Loss Function | Sparse Categorical Cross-Entropy |
| Batch Size | 32 |
| Epochs | 10 |
| Validation Split | 10% |
| Dropout Rate | 0.5 |

## Loss Function

Sparse Categorical Cross-Entropy measures the difference between the predicted class probabilities and the actual integer class label.

$$L = -\log(p_y)$$

Where:

- y represents the actual class.
- p_y represents the predicted probability of the actual class.

The network uses backpropagation to calculate gradients and update the trainable parameters.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Google Colab

## How to Run

Install the required libraries:

```bash
pip install tensorflow numpy matplotlib
```

Open the project notebook and execute all cells sequentially.

## Saving and Loading the Model

```python
model.save("AlexNet_CIFAR10.keras")
```

```python
model = tf.keras.models.load_model(
    "AlexNet_CIFAR10.keras"
)
```

## Model Evaluation

The model is evaluated using:

- Training Accuracy
- Validation Accuracy
- Test Accuracy
- Training Loss
- Validation Loss

Training and evaluation results are available in the project notebook after execution.

## Implementation Notes

This project is a modern adaptation of AlexNet for CIFAR-10. Unlike the original architecture, it uses 10 output classes, Adam optimization, standard convolutions and no local response normalization.

## Research Paper

[ImageNet Classification with Deep Convolutional Neural Networks (2012)](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks)

## Author

Punit Kumar

