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



# VGG-16 — Image Classification using CIFAR-10

## Overview

This project implements the VGG-16 Convolutional Neural Network from scratch using TensorFlow and Keras for image classification on the CIFAR-10 dataset.

VGG-16 uses multiple small 3 × 3 convolutional filters to build a deep network capable of learning complex visual features.

## Dataset

- Dataset: CIFAR-10
- Training images: 50,000
- Testing images: 10,000
- Image dimensions: 32 × 32 × 3
- Number of classes: 10

## Data Preprocessing

- Normalize pixel values from 0–255 to 0–1.
- Preserve the original RGB image dimensions.
- Use integer class labels for Sparse Categorical Cross-Entropy.

## Model Architecture

VGG-16 consists of 16 trainable layers:

- 13 convolutional layers
- 3 fully connected layers
- 5 max-pooling operations

```mermaid
flowchart TD
    A["Input: 32 × 32 × 3"] --> B["2 Conv Layers: 64 Filters"]
    B --> C["MaxPool: 16 × 16 × 64"]
    C --> D["2 Conv Layers: 128 Filters"]
    D --> E["MaxPool: 8 × 8 × 128"]
    E --> F["3 Conv Layers: 256 Filters"]
    F --> G["MaxPool: 4 × 4 × 256"]
    G --> H["3 Conv Layers: 512 Filters"]
    H --> I["MaxPool: 2 × 2 × 512"]
    I --> J["3 Conv Layers: 512 Filters"]
    J --> K["MaxPool: 1 × 1 × 512"]
    K --> L["Flatten: 512"]
    L --> M["Dense + Dropout: 4096"]
    M --> N["Dense + Dropout: 4096"]
    N --> O["Softmax: 10 Classes"]
```

## Layer-by-Layer Architecture

| Layer | Filters | Kernel | Output Shape |
|---|---:|---|---|
| Input | - | - | 32 × 32 × 3 |
| Conv1 | 64 | 3 × 3 | 32 × 32 × 64 |
| Conv2 | 64 | 3 × 3 | 32 × 32 × 64 |
| MaxPool1 | - | 2 × 2 | 16 × 16 × 64 |
| Conv3 | 128 | 3 × 3 | 16 × 16 × 128 |
| Conv4 | 128 | 3 × 3 | 16 × 16 × 128 |
| MaxPool2 | - | 2 × 2 | 8 × 8 × 128 |
| Conv5 | 256 | 3 × 3 | 8 × 8 × 256 |
| Conv6 | 256 | 3 × 3 | 8 × 8 × 256 |
| Conv7 | 256 | 3 × 3 | 8 × 8 × 256 |
| MaxPool3 | - | 2 × 2 | 4 × 4 × 256 |
| Conv8 | 512 | 3 × 3 | 4 × 4 × 512 |
| Conv9 | 512 | 3 × 3 | 4 × 4 × 512 |
| Conv10 | 512 | 3 × 3 | 4 × 4 × 512 |
| MaxPool4 | - | 2 × 2 | 2 × 2 × 512 |
| Conv11 | 512 | 3 × 3 | 2 × 2 × 512 |
| Conv12 | 512 | 3 × 3 | 2 × 2 × 512 |
| Conv13 | 512 | 3 × 3 | 2 × 2 × 512 |
| MaxPool5 | - | 2 × 2 | 1 × 1 × 512 |
| Flatten | - | - | 512 |
| Dense1 | - | - | 4096 |
| Dense2 | - | - | 4096 |
| Softmax | - | - | 10 |

## Understanding the Layers

### 1. Convolutional Layers

All convolutional layers use:

- Kernel size: 3 × 3
- Stride: 1
- Padding: Same
- Activation: ReLU

Repeated convolutional operations enable the network to learn increasingly complex visual features.

### 2. Why Use Small 3 × 3 Filters?

Two consecutive 3 × 3 convolutions provide a receptive field equivalent to a 5 × 5 convolution.

Three consecutive 3 × 3 convolutions provide a receptive field equivalent to a 7 × 7 convolution.

This introduces additional nonlinear activation operations and can reduce the number of parameters compared with larger filters at equal channel widths.

### 3. ReLU Activation

ReLU introduces nonlinearity into the network.

$$ReLU(x)=\max(0,x)$$

It is applied element-wise without changing the tensor dimensions.

### 4. Max Pooling

Each convolutional block ends with a 2 × 2 max-pooling operation with stride 2.

This progressively reduces spatial dimensions:

32 → 16 → 8 → 4 → 2 → 1

### 5. Flatten Layer

The final feature tensor is converted into a one-dimensional vector.

$$1 \times 1 \times 512 = 512$$

### 6. Fully Connected Layers

Two dense layers containing 4096 neurons each combine extracted features for final classification.

### 7. Dropout

Dropout randomly sets 50% of dense activations to zero during training to help reduce overfitting.

### 8. Softmax

The final 10 neurons represent the 10 CIFAR-10 classes.

Softmax converts the output logits into probabilities whose sum equals 1.

## Trainable Parameters

| Component | Parameters |
|---|---:|
| Convolutional Layers | 14,714,688 |
| Dense1 | 2,101,248 |
| Dense2 | 16,781,312 |
| Output Layer | 40,970 |
| **Total** | **33,638,218** |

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

Sparse Categorical Cross-Entropy calculates the loss based on the predicted probability of the actual class.

$$L=-\log(p_y)$$

Backpropagation calculates gradients, and the optimizer updates the trainable parameters to minimize this loss.

## Model Evaluation

The model is evaluated using:

- Training Accuracy
- Validation Accuracy
- Test Accuracy
- Training Loss
- Validation Loss

Training results and learning curves can be obtained by running the project notebook.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Google Colab

## How to Run

Install the dependencies:

```bash
pip install tensorflow numpy matplotlib
```

Open the Jupyter notebook and execute all cells sequentially. GPU acceleration is recommended.

## Saving the Model

```python
model.save("VGG16_CIFAR10.keras")
```

## Loading the Model

```python
model = tf.keras.models.load_model(
    "VGG16_CIFAR10.keras"
)
```

## Implementation Notes

The original VGG-16 architecture uses 224 × 224 RGB images and 1000 output classes.

This implementation adapts VGG-16 for CIFAR-10 using 32 × 32 RGB images and 10 output classes while preserving its 13 convolutional and 3 fully connected layers.

## Research Paper

[Very Deep Convolutional Networks for Large-Scale Image Recognition — Simonyan and Zisserman](https://arxiv.org/abs/1409.1556)

## Author

Punit Kumar


# ResNet — Image Classification using CIFAR-10

## Overview

This project implements a compact **ResNet (Residual Network)** from scratch using the TensorFlow/Keras Functional API to classify RGB images into 10 categories on the **CIFAR-10** dataset.

The objective is to understand residual skip connections, Batch Normalization, downsampling via strided convolutions, and practical regularization techniques (data augmentation, L2 weight decay, and learning-rate scheduling) used to prevent overfitting.

## Dataset

- Dataset: CIFAR-10
- Training images: 50,000
- Testing images: 10,000
- Image dimensions: 32 × 32 × 3
- Number of classes: 10

## Data Preprocessing

- Normalize pixel values from 0–255 to 0–1 (`float32`).
- Flatten integer labels from `(N, 1)` to `(N,)` for clean indexing and Sparse Categorical Cross-Entropy.
- Apply training-only data augmentation (`RandomFlip("horizontal")`, `RandomTranslation(0.1, 0.1)`, `RandomRotation(0.05)`).

## Model Architecture

This ResNet uses an initial convolutional stem, **6 residual blocks** organized into 3 stages (2 blocks per stage), Global Average Pooling, and a 10-class Softmax output head.

```mermaid
flowchart TD
    A["Input: 32 × 32 × 3"] --> B["Data Augmentation (Train Only)"]
    B --> C["Conv2D (32, 3×3) + BN + ReLU: 32 × 32 × 32"]
    C --> D["Stage 1: 2 × Residual Block (32): 32 × 32 × 32"]
    D --> E["Stage 2: Residual Block (64, stride=2) + (64): 16 × 16 × 64"]
    E --> F["Stage 3: Residual Block (128, stride=2) + (128): 8 × 8 × 128"]
    F --> G["GlobalAveragePooling2D: 128"]
    G --> H["Dense + Softmax: 10 Classes"]
```

## Layer-by-Layer Architecture

| Layer / Stage | Filters | Kernel / Stride | Output Shape |
|---|---:|---|---|
| Input | - | - | 32 × 32 × 3 |
| Data Augmentation | - | - | 32 × 32 × 3 |
| Stem Conv + BN + ReLU | 32 | 3 × 3, stride 1 | 32 × 32 × 32 |
| Stage 1 (2 × Identity Block) | 32 | 3 × 3, stride 1 | 32 × 32 × 32 |
| Stage 2 (Projection Block) | 64 | 3 × 3, stride 2 (+ 1×1 shortcut) | 16 × 16 × 64 |
| Stage 2 (Identity Block) | 64 | 3 × 3, stride 1 | 16 × 16 × 64 |
| Stage 3 (Projection Block) | 128 | 3 × 3, stride 2 (+ 1×1 shortcut) | 8 × 8 × 128 |
| Stage 3 (Identity Block) | 128 | 3 × 3, stride 1 | 8 × 8 × 128 |
| GlobalAveragePooling2D | - | - | 128 |
| Output (Dense + Softmax) | - | - | 10 |

## Understanding the Layers

### 1. Residual Block (Skip Connection)

Each residual block passes the input tensor `x` through two `3 × 3` convolutional layers with Batch Normalization, then adds the original input (`shortcut`) before applying the final ReLU activation:

$$y = \text{ReLU}(F(x) + \text{shortcut}(x))$$

This allows the network to learn residual refinements rather than full transformations from scratch, helping gradients flow cleanly during backpropagation.

### 2. Identity vs. Projection Shortcuts

- **Identity Block** (`stride = 1` and matching channel count): adds `x` directly to `F(x)`.
- **Projection Block** (`stride = 2` or channel mismatch): passes `shortcut` through a `1 × 1` `Conv2D` + `BatchNormalization` with the same `stride` and `filters` so both tensors share the exact same `(height, width, channels)` shape before addition.

### 3. Batch Normalization

Each `BatchNormalization` layer normalizes activations using batch statistics during training and learns two trainable parameters per channel (`gamma` and `beta`). Because `BatchNormalization` already includes a shift parameter (`beta`), `use_bias=False` is set on the preceding `Conv2D` layers.

It also maintains two **non-trainable** running statistics per channel (`moving_mean` and `moving_variance`), updated via a moving average rather than backpropagation, for use during validation and inference.

### 4. ReLU Activation

ReLU introduces nonlinearity without changing tensor dimensions:

$$\text{ReLU}(x) = \max(0, x)$$

### 5. Global Average Pooling & Softmax

`GlobalAveragePooling2D` reduces each of the 128 spatial feature maps (`8 × 8`) into a single average value, producing a 128-element vector without heavy fully connected layers.

The final `Dense(10, activation="softmax")` layer converts output logits into class probabilities that sum to 1.

## Parameter Notes

All **2,240 non-trainable parameters** come from `BatchNormalization` running statistics (`moving_mean` and `moving_variance`):

```
Initial Conv BN:   1 × 32  =   32 channels
Stage 1 BN:        4 × 32  =  128 channels
Stage 2 BN:        5 × 64  =  320 channels (includes 1×1 shortcut)
Stage 3 BN:        5 × 128 =  640 channels (includes 1×1 shortcut)
Total BN channels:           1,120 channels
Non-trainable params:        1,120 × 2 = 2,240
```

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Initial Learning Rate | 0.001 (`1e-3`) |
| Weight Decay (L2) | `1e-4` on all `Conv2D` layers |
| Loss Function | Sparse Categorical Cross-Entropy |
| Batch Size | 64 |
| Epochs | 50 |
| LR Scheduler | `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)` |
| Early Stopping | `EarlyStopping(patience=7, restore_best_weights=True)` |

## Loss Function

Sparse Categorical Cross-Entropy is used because CIFAR-10 labels are integers (0–9):

$$L = -\log(p_y)$$

Where:

- $y$ is the true class label.
- $p_y$ is the predicted probability assigned to the true class.

## Results

Trained across **50 epochs** on a Google Colab T4 GPU:

| Metric | Value |
|---|---|
| Final Training Accuracy (Epoch 50) | `94.16%` |
| Final Training Loss (Epoch 50) | `0.1690` |
| Validation Accuracy (Epoch 50) | `89.89%` |
| Best Epoch Restored | `Epoch 48` (via `EarlyStopping`) |

Adding data augmentation, L2 weight decay, and `ReduceLROnPlateau` smoothed out validation loss spikes and improved generalization from severe overfitting (~98% train vs. ~66–80% validation) to **~90% validation accuracy**.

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

Open `ResNet.ipynb` (recommended on a Google Colab T4 GPU) and run all cells sequentially. CIFAR-10 downloads automatically on first run.

## Saving and Loading the Model

```python
model.save("ResNet_CIFAR10.keras")
```

```python
model = tf.keras.models.load_model("ResNet_CIFAR10.keras")
```

## Research Paper

[Deep Residual Learning for Image Recognition — He, Zhang, Ren, and Sun (2015)](https://arxiv.org/abs/1512.03385)

## Author

Punit Kumar



# Inception Network (GoogLeNet Inspired) — CIFAR-10

## Overview

This project implements a custom **Inception Network inspired by GoogLeNet (2014)** using TensorFlow and Keras.

Traditional CNNs use a fixed convolution filter size at each layer. Inception takes a different approach: it processes the same input through multiple parallel branches using different operations and combines their outputs.

This allows the network to capture features at multiple spatial scales while controlling computational cost using 1×1 convolutions.

The model is trained and evaluated on the CIFAR-10 image classification dataset.

## Motivation

The main motivation behind Inception is that it is difficult to know which convolution filter size is best for extracting features.

- 1×1 convolutions capture channel combinations.
- 3×3 convolutions capture local spatial patterns.
- 5×5 convolutions capture larger spatial patterns.
- Max pooling extracts strong local activations.

Instead of selecting only one filter size, Inception uses multiple branches in parallel.

## Inception Module Architecture

Each Inception module contains four parallel branches:

```text
                    Input Feature Map
                           |
          +----------------+----------------+
          |                |                |
          |                |                |
       Branch 1         Branch 2         Branch 3         Branch 4
          |                |                |                |
        1×1 Conv          1×1 Conv          1×1 Conv       3×3 Max Pool
          |                |                |                |
          |              3×3 Conv          5×5 Conv         1×1 Conv
          |                |                |                |
          +----------------+----------------+----------------+
                           |
                     Concatenation
                           |
                     Output Feature Map
```

### Branch Details

| Branch | Operations | Purpose |
|---|---|---|
| Branch 1 | 1×1 Conv | Channel-wise feature combinations |
| Branch 2 | 1×1 → 3×3 Conv | Local spatial feature extraction |
| Branch 3 | 1×1 → 5×5 Conv | Larger spatial feature extraction |
| Branch 4 | 3×3 Max Pool → 1×1 Conv | Pooling-based features |

## Why 1×1 Convolution?

1×1 convolutions are used before expensive 3×3 and 5×5 convolutions to reduce the number of input channels.

This is called a **bottleneck layer**.

For example:

```text
Input: 28 × 28 × 192

       1×1 Conv
           |
      28 × 28 × 32
           |
       5×5 Conv
           |
      28 × 28 × 64
```

Reducing channels before expensive convolutions significantly reduces the number of parameters and computations.

## Concatenation

The outputs of all four branches are concatenated along the channel dimension.

Example:

```text
Branch 1: 28 × 28 × 64
Branch 2: 28 × 28 × 128
Branch 3: 28 × 28 × 32
Branch 4: 28 × 28 × 32
```

Final output:

\[
28 \times 28 \times (64+128+32+32)
\]

\[
\boxed{28 \times 28 \times 256}
\]

Height and width remain the same, while the number of channels increases.

Unlike ResNet, which uses element-wise addition for residual connections, Inception uses concatenation to combine feature maps.

## Model Architecture

The custom model consists of:

1. Initial convolution layer
2. Max pooling layer
3. Inception Module 1
4. Inception Module 2
5. Max pooling layer
6. Inception Module 3
7. Global Average Pooling
8. Dropout
9. Fully Connected Classification Layer

### Architecture Flow

```text
Input: 32 × 32 × 3
         |
    Initial Conv
         |
    Max Pooling
         |
 Inception Module 1
         |
 Inception Module 2
         |
    Max Pooling
         |
 Inception Module 3
         |
Global Average Pooling
         |
      Dropout
         |
    Dense (10)
         |
   Softmax Output
```

## Dataset — CIFAR-10

The model uses the CIFAR-10 dataset.

- 60,000 colour images
- Image dimensions: 32 × 32 × 3
- 50,000 training images
- 10,000 testing images
- 10 different object classes

### Classes

Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship and Truck.

## Implementation Details

| Component | Configuration |
|---|---|
| Framework | TensorFlow / Keras |
| Dataset | CIFAR-10 |
| Input Shape | 32 × 32 × 3 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Sparse Categorical Crossentropy |
| Activation | ReLU |
| Output Activation | Softmax |
| Batch Size | 64 |
| Epochs | 15 |
| Dropout | 0.3 |

## Training and Evaluation

The model is trained using the training dataset with a 10% validation split.

Performance is evaluated using:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss
- Test Accuracy
- Test Loss

Accuracy and loss curves are plotted to understand the training behaviour.

## Key Concepts Learned

- Parallel convolution branches
- Multi-scale feature extraction
- 1×1 convolution and channel reduction
- Bottleneck layers
- 3×3 and 5×5 receptive fields
- Max pooling
- Feature map concatenation
- Global Average Pooling

## ResNet vs Inception

| Feature | ResNet | Inception |
|---|---|---|
| Main Idea | Residual Learning | Multi-scale Feature Extraction |
| Architecture | Main path + shortcut | Multiple parallel branches |
| Combination | Element-wise Addition | Channel-wise Concatenation |
| Key Operation | Skip Connection | Multiple filter sizes |
| Main Motivation | Easier training of deep networks | Efficient extraction of different features |

## Limitations

This implementation is a simplified GoogLeNet-inspired architecture, not an exact reproduction of the original GoogLeNet.

It does not include:
- Original auxiliary classifiers
- The complete original GoogLeNet layer configuration
- All original architectural details

## Conclusion

The Inception Network introduces an efficient way to extract features at different spatial scales.

Instead of choosing between 1×1, 3×3 and 5×5 convolutions, it applies them in parallel and concatenates their outputs.

The use of 1×1 convolutions reduces computational cost, making multi-scale feature extraction more practical.

This project demonstrates the fundamental Inception architecture using TensorFlow and Keras.


# MobileNetV2 — Image Classification using CIFAR-10

## Overview

This project implements the MobileNetV2 Convolutional Neural Network (CNN) using TensorFlow and Keras to classify RGB images into 10 different categories.

The objective is to understand how MobileNetV2 achieves computational efficiency using depthwise separable convolutions, inverted residual connections, and linear bottlenecks.

Unlike traditional CNN architectures that use computationally expensive standard convolutions, MobileNetV2 separates spatial feature extraction from channel-wise information mixing.

The implementation builds the MobileNetV2 architecture from scratch and trains it on CIFAR-10.

## Dataset

- Dataset: CIFAR-10
- Training images: 50,000
- Testing images: 10,000
- Original image size: 32 × 32 × 3
- Model input size: 96 × 96 × 3
- Number of classes: 10

## Data Preprocessing

- Resize images from 32 × 32 × 3 to 96 × 96 × 3.
- Normalize pixel values from 0–255 to -1–1.
- Use integer class labels for Sparse Categorical Cross-Entropy.
- Batch size: 128.

Normalization is performed using:

$$
x_{\text{normalized}} = \frac{x}{127.5}-1
$$

This is the input scaling convention commonly used by MobileNetV2.

## Model Architecture

MobileNetV2 consists of an initial convolution, a sequence of inverted residual blocks, a final convolution, global average pooling, and a classification layer.

```mermaid
flowchart TD
    A["Input: 96 × 96 × 3"] --> B["Initial Conv: 48 × 48 × 32"]
    B --> C["Bottleneck: t=1, c=16"]
    C --> D["Bottleneck: t=6, c=24, n=2"]
    D --> E["Bottleneck: t=6, c=32, n=3"]
    E --> F["Bottleneck: t=6, c=64, n=4"]
    F --> G["Bottleneck: t=6, c=96, n=3"]
    G --> H["Bottleneck: t=6, c=160, n=3"]
    H --> I["Bottleneck: t=6, c=320, n=1"]
    I --> J["Final Conv: 3 × 3 × 1280"]
    J --> K["Global Average Pooling: 1280"]
    K --> L["Dense + Softmax: 10 Classes"]
```

### Inverted Residual Block

The inverted residual block is the central building block of MobileNetV2.

```mermaid
flowchart TD
    A["Input Tensor"] --> B["Expansion: 1 × 1 Conv"]
    B --> C["Batch Normalization + ReLU6"]
    C --> D["Depthwise Conv: 3 × 3"]
    D --> E["Batch Normalization + ReLU6"]
    E --> F["Projection: 1 × 1 Conv"]
    F --> G["Batch Normalization"]
    G --> H["Output Tensor"]
    A -.-> I["Shortcut Connection"]
    H --> J{"Stride = 1 and Channels Match?"}
    I --> J
    J -->|Yes| K["Residual Addition"]
    J -->|No| L["No Residual Addition"]
    K --> M["Final Output"]
    L --> M
```

### Overall Architecture Configuration

Here:

- t = Expansion factor
- c = Output channels
- n = Number of repeated blocks
- s = Stride of the first block in each stage

| Stage | Expansion (t) | Output Channels (c) | Repetitions (n) | Stride (s) |
|---|---:|---:|---:|---:|
| Initial Conv | - | 32 | 1 | 2 |
| Bottleneck 1 | 1 | 16 | 1 | 1 |
| Bottleneck 2 | 6 | 24 | 2 | 2 |
| Bottleneck 3 | 6 | 32 | 3 | 2 |
| Bottleneck 4 | 6 | 64 | 4 | 2 |
| Bottleneck 5 | 6 | 96 | 3 | 1 |
| Bottleneck 6 | 6 | 160 | 3 | 2 |
| Bottleneck 7 | 6 | 320 | 1 | 1 |
| Final Conv | - | 1280 | 1 | 1 |

The final convolution is a 1 × 1 convolution, not a 3 × 3 convolution.

## Layer Explanations

### 1. Initial Convolution

The input image passes through a standard 3 × 3 convolution with 32 filters and stride 2.

$$
96 \times 96 \times 3
\rightarrow
48 \times 48 \times 32
$$

This layer performs initial feature extraction and reduces the spatial dimensions by half.

Batch Normalization and ReLU6 are applied after convolution.

### 2. Inverted Residual Block

Unlike traditional residual bottleneck blocks, MobileNetV2 uses an inverted structure.

A typical block performs three main operations:

#### A. Expansion — 1 × 1 Convolution

The input channels are expanded using a 1 × 1 pointwise convolution.

For example, with an expansion factor of 6:

$$
24 \rightarrow 24 \times 6 = 144
$$

The tensor changes from:

$$
56 \times 56 \times 24
\rightarrow
56 \times 56 \times 144
$$

This increases the channel dimension before spatial feature extraction.

The expansion layer is skipped when the expansion factor is 1.

#### B. Depthwise Convolution — 3 × 3

Depthwise convolution performs spatial feature extraction independently in each channel.

For an expanded tensor of:

$$
56 \times 56 \times 144
$$

A 3 × 3 depthwise convolution applies 144 separate spatial filters, one per input channel.

Unlike standard convolution, it does not combine information across different channels.

This significantly reduces computational cost.

#### C. Linear Projection — 1 × 1 Convolution

After depthwise convolution, a 1 × 1 convolution reduces the expanded channels to the required output channels.

For example:

$$
56 \times 56 \times 144
\rightarrow
56 \times 56 \times 32
$$

This operation combines information across channels and creates a compact representation.

It is called a linear projection because no ReLU activation is applied after this projection.

### 3. Why Depthwise Separable Convolution?

A standard convolution performs spatial filtering and channel mixing simultaneously.

MobileNet separates these operations into:

1. Depthwise convolution for spatial feature extraction.
2. Pointwise convolution for channel-wise information mixing.

For a standard convolution:

$$
P_{\text{standard}} =
K^2 C_{in} C_{out}
$$

For a depthwise separable convolution:

$$
P_{\text{separable}} =
K^2 C_{in} + C_{in}C_{out}
$$

The ratio is:

$$
\frac{P_{\text{separable}}}{P_{\text{standard}}}
=
\frac{1}{C_{out}}+\frac{1}{K^2}
$$

For a 3 × 3 convolution with 128 output channels:

$$
\frac{1}{128}+\frac{1}{9}
\approx 0.118
$$

This means approximately 11.8% of the standard convolution's weights are required, ignoring biases.

### 4. Inverted Residual Connection

Traditional ResNet bottleneck blocks generally follow:

```text
Wide → Narrow → Wide
```

MobileNetV2 follows:

```text
Narrow → Wide → Narrow
```

The residual connection operates between the narrow input and narrow output representations.

The shortcut is added only when:

- Stride = 1.
- Input channels = Output channels.

Mathematically:

$$
Y = F(X) + X
$$

If the spatial dimensions or channel dimensions differ, the shortcut addition is not performed in this implementation.

### 5. Linear Bottleneck

The final projection layer does not use ReLU.

ReLU is defined as:

$$
ReLU(x)=\max(0,x)
$$

It removes negative activations.

When the feature representation is compressed into a low-dimensional space, applying ReLU can destroy useful information.

Therefore, MobileNetV2 uses a linear projection at the narrow bottleneck.

The key idea is to preserve information during dimensional compression.

### 6. ReLU6 Activation

MobileNetV2 uses ReLU6 in its expansion and depthwise layers.

$$
ReLU6(x)=\min(\max(0,x),6)
$$

Unlike ordinary ReLU, it restricts activations to the range 0–6.

This bounded activation is useful for efficient low-precision and mobile-device computation.

### 7. Final Convolution

After all inverted residual blocks, a final 1 × 1 convolution expands the feature representation to 1280 channels.

For the 96 × 96 input used here:

$$
3 \times 3 \times 320
\rightarrow
3 \times 3 \times 1280
$$

Batch Normalization and ReLU6 are applied afterward.

### 8. Global Average Pooling

Global Average Pooling calculates the average of every spatial feature map.

For an input of:

$$
3 \times 3 \times 1280
$$

The output becomes:

$$
1280
$$

Each of the 1280 channels produces one average value.

This avoids using a large fully connected layer after flattening.

### 9. Output Layer and Softmax

The final Dense layer contains 10 neurons, corresponding to the 10 CIFAR-10 classes.

Softmax converts the output logits into class probabilities.

$$
P(y=i)=
\frac{e^{z_i}}{\sum_{j=1}^{10}e^{z_j}}
$$

The predicted class is the one with the highest probability.

## Loss Function and Training

Sparse Categorical Cross-Entropy is used because the CIFAR-10 labels are integer class indices rather than one-hot encoded vectors.

For one training example:

$$
L=-\ln(p_y)
$$

Here, $p_y$ represents the probability assigned to the correct class.

Training follows this sequence:

1. Pass a batch of preprocessed images through MobileNetV2.
2. Generate class probabilities using the Softmax output.
3. Calculate the cross-entropy loss.
4. Use backpropagation to calculate gradients.
5. Update trainable parameters using the Adam optimizer.
6. Repeat the process across batches and epochs.

## Parameter Calculation

For a standard convolution with bias:

```text
Parameters = (Kernel Height × Kernel Width × Input Channels + 1)
             × Number of Filters
```

For a depthwise convolution:

```text
Parameters = (Kernel Height × Kernel Width + 1)
             × Input Channels
```

For a pointwise 1 × 1 convolution with bias:

```text
Parameters = (Input Channels + 1) × Output Channels
```

Consider an inverted residual block with:

- Input channels = 24
- Expansion factor = 6
- Expanded channels = 144
- Output channels = 32
- Kernel size = 3 × 3

The expansion convolution has:

$$
(24+1)\times144=3600
$$

The depthwise convolution has:

$$
(3\times3+1)\times144=1440
$$

The projection convolution has:

$$
(144+1)\times32=4640
$$

Total convolution parameters:

$$
3600+1440+4640=9680
$$

Batch Normalization parameters are excluded from this calculation.

## MobileNetV1 vs MobileNetV2

| Feature | MobileNetV1 | MobileNetV2 |
|---|---|---|
| Main Building Block | Depthwise Separable Conv | Inverted Residual Block |
| Expansion Layer | No | Yes |
| Linear Bottleneck | No | Yes |
| Residual Connections | No | Yes |
| Depthwise Convolution | Yes | Yes |
| Main Improvement | Computational efficiency | Improved feature representation and efficiency |

## Running the Project

1. Install the required packages or open the notebook in Google Colab.

   ```bash
   pip install tensorflow numpy matplotlib
   ```

2. Open `MobileNetV2_CIFAR10.ipynb`.
3. Enable GPU acceleration in Google Colab if available.
4. Run the notebook cells in order.
5. Load the CIFAR-10 dataset, preprocess the images, build MobileNetV2, train the model, and evaluate its performance.

The trained model is saved as `mobilenetv2_cifar10.keras`.

It can be loaded without training again:

```python
import tensorflow as tf

model = tf.keras.models.load_model("mobilenetv2_cifar10.keras")
```

## Results

The notebook includes:

- Model architecture and parameter summary.
- Training accuracy and validation accuracy.
- Training loss and validation loss.
- Test loss and test accuracy.
- Sample predictions with actual and predicted labels.

Report the measured test accuracy and loss from the notebook rather than assuming a benchmark result.

## Technologies

Python · TensorFlow · Keras · NumPy · Matplotlib

## Learning Outcomes

- Depthwise separable convolutions and computational efficiency.
- Expansion and projection using 1 × 1 convolutions.
- Inverted residual connections.
- Linear bottlenecks and information preservation.
- ReLU6 activation.
- Global average pooling.
- Tensor dimension and parameter calculations.
- Forward propagation, backpropagation and model evaluation.

## Reference

Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L. C., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2018.

https://arxiv.org/abs/1801.04381

---

**Author:** Punit Kumar

# EfficientNet – CNN Architecture

## 1. What is EfficientNet?

EfficientNet is a family of CNN architectures introduced by **Mingxing Tan and Quoc V. Le (2019)**.

Its main idea is **Compound Scaling**: instead of increasing only the depth, width, or input resolution of a CNN, EfficientNet scales all three together in a balanced way.

### Why do we need EfficientNet?

When increasing the size of a CNN, we have three choices:

- **Depth:** Add more layers.
- **Width:** Add more filters/channels to layers.
- **Resolution:** Increase the input image size.

Scaling only one dimension has limitations:

- Increasing depth alone can make training difficult.
- Increasing width alone may not capture more complex features effectively.
- Increasing resolution alone can increase computation without making the network sufficiently powerful.

EfficientNet solves this by scaling all three dimensions together.

---

## 2. Compound Scaling

This is the central idea behind EfficientNet.

EfficientNet uses three scaling factors:

\[
\text{Depth} = \alpha^\phi
\]

\[
\text{Width} = \beta^\phi
\]

\[
\text{Resolution} = \gamma^\phi
\]

Where:

- \(\alpha\) controls network depth.
- \(\beta\) controls network width.
- \(\gamma\) controls input resolution.
- \(\phi\) controls the overall model size.

The scaling factors are selected so that:

\[
\alpha \times \beta^2 \times \gamma^2 \approx 2
\]

This means increasing \(\phi\) by 1 approximately doubles the computational resources.

### Intuition

Imagine training a CNN to recognize objects:

1. More depth helps it learn more complex features.
2. More width allows it to learn more features in parallel.
3. More resolution helps it capture finer image details.

EfficientNet increases all three in a balanced manner instead of focusing on just one.

---

## 3. EfficientNet Architecture

EfficientNet uses several important building blocks.

### A. MBConv Block

MBConv stands for **Mobile Inverted Bottleneck Convolution**.

It is inspired by MobileNetV2.

Its main operations are:

1. **Expansion:** A 1×1 convolution increases the number of channels.
2. **Depthwise Convolution:** A spatial convolution is applied independently to each channel.
3. **Squeeze-and-Excitation:** The network learns which channels are more important.
4. **Projection:** A 1×1 convolution reduces the number of channels.
5. **Skip Connection:** When input and output dimensions match, the input can be added to the output.

### B. Squeeze-and-Excitation (SE)

SE helps the network understand which feature channels are important.

The process:

1. **Squeeze:** Global Average Pooling converts each channel into a single value.
2. **Excitation:** Small fully connected layers learn channel importance.
3. **Recalibration:** Each channel is multiplied by its learned importance score.

This allows the network to emphasize useful features and reduce less useful ones.

---

## 4. EfficientNet Model Family

EfficientNet contains multiple model sizes:

| Model | Description |
|---|---|
| EfficientNet-B0 | Baseline architecture |
| EfficientNet-B1 | Slightly larger |
| EfficientNet-B2 | Larger than B1 |
| EfficientNet-B3 | Larger than B2 |
| EfficientNet-B4 | Larger than B3 |
| EfficientNet-B5 | Larger than B4 |
| EfficientNet-B6 | Larger than B5 |
| EfficientNet-B7 | Largest in the original family |

B0 is the baseline model. B1–B7 are created using compound scaling.

---

## 5. EfficientNet vs Previous Architectures

| Architecture | Main Innovation |
|---|---|
| LeNet | Early CNN architecture |
| AlexNet | Deep CNN with ReLU and GPU training |
| VGG | Simple architecture with stacked 3×3 convolutions |
| Inception | Parallel filters of different sizes |
| ResNet | Skip connections to train very deep networks |
| MobileNet | Depthwise separable convolutions for efficiency |
| MobileNetV2 | Inverted residual blocks and linear bottlenecks |
| EfficientNet | Compound scaling of depth, width and resolution |

### MobileNetV2 vs EfficientNet

**MobileNetV2:**
- Focuses on making individual convolution blocks computationally efficient.
- Uses inverted residual blocks and depthwise convolutions.

**EfficientNet:**
- Focuses on making the entire CNN scale efficiently.
- Uses compound scaling.
- Uses MBConv blocks and SE modules.

The important distinction:

> MobileNetV2 improves the efficiency of the building blocks, while EfficientNet improves how the overall network is scaled.

---

## 6. Key Takeaways

- EfficientNet is a family of efficient CNN architectures.
- Its central innovation is Compound Scaling.
- It scales depth, width and resolution together.
- It uses MBConv blocks inspired by MobileNetV2.
- It uses Squeeze-and-Excitation to learn channel importance.
- EfficientNet-B0 is the baseline; B1–B7 are progressively scaled versions.

## 7. References

- Paper: [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)
- Authors: Mingxing Tan and Quoc V. Le
- Year: 2019
- Course: DeepLearning.AI – Convolutional Neural Networks (Coursera)
