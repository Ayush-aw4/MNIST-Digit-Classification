# High-Level Design (HLD) — MNIST Classification

## 1. Overview
An image-classification experiment comparing a Perceptron, an Artificial Neural Network (ANN) and a Convolutional Neural Network (CNN) on the MNIST handwritten-digit dataset.

## 2. Goals
- Train three model families on the same classification task.
- Compare test accuracy under a consistent five-epoch protocol.
- Demonstrate why model architecture matters for image data.

## 3. Architecture
```text
MNIST handwritten digit images
            |
            v
       Preprocessing
            |
            v
     Train / test datasets
            |
     +------+------+ 
     |      |      |
     v      v      v
 Perceptron ANN    CNN
     |      |      |
     +------+------+ 
            |
            v
     10-class predictions
            |
            v
   Accuracy / comparison report
```

## 4. Reported Results
Under the reported five-epoch protocol:
- Perceptron: 90.84% test accuracy.
- ANN: 97.56% test accuracy.
- CNN: 99.13% test accuracy.

## 5. Design Considerations
- Keep data preprocessing and evaluation identical across models.
- Flatten images only for architectures that require vector inputs.
- Preserve spatial structure for the CNN.
- Ensure the test set is used only for final evaluation.
- Record random seeds and framework versions.

## 6. Risks
- Results can vary with preprocessing, architecture and random seed.
- Comparing models with different training protocols can be misleading.
- Accuracy does not reveal which digits are confused; a confusion matrix is useful.
