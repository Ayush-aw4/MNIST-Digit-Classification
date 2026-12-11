# Low-Level Design (LLD) — MNIST Classification

## 1. Modules
| Module | Responsibility |
|---|---|
| Dataset loader | Load MNIST train/test images and labels |
| Preprocessor | Normalize pixel values and prepare model-specific shapes |
| Perceptron builder | Construct the baseline classifier |
| ANN builder | Construct the fully connected neural network |
| CNN builder | Construct the convolutional classifier |
| Trainer | Train each model for the same five-epoch protocol |
| Evaluator | Calculate test accuracy and optional confusion matrix |
| Comparison utility | Present metrics in a consistent table |

## 2. Input Contract
- Input: grayscale handwritten-digit image.
- Original MNIST image size: 28 × 28 pixels (confirm the actual loader output).
- Target: integer class from 0 through 9.
- Normalize pixel values using one documented method and apply it consistently.

## 3. Model Inputs
- Perceptron: flattened image vector.
- ANN: flattened image vector.
- CNN: image tensor retaining height and width, with a channel dimension as required by the framework.

Document exact layer sizes, activations, optimizer, loss, batch size and learning rate from the source code; these details are not specified in the resume.

## 4. Training and Evaluation
1. Load the official training and test partitions.
2. Apply preprocessing.
3. Initialize each model.
4. Train each for five epochs using the same documented evaluation protocol.
5. Evaluate once on the test set.
6. Record accuracy and, ideally, per-class precision/recall and confusion matrix.
7. Compare results in a table.

## 5. Tests
- Input shape and dtype validation.
- Labels remain in the range 0–9.
- Model output has ten class scores.
- Training completes for all three architectures.
- Evaluation uses the same held-out test examples.
- Saved model reloads and predicts on a sample image.

## 6. Reproducibility
Record framework version, preprocessing, model definitions, random seeds, optimizer settings, batch size and epoch count. The resume confirms five epochs and the three reported test accuracies; fill other values from the implementation.
