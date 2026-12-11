# Product Requirements Document (PRD) — MNIST Classification

## 1. Product Summary
A comparative machine-learning project that classifies handwritten digits and demonstrates the performance difference between a Perceptron, ANN and CNN.

## 2. Problem
A beginner-friendly image-classification benchmark helps explain how increasingly expressive neural architectures learn visual patterns.

## 3. Target Users
- Students learning neural networks.
- Developers exploring image classification.
- Reviewers interested in a clear, reproducible model comparison.

## 4. User Stories
- As a developer, I can train each of the three model types.
- As a reviewer, I can compare their test accuracies.
- As a user, I can provide a digit image for classification if an inference interface is implemented.
- As a learner, I can inspect the model definitions and training process.

## 5. Functional Requirements
1. Load MNIST data.
2. Preprocess inputs appropriately for each architecture.
3. Train Perceptron, ANN and CNN models.
4. Use the same five-epoch comparison protocol.
5. Evaluate all models on the same test set.
6. Report test accuracy and model configuration.
7. Optionally provide a prediction script or UI for custom images.

## 6. Non-Functional Requirements
- Reproducible experiment configuration.
- Clear separation of training and test data.
- Consistent evaluation methodology.
- Simple installation and execution instructions.

## 7. Acceptance Criteria
- All three models train successfully.
- Test accuracy is reported for each model.
- Comparison table is included in the README.
- Model architecture and preprocessing are documented.
- Any inference interface is documented and tested if included.

## 8. Reported Benchmark
Perceptron: 90.84%; ANN: 97.56%; CNN: 99.13% test accuracy after five epochs in the reported experiment. Results may vary with implementation and random seed.

## 9. Release Checklist
- [ ] Dataset source and loading instructions
- [ ] Preprocessing description
- [ ] Model architecture summaries
- [ ] Training/evaluation instructions
- [ ] Comparison table
- [ ] Confusion matrix or sample predictions (recommended)
- [ ] Environment/requirements file
