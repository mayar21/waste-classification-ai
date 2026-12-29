# Waste Classification AI

This project implements a deep learning model for classifying different types of waste materials using computer vision.

## Project Overview

The project uses a MobileNetV2 neural network to classify waste materials into 6 categories:
- Cardboard
- Glass  
- Metal
- Paper
- Plastic
- Trash

## Project Structure

```
python_AI2/
├── dataset/                 # Raw dataset
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   ├── paper/
│   ├── plastic/
│   └── trash/
├── src/                    # Source code
│   ├── main.py            # Dataset splitting script
│   ├── model.py           # Model training script
│   ├── evalution.py       # Model evaluation script
│   ├── dataloader.py      # Data loading utilities (empty)
│   ├── preprocessing.py   # Data preprocessing
│   └── uititlies.py       # Utility functions (empty)
├── processed/             # Processed data
├── result/                # Evaluation results and plots
└── waste_classifier.pth   # Trained model weights
```

## Requirements

- Python 3.x
- PyTorch
- TorchVision
- Matplotlib
- Seaborn
- Scikit-learn
- Pandas
- NumPy

## Usage

### 1. Dataset Preparation

Run the dataset splitting script to divide the dataset into training and validation sets:

```bash
python src/main.py
```

### 2. Model Training

Train the MobileNetV2 model:

```bash
python src/model.py
```

### 3. Model Evaluation

Evaluate the trained model and generate performance plots:

```bash
python src/evalution.py
```

## Model Performance

The model is trained for 20 epochs with the following hyperparameters:
- Batch size: 32
- Learning rate: 0.00001
- Optimizer: Adam
- Loss function: Cross-Entropy Loss

## Results

Evaluation results including confusion matrix, classification metrics, ROC curves, and misclassified samples are saved in the `result/` directory.

## License

This project is open source and available under the MIT License.