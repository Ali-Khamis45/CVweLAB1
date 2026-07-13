# Weather Image Classification with VGG-16 and DenseNet-121

This repository contains the implementation for **Computer Vision Lab 1**, focused on multi-class weather classification. Using PyTorch, transfer learning, and GPU acceleration, this project trains and evaluates two prominent deep learning architectures—**VGG-16 (with Batch Normalization)** and **DenseNet-121**—on a dataset of 6,862 weather images across 11 distinct classes.

---

## 📂 Codebase Architecture

The project is structured with modularity, scalability, and reproducibility in mind:

- **[`dataset.py`](file:///d:/we/cv/CVweLAB1/dataset.py)**: Handles directory parsing, data validation (e.g., handling corrupted files), stratified splits, and the image transformation pipeline (random flips, rotation, jittering for training; normalization for evaluation).
- **[`models.py`](file:///d:/we/cv/CVweLAB1/models.py)**: Defines the model creation factory. Integrates pre-trained features from ImageNet and adapts classifier heads for the target 11 categories.
- **[`train.py`](file:///d:/we/cv/CVweLAB1/train.py)**: Implements training and validation loops, best-model check-pointing, loss tracking, and GPU execution.
- **[`compare.py`](file:///d:/we/cv/CVweLAB1/compare.py)**: Orchestrates the training of both models, runs predictions on the test set, compares parameter sizes and times, and outputs evaluation charts.
- **`dataset/`**: The folder containing the raw weather images structured by class name.

---

## ⚡ Setup & Installation

### 1. Requirements

Ensure you have Python 3.10+ installed. To install all standard packages:
```bash
pip install -r requirements.txt
```

### 2. GPU Acceleration (CUDA)
To speed up training using a GPU (e.g., NVIDIA RTX 3060), install the GPU-enabled version of PyTorch:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 How to Run the Pipeline

### Option A: Complete Run (Recommended)
To run the full comparison pipeline, which trains both models, evaluates them on the test set, and generates comparative metrics and charts, run:
```bash
python compare.py
```
This script will:
1. Load and split the dataset.
2. Train VGG-16 (BN) for 5 epochs (using checkpoints for the best validation accuracy).
3. Train DenseNet-121 for 5 epochs.
4. Evaluate both on the test set.
5. Print a comparative metrics table.
6. Save visual reports: `training_curves.png` (Loss & Acc) and `confusion_matrices.png` (Heatmaps).

### Option B: Single Model Training
If you want to train a single model individually, you can use `train.py`:
```bash
# Train VGG-16
python train.py --model vgg --epochs 5 --batch_size 32 --lr 0.001

# Train DenseNet-121
python train.py --model densenet --epochs 5 --batch_size 32 --lr 0.001
```

Use the `--no_freeze` flag if you wish to run full fine-tuning (backpropagation through all convolutional layers instead of just training the classifier head).

---

## 📊 Experimental Results & Model Performance

The comparison script was run for 5 epochs on an **NVIDIA GeForce RTX 3060 Laptop GPU** using PyTorch and CUDA. Below is the side-by-side performance of both networks:

| Metric | VGG-16 (with Batch Normalization) | DenseNet-121 | Recommended Choice |
| :--- | :--- | :--- | :--- |
| **Total Parameters** | 134,314,059 (~134.3M) | 6,965,131 (~6.97M) | **DenseNet-121** (19x smaller) |
| **Trainable Parameters** | 119,590,923 (~119.5M) | 11,275 (~11k) | **DenseNet-121** (10,600x fewer) |
| **Training Time (5 epochs)** | 466.55 seconds (~7.8 min) | **239.61 seconds** (~4.0 min) | **DenseNet-121** (2x faster) |
| **Best Validation Accuracy** | **85.42%** | 85.23% | **VGG-16 (BN)** (+0.19%) |
| **Test Set Accuracy** | **85.53%** | 85.15% | **VGG-16 (BN)** (+0.38%) |
| **Checkpoints Size on Disk** | ~1.49 GB | **~28.5 MB** | **DenseNet-121** (50x smaller) |

---

## 📈 Deliverables & Artifacts

After executing the pipeline, the following files will be saved:
- `checkpoints/best_vgg.pth`: Best weight check-point for VGG.
- `checkpoints/best_densenet.pth`: Best weight check-point for DenseNet.
- `checkpoints/history_vgg.json`: Training loss and accuracy per epoch for VGG.
- `checkpoints/history_densenet.json`: Training loss and accuracy per epoch for DenseNet.
- `training_curves.png`: Loss/Accuracy visualization over training epochs.
- `confusion_matrices.png`: Confusion matrices for VGG and DenseNet on the test set.
- `checkpoints/classification_report_vgg.txt`: Precision, Recall, and F1 metrics for VGG.
- `checkpoints/classification_report_densenet.txt`: Precision, Recall, and F1 metrics for DenseNet.

---

## 🖼️ Visualizations & Screenshots

### 1. Training & Validation Performance
The training process tracked accuracy and loss curves for both architectures over 5 epochs:
![Training Curves](docs/screenshots/training_curves.png)

### 2. Side-by-Side Confusion Matrices
Heatmaps showing class-by-class correct classifications and mistakes on the test set:
![Confusion Matrices](docs/screenshots/confusion_matrices.png)

### 3. Interactive Flask Dashboard
A dark glassmorphism dashboard allows you to drag-and-drop weather images for real-time model inference:

**Upload Panel:**
![Dashboard Home](docs/screenshots/dashboard_home.png)

**Prediction & Confidence Distribution Output:**
![Classification Results](docs/screenshots/classification_results.png)

