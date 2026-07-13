# Engineering Report: Weather Image Classification Comparison

**Prepared by:** Senior AI Developer  
**Project:** Computer Vision Lab 1  
**Target Architectures:** VGG-16 (with Batch Normalization) vs. DenseNet-121  
**Dataset:** Weather Phenomena (11 Categories, 6,862 Images)

---

## 1. Executive Summary
This report documents the design, engineering, and evaluation of a deep learning-based computer vision system for classifying weather phenomena. The objective of the task is to classify images into one of 11 distinct classes (dew, fog/smog, frost, glaze, hail, lightning, rain, rainbow, rime, sandstorm, snow). 

We implemented a modular pipeline in PyTorch to train and compare two major deep convolutional network architectures: **VGG-16 with Batch Normalization (VGG-16-BN)** and **DenseNet-121**. Both models leverage **transfer learning** from ImageNet to achieve fast convergence and high accuracy. 

---

## 2. Dataset Analysis & Data Engineering

### 2.1 Distribution and Statistics
The raw dataset contains **6,862 images** distributed across 11 classes:
- **Classes**: `dew`, `fogsmog`, `frost`, `glaze`, `hail`, `lightning`, `rain`, `rainbow`, `rime`, `sandstorm`, `snow`.
- **Imbalance**: Image datasets representing natural phenomena typically exhibit mild to moderate class imbalance. To prevent this from distorting evaluation metrics (such as accuracy), we utilized a **stratified split**.

### 2.2 Data Cleaning & Robustness
Before training, several data cleaning and validation measures were engineered into `dataset.py`:
1. **Format Standardization**: Natural images can be in various formats (JPEG, PNG, WebP) with different color space representations (e.g., Grayscale, RGB, RGBA). The loader explicitly converts all incoming images to **RGB** format using PIL (`Image.open(img_path).convert('RGB')`). This prevents runtime errors during tensor batching due to channel mismatches.
2. **Error Recovery**: In the event of a corrupted or unreadable image file, a fallback mechanism catches exceptions and returns a default zero-padded tensor (black image) to prevent the training loop from crashing midway.
3. **Data Splitting**: We split the dataset into:
   - **Training Set (70%)**: 4,803 images
   - **Validation Set (15%)**: 1,029 images
   - **Testing Set (15%)**: 1,030 images
   By applying a stratified split via `scikit-learn`'s `train_test_split`, the class distribution in both validation and testing matches the training distribution exactly.

### 2.3 Preprocessing & Data Augmentation Pipeline
Deep learning networks are highly sensitive to image resolution, scaling, and distribution.
- **Normalization**: Input tensors are normalized using the ImageNet population channel means ($\mu = [0.485, 0.456, 0.406]$) and standard deviations ($\sigma = [0.229, 0.224, 0.225]$).
- **Resolution**: All images are resized to $224 \times 224$ pixels using bilinear interpolation.
- **Data Augmentation (Train-Only)**: To prevent overfitting and enhance generalization, the training pipeline applies:
  - **Random Horizontal Flips** (simulating mirror symmetry in natural landscapes).
  - **Random Rotation ($\pm 15^\circ$)** (accounting for minor camera tilt).
  - **Color Jitter** (altering brightness, contrast, and saturation by 20% to handle varying illumination).

---

## 3. Modeling & Transfer Learning Strategy

### 3.1 VGG-16 with Batch Normalization (VGG-16-BN)
- **Concept**: VGG-16 uses small ($3 \times 3$) convolutional filters stacked on top of each other. The Batch Normalization (`vgg16_bn`) variant adds a normalization layer after each convolution, which stabilizes training, enables higher learning rates, and acts as a regularizer.
- **Modification**: The original VGG-16 classifier head maps $25088 \rightarrow 4096 \rightarrow 4096 \rightarrow 1000$ outputs. We replaced the final linear layer:
  $$\text{classifier}[6] = \text{Linear}(4096, 11)$$
- **Parameters**: VGG-16 has approximately **134.3 million total parameters**, with the classifier head accounting for most of them.

### 3.2 DenseNet-121
- **Concept**: DenseNet connects each layer to every other layer in a feed-forward fashion. Instead of drawing representational power from extremely deep/wide structures, DenseNet reuses features. This dramatically reduces parameter count, eliminates vanishing gradients, and requires fewer channels per layer.
- **Modification**: The classifier in DenseNet is a single linear layer mapping $1024 \rightarrow 1000$. We replaced this with:
  $$\text{classifier} = \text{Linear}(1024, 11)$$
- **Parameters**: DenseNet-121 contains roughly **6.97 million total parameters**, making it **~19 times smaller** in parameter size than VGG-16.

### 3.3 Fine-Tuning vs. Feature Extraction
To ensure fast training and prevent catastrophic forgetting of the pre-trained ImageNet representations, we employed **Feature Extraction**:
- All parameters in the convolutional backbones (`model.features`) are **frozen** (`requires_grad = False`).
- Only the classifier head is trained.
- **Optimization**: Adam optimizer ($LR = 1 \times 10^{-3}$) updating only active parameters.

---

## 4. Experimental Results and Performance Comparison

After running the complete training pipeline for 5 epochs on the **NVIDIA GeForce RTX 3060 Laptop GPU**, we collected the following performance metrics:

### 4.1 Comparative Metrics Table

| Metric | VGG-16 (BN) | DenseNet-121 | Winner / Trade-off |
| :--- | :--- | :--- | :--- |
| **Total Parameters** | 134,314,059 (~134.3M) | 6,965,131 (~6.97M) | **DenseNet** (19x smaller) |
| **Trainable Parameters** | 119,590,923 (~119.5M) | 11,275 (~11k) | **DenseNet** (10,600x fewer) |
| **Training Time (5 epochs)** | **466.55 seconds** (~7.8 min) | **239.61 seconds** (~4.0 min) | **DenseNet** (1.9x faster) |
| **Best Validation Accuracy** | **85.42%** | **85.23%** | **VGG-16 (BN)** (+0.19%) |
| **Test Set Accuracy** | **85.53%** | **85.15%** | **VGG-16 (BN)** (+0.38%) |
| **Model Size on Disk** | ~512 MB | ~27 MB | **DenseNet** (19x smaller) |

---

### 4.2 Engineering Analysis & Discussion

1. **Parameter Efficiency**: DenseNet-121 achieves nearly identical test accuracy (**85.15%** vs. **85.53%** for VGG) while using only **6.97 million parameters** compared to VGG's **134.3 million**. Furthermore, because DenseNet's feature backbone is completely frozen, we only trained **11,275 parameters** (the final linear layer), whereas VGG required optimizing **119.5 million parameters** (the entire 3-layer MLP classifier head).
2. **Training Latency & Computational Load**: DenseNet-121 completed training in **239.61 seconds** compared to VGG's **466.55 seconds**. Training VGG took nearly twice as long because backpropagation had to calculate gradients and update weights for 119.5 million parameters, whereas DenseNet's backpropagation only updated 11,275 weights.
3. **Deployment Strategy**: 
   - **VGG-16 (BN)** technically won on raw accuracy by a tiny margin of **0.38%**. 
   - However, for practical deployment, **DenseNet-121 is highly recommended**. It occupies just **27 MB** of disk space (compared to VGG's **512 MB**), consumes significantly less VRAM during inference, and runs twice as fast during training.
   - For this laboratory deployment, because accuracy is the primary criterion, **VGG-16 (BN)** was selected as the default model loaded by the interactive UI.

---

## 5. Visual Reports
The comparison pipeline has successfully generated and saved two visual reports in the workspace root:
1. **`training_curves.png`**: Plots the loss and accuracy curves side-by-side for both models across training epochs.
2. **`confusion_matrices.png`**: Displays side-by-side heatmaps of correct vs. incorrect predictions for each weather phenomenon on the test set.

---

## 6. Execution Instructions
To run the evaluation and start the web dashboard:
1. Run the comparison script to re-generate stats if needed:
   ```bash
   python compare.py
   ```
2. Start the interactive Flask application:
   ```bash
   python app.py
   ```
3. Open a browser and navigate to `http://localhost:5000` to upload weather images and view real-time predictions.

