import os
import json
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from dataset import get_dataloaders
from models import get_vgg_model, get_densenet_model
from train import train_model

def get_model_param_count(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

def evaluate_model(model_name, checkpoint_path, test_loader, categories, device):
    print(f"\nEvaluating {model_name} on Test Set...")
    
    # 1. Initialize model skeleton
    num_classes = len(categories)
    if model_name.lower() == "vgg":
        model = get_vgg_model(num_classes=num_classes, pretrained=False, freeze_features=False)
    else:
        model = get_densenet_model(num_classes=num_classes, pretrained=False, freeze_features=False)
        
    # 2. Load trained state dict
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    # 3. Predict
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate accuracy
    test_acc = np.mean(all_preds == all_labels)
    print(f"Test Accuracy for {model_name}: {test_acc:.4f}")
    
    # Classification Report
    report = classification_report(all_labels, all_preds, target_names=categories, output_dict=True)
    report_text = classification_report(all_labels, all_preds, target_names=categories)
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return test_acc, report, report_text, cm

def main():
    data_dir = "dataset"
    epochs = 5
    batch_size = 32
    lr = 1e-3
    save_dir = "checkpoints"
    
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)
    
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    # Load dataset to get loaders and categories
    print("Loading datasets...")
    train_loader, val_loader, test_loader, categories = get_dataloaders(
        data_dir=data_dir, 
        batch_size=batch_size
    )
    num_classes = len(categories)
    
    # --- Train VGG ---
    print("\n" + "="*50)
    print("TRAINING VGG MODEL")
    print("="*50)
    start_time = time.time()
    vgg_history, vgg_checkpoint = train_model(
        model_name="vgg",
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        freeze=True,
        save_dir=save_dir
    )
    vgg_train_time = time.time() - start_time
    print(f"VGG Training Time: {vgg_train_time:.2f} seconds")
    
    # --- Train DenseNet ---
    print("\n" + "="*50)
    print("TRAINING DENSENET MODEL")
    print("="*50)
    start_time = time.time()
    densenet_history, densenet_checkpoint = train_model(
        model_name="densenet",
        data_dir=data_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        freeze=True,
        save_dir=save_dir
    )
    densenet_train_time = time.time() - start_time
    print(f"DenseNet Training Time: {densenet_train_time:.2f} seconds")
    
    # --- Evaluate Models ---
    vgg_test_acc, vgg_report, vgg_report_text, vgg_cm = evaluate_model(
        "VGG", vgg_checkpoint, test_loader, categories, device
    )
    
    densenet_test_acc, densenet_report, densenet_report_text, densenet_cm = evaluate_model(
        "DenseNet", densenet_checkpoint, test_loader, categories, device
    )
    
    # Write Classification Reports to file
    with open(os.path.join(save_dir, "classification_report_vgg.txt"), "w") as f:
        f.write(vgg_report_text)
    with open(os.path.join(save_dir, "classification_report_densenet.txt"), "w") as f:
        f.write(densenet_report_text)
        
    # Model Parameter counts
    temp_vgg = get_vgg_model(num_classes, pretrained=False, freeze_features=True)
    vgg_total, vgg_trainable = get_model_param_count(temp_vgg)
    
    temp_dense = get_densenet_model(num_classes, pretrained=False, freeze_features=True)
    dense_total, dense_trainable = get_model_param_count(temp_dense)
    
    # Print Comparison Table
    print("\n" + "="*60)
    print(f"{'Metric':<25} | {'VGG-16 (BN)':<15} | {'DenseNet-121':<15}")
    print("-"*60)
    print(f"{'Total Parameters':<25} | {vgg_total:,d} | {dense_total:,d}")
    print(f"{'Trainable Parameters':<25} | {vgg_trainable:,d} | {dense_trainable:,d}")
    print(f"{'Training Time (sec)':<25} | {vgg_train_time:.2f} | {densenet_train_time:.2f}")
    print(f"{'Best Val Accuracy':<25} | {max(vgg_history['val_acc']):.4f} | {max(densenet_history['val_acc']):.4f}")
    print(f"{'Test Set Accuracy':<25} | {vgg_test_acc:.4f} | {densenet_test_acc:.4f}")
    print("="*60)
    
    # Save comparison stats as JSON
    comparison_stats = {
        "vgg": {
            "total_params": vgg_total,
            "trainable_params": vgg_trainable,
            "train_time_sec": vgg_train_time,
            "best_val_acc": max(vgg_history['val_acc']),
            "test_acc": vgg_test_acc
        },
        "densenet": {
            "total_params": dense_total,
            "trainable_params": dense_trainable,
            "train_time_sec": densenet_train_time,
            "best_val_acc": max(densenet_history['val_acc']),
            "test_acc": densenet_test_acc
        }
    }
    with open(os.path.join(save_dir, "comparison_stats.json"), "w") as f:
        json.dump(comparison_stats, f, indent=4)
        
    # --- Generate Plots (Rich Aesthetics) ---
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # 1. Training Curves Plot (Loss and Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs_range = range(1, epochs + 1)
    
    # Accuracy Plot
    axes[0].plot(epochs_range, vgg_history['train_acc'], 'o--', color='#3F51B5', label='VGG Train Acc', linewidth=2)
    axes[0].plot(epochs_range, vgg_history['val_acc'], 's-', color='#3F51B5', label='VGG Val Acc', linewidth=2)
    axes[0].plot(epochs_range, densenet_history['train_acc'], 'o--', color='#4CAF50', label='DenseNet Train Acc', linewidth=2)
    axes[0].plot(epochs_range, densenet_history['val_acc'], 's-', color='#4CAF50', label='DenseNet Val Acc', linewidth=2)
    axes[0].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('Epochs', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    axes[0].set_ylim(0, 1.05)
    
    # Loss Plot
    axes[1].plot(epochs_range, vgg_history['train_loss'], 'o--', color='#E91E63', label='VGG Train Loss', linewidth=2)
    axes[1].plot(epochs_range, vgg_history['val_loss'], 's-', color='#E91E63', label='VGG Val Loss', linewidth=2)
    axes[1].plot(epochs_range, densenet_history['train_loss'], 'o--', color='#FF9800', label='DenseNet Train Loss', linewidth=2)
    axes[1].plot(epochs_range, densenet_history['val_loss'], 's-', color='#FF9800', label='DenseNet Val Loss', linewidth=2)
    axes[1].set_title('Training and Validation Loss', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('Epochs', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Confusion Matrices Side-by-Side Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # VGG Confusion Matrix
    sns.heatmap(vgg_cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories, ax=axes[0])
    axes[0].set_title(f'VGG-16 (BN) Confusion Matrix\n(Test Acc: {vgg_test_acc:.4f})', fontsize=14, fontweight='bold', pad=15)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].set_ylabel('True Label', fontsize=12)
    
    # DenseNet Confusion Matrix
    sns.heatmap(densenet_cm, annot=True, fmt='d', cmap='Greens', xticklabels=categories, yticklabels=categories, ax=axes[1])
    axes[1].set_title(f'DenseNet-121 Confusion Matrix\n(Test Acc: {densenet_test_acc:.4f})', fontsize=14, fontweight='bold', pad=15)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].set_ylabel('True Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nVisualizations successfully saved as 'training_curves.png' and 'confusion_matrices.png'.")

if __name__ == "__main__":
    main()
