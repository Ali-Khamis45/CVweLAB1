import os
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloaders
from models import get_vgg_model, get_densenet_model

def train_model(model_name, data_dir, epochs=10, batch_size=32, lr=1e-3, freeze=True, save_dir="checkpoints"):
    # 1. Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # 2. Get Dataloaders
    train_loader, val_loader, _, categories = get_dataloaders(
        data_dir=data_dir, 
        batch_size=batch_size
    )
    num_classes = len(categories)
    
    # 3. Initialize Model
    if model_name.lower() == "vgg":
        model = get_vgg_model(num_classes=num_classes, pretrained=True, freeze_features=freeze)
    elif model_name.lower() == "densenet":
        model = get_densenet_model(num_classes=num_classes, pretrained=True, freeze_features=freeze)
    else:
        raise ValueError(f"Unknown model name: {model_name}. Choose 'vgg' or 'densenet'.")
        
    model = model.to(device)
    
    # 4. Optimizer and Loss Function
    criterion = nn.CrossEntropyLoss()
    # Optimize only the parameters that require gradients
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=lr)
    
    # 5. Training loop
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    
    best_val_acc = 0.0
    checkpoint_path = os.path.join(save_dir, f"best_{model_name.lower()}.pth")
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 20)
        
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
            
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects.double().item() / total_samples
        
        # --- Validation Phase ---
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                total_samples += inputs.size(0)
                
        epoch_val_loss = running_loss / total_samples
        epoch_val_acc = running_corrects.double().item() / total_samples
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss:   {epoch_val_loss:.4f} | Val Acc:   {epoch_val_acc:.4f}")
        
        # Save metrics
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        # Save checkpoint if it's the best model so far
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'categories': categories
            }, checkpoint_path)
            print(f"Saved new best model to {checkpoint_path} with Val Acc: {best_val_acc:.4f}")
            
    # Save history to JSON
    history_path = os.path.join(save_dir, f"history_{model_name.lower()}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=4)
        
    print(f"\nTraining for {model_name} completed. Best Val Acc: {best_val_acc:.4f}")
    return history, checkpoint_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train VGG or DenseNet on Weather Dataset")
    parser.add_argument("--model", type=str, required=True, choices=["vgg", "densenet"], help="Model architecture")
    parser.add_argument("--data_dir", type=str, default="dataset", help="Directory of the weather dataset")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--no_freeze", action="store_false", dest="freeze", help="Do not freeze features (fine-tune entire model)")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    
    args = parser.parse_args()
    
    train_model(
        model_name=args.model,
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        freeze=args.freeze,
        save_dir=args.save_dir
    )
