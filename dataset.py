import os
import random
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

class WeatherDataset(Dataset):
    """
    A custom PyTorch Dataset for loading weather images.
    """
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        # Open image and convert to RGB (some might be grayscale or RGBA)
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # Fallback if image is corrupted (unlikely, but safe)
            # Create a black image
            image = Image.new('RGB', (224, 224))
        
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_dataloaders(data_dir, batch_size=32, val_split=0.15, test_split=0.15, random_state=42):
    """
    Scans the data directory, performs a stratified train/val/test split,
    and returns DataLoader objects for training, validation, and testing.
    """
    # 1. Scan directory for classes and image paths
    categories = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    
    file_paths = []
    labels = []
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    
    for category in categories:
        cat_dir = os.path.join(data_dir, category)
        cat_idx = class_to_idx[category]
        for fname in os.listdir(cat_dir):
            if fname.lower().endswith(valid_extensions):
                file_paths.append(os.path.join(cat_dir, fname))
                labels.append(cat_idx)
                
    print(f"Found {len(file_paths)} images across {len(categories)} classes.")
    
    # 2. Perform stratified split
    # First split into train and temp (val + test)
    temp_split = val_split + test_split
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        file_paths, labels, test_size=temp_split, stratify=labels, random_state=random_state
    )
    
    # Then split temp into val and test
    val_ratio = val_split / temp_split
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=(1 - val_ratio), stratify=temp_labels, random_state=random_state
    )
    
    print(f"Split sizes: Train={len(train_paths)}, Val={len(val_paths)}, Test={len(test_paths)}")
    
    # 3. Define transforms
    # ImageNet standard normalization parameters
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # 4. Create Datasets
    train_dataset = WeatherDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = WeatherDataset(val_paths, val_labels, transform=val_test_transform)
    test_dataset = WeatherDataset(test_paths, test_labels, transform=val_test_transform)
    
    # 5. Create DataLoaders
    # Use num_workers=0 (simplest/safest on Windows to avoid multiprocessing issues)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, test_loader, categories
