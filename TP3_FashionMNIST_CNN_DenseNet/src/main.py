import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from torchvision import transforms, models
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
import os
from tqdm import tqdm

# Create results directory
os.makedirs("results", exist_ok=True)

# Device Configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}\n")

# Specify the image classes
classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# =====================================================================
# PART A: Custom CNN (FashionCNN) with BatchNorm and Dropout
# =====================================================================
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        # After first pool: 28x28 -> 14x14
        # After second conv + pool: (14-3+1)=12 -> pool(2)=6x6
        self.fc1 = nn.Linear(in_features=64 * 6 * 6, out_features=600)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(in_features=600, out_features=120)
        self.fc3 = nn.Linear(in_features=120, out_features=10)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = self.drop(out)
        out = F.relu(self.fc2(out))
        out = self.fc3(out)
        return out

# =====================================================================
# PART B: Transfer Learning with ResNet18 (Adapting Grayscale to RGB)
# =====================================================================
class GrayscaleToRGBTransform:
    """Transform class to convert 1-channel grayscale to 3-channel RGB for ImageNet models."""
    def __call__(self, image):
        if image.shape[0] == 1:
            image = torch.cat([image, image, image], dim=0)
        return image

# =====================================================================
# Helper Training & Evaluation Functions
# =====================================================================
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=5):
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = 100. * correct_train / total_train
        
        # Validation
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
                
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = 100. * correct_val / total_val
        
        print(f"Loss: {epoch_train_loss:.4f} | Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%")
        
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)
        
    return history

def plot_and_save_curves(history, model_name):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.title(f'{model_name} - Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train Acc')
    plt.plot(epochs, history['val_acc'], 'r-', label='Val Acc')
    plt.title(f'{model_name} - Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"results/{model_name.lower().replace(' ', '_')}_curves.png", dpi=150)
    plt.close()

# =====================================================================
# Main execution flow
# =====================================================================
if __name__ == '__main__':
    print("--- Part 1: Training Custom FashionCNN (From Scratch) ---")
    
    # Grayscale transform for Custom CNN
    custom_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_data = torchvision.datasets.FashionMNIST(root='data', train=True, download=True, transform=custom_transform)
    test_data = torchvision.datasets.FashionMNIST(root='data', train=False, download=True, transform=custom_transform)
    
    # We can use standard datasets here
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    
    fashion_cnn = FashionCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(fashion_cnn.parameters(), lr=0.001)
    
    history_custom = train_model(fashion_cnn, train_loader, test_loader, criterion, optimizer, epochs=5)
    plot_and_save_curves(history_custom, "Custom FashionCNN")
    
    print("\n--- Part 2: Fine-Tuning Pretrained ResNet18 (Transfer Learning) ---")
    # Resnet18 takes RGB images. We use custom transforms to map Grayscale to 3-channel and resize to 224x224.
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std  = [0.229, 0.224, 0.225]
    
    tl_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        GrayscaleToRGBTransform(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
    ])
    
    # Reload datasets with new transforms
    tl_train_data = torchvision.datasets.FashionMNIST(root='data', train=True, download=True, transform=tl_transform)
    tl_test_data = torchvision.datasets.FashionMNIST(root='data', train=False, download=True, transform=tl_transform)
    
    # To run quickly in this script, we take a subset of FashionMNIST for Transfer Learning (otherwise 224x224 on 60,000 images is extremely slow on CPU)
    # We take 2000 images for training and 500 for validation to prove the concept without hanging the build
    train_subset_indices = list(range(2000))
    test_subset_indices = list(range(500))
    
    tl_train_loader = DataLoader(Subset(tl_train_data, train_subset_indices), batch_size=32, shuffle=True)
    tl_test_loader = DataLoader(Subset(tl_test_data, test_subset_indices), batch_size=32, shuffle=False)
    
    # Load pretrained ResNet18
    resnet_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    
    # Freeze backbone parameters
    for param in resnet_model.parameters():
        param.requires_grad = False
        
    # Replace final fully connected layer for FashionMNIST (10 classes)
    resnet_model.fc = nn.Sequential(
        nn.Linear(resnet_model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, 10)
    )
    
    resnet_model = resnet_model.to(device)
    
    # Optimizer (only trains the new classifier head)
    optimizer_tl = optim.Adam(resnet_model.fc.parameters(), lr=0.001)
    
    history_tl = train_model(resnet_model, tl_train_loader, tl_test_loader, criterion, optimizer_tl, epochs=3)
    plot_and_save_curves(history_tl, "Transfer Learning ResNet18")
    
    print("\n✅ TP3 FashionMNIST model training and evaluation completed. Figures saved in 'results/'.")
