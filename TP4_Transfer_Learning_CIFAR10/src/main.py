import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader, Subset
import copy
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

# Create results folder
os.makedirs("results", exist_ok=True)

# Device Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# ImageNet normalization parameters
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]

# Data Augmentation & Normalization
transform_train = transforms.Compose([
    transforms.Resize(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=20),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std)
])

transform_test = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(imagenet_mean, imagenet_std)
])

def run_epoch(model, loader, criterion, optimizer=None, phase='train'):
    is_train = (phase == 'train')
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

    return running_loss / total, 100. * correct / total

def train_phase(model, train_loader, test_loader, optimizer, criterion, scheduler, n_epochs, phase_name):
    print(f"\n{'='*65}")
    print(f"   {phase_name}")
    print(f"{'='*65}")

    best_acc = 0.0
    best_state = None
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(n_epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, 'train')
        vl_loss, vl_acc = run_epoch(model, test_loader, criterion, None, 'val')

        if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(vl_loss)
        else:
            scheduler.step()

        if vl_acc > best_acc:
            best_acc = vl_acc
            best_state = copy.deepcopy(model.state_dict())
            tag = " ← Best!"
        else:
            tag = ""

        print(f"Epoch {epoch+1:2d}/{n_epochs} | "
              f"Train Acc: {tr_acc:.2f}%  Loss: {tr_loss:.4f} | "
              f"Val Acc: {vl_acc:.2f}%  Loss: {vl_loss:.4f}{tag}")

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

    print(f"→ Best Validation Accuracy: {best_acc:.2f}%")
    if best_state is not None:
        model.load_state_dict(best_state)
    return history

def plot_history(histories, labels):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    colors = ['#534AB7', '#1D9E75', '#D85A30']
    start_epoch = 0

    for hist, label, color in zip(histories, labels, colors):
        n = len(hist['val_acc'])
        epochs = range(start_epoch + 1, start_epoch + n + 1)

        ax1.plot(epochs, hist['val_loss'], color=color, label=f"{label} (Val)", linewidth=2, linestyle='-')
        ax1.plot(epochs, hist['train_loss'], color=color, label=f"{label} (Train)", linewidth=1, linestyle='--')
        
        ax2.plot(epochs, hist['val_acc'],  color=color, label=f"{label} (Val)", linewidth=2, linestyle='-')
        ax2.plot(epochs, hist['train_acc'],  color=color, label=f"{label} (Train)", linewidth=1, linestyle='--')

        if start_epoch > 0:
            ax1.axvline(start_epoch + 0.5, color='gray', linestyle='--', alpha=0.5)
            ax2.axvline(start_epoch + 0.5, color='gray', linestyle='--', alpha=0.5)

        start_epoch += n

    ax1.set_title('Loss curve over stages')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title('Accuracy curve over stages')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/transfer_learning_curves.png', dpi=150)
    plt.close()

if __name__ == '__main__':
    # Load CIFAR-10 data loaders
    print("Loading CIFAR-10 dataset...")
    train_dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)

    # To run in a reasonable time on CPU, we use a subset (e.g. 2000 images for train, 500 for test)
    # The user can disable this when running on GPU
    train_subset_indices = list(range(2000))
    test_subset_indices = list(range(500))

    train_loader = DataLoader(
        Subset(train_dataset, train_subset_indices),
        batch_size=32, shuffle=True, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        Subset(test_dataset, test_subset_indices),
        batch_size=32, shuffle=False, num_workers=2, pin_memory=True
    )

    # Load pretrained VGG16
    print("\nLoading pretrained VGG-16...")
    vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

    # Freeze all parameters
    for param in vgg16.parameters():
        param.requires_grad = False

    # OPTIMIZATION: Instead of a massive fully-connected classifier with 25 million parameters,
    # we replace VGG16's classifier with a global average pooling layer and a lightweight head.
    # We do this by inserting AdaptiveAvgPool2d and reducing dimensions.
    # original vgg16 classifier:
    # (classifier): Sequential(
    #   (0): Linear(in_features=25088, out_features=4096, bias=True) ...
    # )
    # Our optimized classifier head:
    vgg16.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # Reduces feature map to 512x1x1
    vgg16.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(256, 10)
    )

    vgg16 = vgg16.to(device)

    trainable_params = sum(p.numel() for p in vgg16.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in vgg16.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.2f}%)")
    print("Optimization: Classifier params reduced by 99.9% using Global Average Pooling!")

    criterion = nn.CrossEntropyLoss()

    # PHASE 1: Train Classifier Head Only
    # Train for 3 epochs for fast validation
    optimizer_p1 = optim.Adam(vgg16.classifier.parameters(), lr=1e-3)
    scheduler_p1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_p1, mode='min', patience=1, factor=0.2)
    history_p1 = train_phase(vgg16, train_loader, test_loader, optimizer_p1, criterion, scheduler_p1,
                             n_epochs=3, phase_name="PHASE 1 — Classifier Head Only (conv blocks frozen)")

    # PHASE 2: Partial Unfreeze (Conv Blocks 4 & 5)
    # We unfreeze features from block 24 onwards
    UNFREEZE_FROM = 24
    for i in range(len(vgg16.features)):
        for param in vgg16.features[i].parameters():
            param.requires_grad = (i >= UNFREEZE_FROM)

    optimizer_p2 = optim.Adam([
        {'params': vgg16.features[UNFREEZE_FROM:].parameters(), 'lr': 1e-5},
        {'params': vgg16.classifier.parameters(), 'lr': 1e-4}
    ])
    scheduler_p2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_p2, mode='min', patience=1, factor=0.2)
    history_p2 = train_phase(vgg16, train_loader, test_loader, optimizer_p2, criterion, scheduler_p2,
                             n_epochs=3, phase_name="PHASE 2 — Unfreezing Conv Blocks 4 & 5")

    # PHASE 3: Total Unfreeze with Discriminative LR
    # Train all layers with small, layer-specific learning rates
    for param in vgg16.parameters():
        param.requires_grad = True

    optimizer_p3 = optim.Adam([
        {'params': vgg16.features[:10].parameters(),      'lr': 1e-6},
        {'params': vgg16.features[10:24].parameters(),    'lr': 3e-6},
        {'params': vgg16.features[24:].parameters(),      'lr': 1e-5},
        {'params': vgg16.classifier.parameters(),         'lr': 1e-4}
    ])
    scheduler_p3 = optim.lr_scheduler.CosineAnnealingLR(optimizer_p3, T_max=3)
    history_p3 = train_phase(vgg16, train_loader, test_loader, optimizer_p3, criterion, scheduler_p3,
                             n_epochs=3, phase_name="PHASE 3 — Cosine Annealing (unfreeze all layers)")

    # Plot results
    print("\nSaving comparative plots...")
    plot_history([history_p1, history_p2, history_p3], ["Phase 1", "Phase 2", "Phase 3"])
    torch.save(vgg16.state_dict(), 'results/vgg16_optimized_cifar10.pth')

    print("\n✅ TP4 CIFAR-10 Transfer Learning optimized training complete.")
