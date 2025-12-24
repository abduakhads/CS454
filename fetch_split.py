import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

BATCH_SIZE = 64
DATA_DIR = './data'

transform = transforms.Compose([
    transforms.ToTensor(),
])

train_dataset = torchvision.datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

def visualize_split(loader):

    # one batch of images
    dataiter = iter(loader)
    images, labels = next(dataiter) # images are [Batch, 1, 28, 28]

    # top: 0 -> 14
    # bottom: 14 -> 28
    inputs = images[:, :, :14, :]  
    targets = images[:, :, 14:, :] 
    
    print(f"original shape: {images.shape}")
    print(f"input shape:    {inputs.shape}")
    print(f"target shape:{targets.shape}")

    fig, axes = plt.subplots(3, 10, figsize=(15, 6))
    
    for i in range(10):
        ax = axes[0, i]
        ax.imshow(images[i].squeeze(), cmap='gray')
        ax.axis('off')
        if i == 5: ax.set_title("Original (28x28)")

        ax = axes[1, i]
        ax.imshow(inputs[i].squeeze(), cmap='gray')
        ax.axis('off')
        if i == 5: ax.set_title("top half: (0-14)")

        ax = axes[2, i]
        ax.imshow(targets[i].squeeze(), cmap='gray')
        ax.axis('off')
        if i == 5: ax.set_title("bottom half: (14-28)")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Loading data and verifying split...")
    visualize_split(train_loader)