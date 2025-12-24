import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import platform
import os


BATCH_SIZE = 256
EPOCHS = 20
LEARNING_RATE = 0.001

# metal section
if platform.system() == "Darwin":
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
else:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"using device: {device}\n\n")


# prefetch if not already done
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)




class AutoencoderBasic(nn.Module):
    def __init__(self):
        super(AutoencoderBasic, self).__init__()
        self.name = "Basic Architecture"
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 7, 128),
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(nn.Linear(128, 32 * 4 * 7), nn.ReLU())
        self.unflatten = nn.Unflatten(1, (32, 4, 7))
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=(0, 1)), 
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=(1, 1)),  
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder_fc(x)
        x = self.unflatten(x)
        return self.decoder_cnn(x)


class AutoencoderDeep(nn.Module):
    def __init__(self):
        super(AutoencoderDeep, self).__init__()
        self.name = "Deep Architecture"
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 7, 64), 
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(nn.Linear(64, 32 * 4 * 7), nn.ReLU())
        self.unflatten = nn.Unflatten(1, (32, 4, 7))
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=(0, 1)), 
            nn.ReLU(),
            nn.ConvTranspose2d(16, 8, 3, stride=2, padding=1, output_padding=(1, 1)), 
            nn.ReLU(),
            nn.ConvTranspose2d(8, 1, 3, stride=1, padding=1), 
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder_fc(x)
        x = self.unflatten(x)
        return self.decoder_cnn(x)


class AutoencoderWide(nn.Module):
    def __init__(self):
        super(AutoencoderWide, self).__init__()
        self.name = "Wide Architecture"
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 7, 256), 
            nn.ReLU()
        )
        self.decoder_fc = nn.Sequential(nn.Linear(256, 64 * 4 * 7), nn.ReLU())
        self.unflatten = nn.Unflatten(1, (64, 4, 7))
        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=(0, 1)), 
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=(1, 1)), 
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder_fc(x)
        x = self.unflatten(x)
        return self.decoder_cnn(x)



def train_epoch(model, dataloader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    for images, _ in dataloader:
        images = images.to(device)

        # top: 0 -> 14
        # bottom: 14 -> 28
        inputs = images[:, :, :14, :]
        targets = images[:, :, 14:, :]
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    return running_loss / len(dataloader.dataset)

def evaluate_epoch(model, dataloader, criterion):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, _ in dataloader:
            images = images.to(device)
            inputs = images[:, :, :14, :]
            targets = images[:, :, 14:, :]
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * images.size(0)
            
    return running_loss / len(dataloader.dataset)



def generate_reconstruction_plot(model, dataset):
    model.eval()
    
    samples = {}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    
    for img, label in loader:
        label = label.item()
        if label not in samples:
            samples[label] = img
        if len(samples) == 10:
            break
    
    sorted_labels = sorted(samples.keys())
    
    # creates new figure without blocking execution
    fig, axes = plt.subplots(2, 10, figsize=(15, 4))
    fig.suptitle(f'Reconstructions: {model.name}', fontsize=16)

    for i, label in enumerate(sorted_labels):
        full_img = samples[label].to(device)
        input_top = full_img[:, :, :14, :]
        
        with torch.no_grad():
            predicted_bottom = model(input_top)
            
        reconstructed = torch.cat((input_top, predicted_bottom), dim=2)
        
        axes[0, i].imshow(full_img.cpu().squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 5: axes[0, i].set_title("original")
        
        axes[1, i].imshow(reconstructed.cpu().squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 5: axes[1, i].set_title("reconstructed")
        
    plt.tight_layout()
    
    filename = f"{model.name}_reconstruction.png"
    plt.savefig(filename)










if __name__ == "__main__":
    
    models = [AutoencoderBasic(), AutoencoderDeep(), AutoencoderWide()]
    results = {}

    print(f"{'Model'} | {'Params':<10} | {'Final Train MSE':<20} | {'Final Test MSE'}")


    for model in models:
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        criterion = nn.MSELoss()
        
        train_losses = []
        test_losses = []
        
        print(f"\nTraining {model.name}...")
        
        for epoch in range(EPOCHS):
            train_loss = train_epoch(model, train_loader, criterion, optimizer)
            test_loss = evaluate_epoch(model, test_loader, criterion)
            
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{EPOCHS} \t train loss: {train_loss:.6f} \t test loss: {test_loss:.6f}")
        


        results[model.name] = {
            'train_loss': train_losses,
            'test_loss': test_losses,
            'params': count_parameters(model),
            'final_train': train_losses[-1],
            'final_test': test_losses[-1]
        }
        

        print(f"\n{model.name} - params: {results[model.name]['params']}, final_train:"
              f"{results[model.name]['final_train']:.6f}, final_test: {results[model.name]['final_test']:.6f}")

        generate_reconstruction_plot(model, test_dataset)






    # Loss Plotting
    plt.figure(figsize=(12, 5))
    
   
    plt.subplot(1, 2, 1)
    for name, data in results.items():
        plt.plot(data['train_loss'], label=name)
    plt.title('Training MSE per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    for name, data in results.items():
        plt.plot(data['test_loss'], label=name)
    plt.title('Test MSE per Epoch')
    plt.xlabel('Epochs')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("loss_curves.png")
    
    print("showing plots...")
    
    plt.show()