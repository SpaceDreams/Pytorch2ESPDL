import os
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from SignalTransforms import Custom24BitSpectrogram

class WavDataset(Dataset):
    def __init__(self, WavData, transform=None, target_transform=None):
        self.WavData = WavData # This needs to be an audiostruct
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.WavData)

    def __getitem__(self, idx):
        sample, label = self.WavData[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.target_transform:
            label = self.target_transform(label)
        return sample, label

class AudioCNN(nn.Module):
    def __init__(self, in_channels, classes,linear_input_size=None):
        super().__init__()
        self.in_channels=in_channels

        self.features = nn.Sequential(
            # Conv1D in PyTorch: in_channels=40 (since features are second dim), out_channels=8
            nn.Conv1d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1),#for odd kernal size: padding = (kernal_size-1)/2
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0), # PyTorch MaxPool1d padding logic differs slightly, but standard is fine
            nn.Dropout(0.25),
            
            nn.Conv1d(in_channels=8, out_channels=16, kernel_size=3, padding=1),#for odd kernal size: padding = (kernal_size-1)/2
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Dropout(0.25),
            
            nn.Flatten()
        )
        lin_size=linear_input_size
        if linear_input_size is None:
            with torch.no_grad():
                # Batch=1, Channels=in_channels, Length=99 
                dummy_input = torch.zeros(1, in_channels, 99)
                lin_size = self.features(dummy_input).shape[1]
                print(f"Now use linear_input_size: {lin_size}")
        self.classifier = nn.Linear(lin_size, classes)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x



def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    batch_size = dataloader.batch_size
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        optimizer.zero_grad()          # Clear previous gradients
        outputs = model(inputs)        # Forward pass
        targets = targets.reshape(-1).long()
        loss = loss_fn(outputs, targets) # Compute loss
        loss.backward()                # Backward pass (gradients)
        optimizer.step()               # Update weights

        
    loss, current = loss.item(), batch_idx * batch_size + len(inputs)
    print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):#loss_fn is the criterion function
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for inputs,targets in dataloader:
            pred = model(inputs)
            targets = targets.reshape(-1).long()
            test_loss += loss_fn(pred, targets).item()
            correct += (pred.argmax(1) == targets).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return test_loss