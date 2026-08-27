import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from LoadWavFile import AudioStruct
from SignalTransforms import Custom24BitSpectrogram

class WavDataset(Dataset):
    def __init__(self, WavData, transform=None, target_transform=None):
        self.WavData = AudioStruct(WavData)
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
        return image, label

class AudioCNN(nn.Module):
    def __init__(self, input_length, in_channels, classes):
        super(nn.Module, self).__init__()
        
        # Keras Reshape: (input_length,) -> (input_length / 40, 40)
        # PyTorch Conv1d expects shape: (Batch, Channels, Length)
        # So after reshaping/permuting, we want (Batch, 40, input_length // 40)
        self.features = nn.Sequential(
            # Conv1D in PyTorch: in_channels=40 (since features are second dim), out_channels=8
            nn.Conv1d(in_channels=in_channels, out_channels=8, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0), # PyTorch MaxPool1d padding logic differs slightly, but standard is fine
            nn.Dropout(0.25),
            
            nn.Conv1d(in_channels=8, out_channels=16, kernel_size=3, padding='same'),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.Dropout(0.25),
            
            nn.Flatten()
        )
        
        # Calculate flattened size dynamically or hardcode based on input length
        # Assuming input_length / 40 after two max-pooling layers (halved twice -> / 4)
        flattened_size = 16 * ((input_length // in_channels) // 4)
        
        self.classifier = nn.Sequential(
            nn.Linear(flattened_size, classes),
            nn.Softmax(dim=1) # Note: Often omitted in PyTorch if using nn.CrossEntropyLoss
        )

    def forward(self, x):
        # x comes in as shape (Batch, input_length)
        # Reshape to (Batch, 40, input_length // 40) to match Conv1d channel-first expectation
        x = x.view(-1, 40, x.shape[1] // 40)
        x = self.features(x)
        x = self.classifier(x)
        return x