import os
import pandas as pd
from torch.utils.data import Dataset

class WavDataset(Dataset):
    def __init__(self, WavData, transform=None, target_transform=None):
        self.WavData = WavData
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