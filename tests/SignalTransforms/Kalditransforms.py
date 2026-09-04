import os
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
sys.path.append(parent_dir)
# My Library:
from SignalTransforms import KaldiMFCC,Kaldifbank,KaldiSpectrogram
from main import WavDataset
from LoadWavFiles import AudioStruct

fs = 48000
Windowsize=fs#in samples
Windowstride=int(fs/2)
frame_length=0.02#ms
frame_shift=0.01#ms
wavtransfrom = Kaldifbank(sample_frequency=fs,frame_length=0.02, frame_shift=0.01)
training_data = WavDataset(AudioStruct(Path(__file__).parent.parent.parent/"examples"/"rawdata",Windowsize,Windowstride),\
    transform=wavtransfrom)

batch_size = 1
in_channels=13 #for mfcc this is num_of_ceps, for spectrogram it's nfft
print(int((Windowsize-frame_length*fs)/(frame_shift*fs)))
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=False)

# Display image and label.
next(iter(train_dataloader))
next(iter(train_dataloader))
train_features, train_labels = next(iter(train_dataloader))
print(train_features.shape)
torch.transpose(train_features, 1, 2)
# 1. Set the domain ranges
x_min, x_max = 0, Windowsize/fs
y_min, y_max = 0,in_channels
## 2. Plot Z as colors on a 2D plane
plt.figure(figsize=(6, 5))
heatmap = plt.imshow(train_features[0], extent=[x_min, x_max, y_min, y_max], aspect='auto')
# 3. Add a colorbar legend to decode the values
plt.colorbar(heatmap, label='Magnitude')
plt.show()
