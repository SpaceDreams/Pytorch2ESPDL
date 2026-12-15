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
from LoadWavFiles import TransStruct

fs = 48000
Windowsize=fs#in samples
Windowstride=int(fs/2)
frame_length=0.02#ms
frame_shift=0.01#ms
wavtransfrom = None#Kaldifbank(sample_frequency=fs,frame_length=0.02, frame_shift=0.01)
training_data = WavDataset(TransStruct(Path(__file__).parent.parent.parent/"examples"/"rawdata",Windowsize,Windowstride),\
    transform=wavtransfrom)
labels = [i.item for i in training_data.WavData.wav_labels]
batch_size = 1
in_channels=40 #for mfcc this is num_of_ceps, for spectrogram it's nfft
print(int((Windowsize-frame_length*fs)/(frame_shift*fs)))
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)

# Display image and label.
# 1. Set the domain ranges
x_min, x_max = 0, Windowsize/fs
y_min, y_max = 0,in_channels
incrementor={lab:0 for lab in labels}
for train_features, train_labels in train_dataloader:
    print(train_features.shape)
    torch.transpose(train_features, 1, 2)
    ## 2. Plot Z as colors on a 2D plane
    plt.figure(figsize=(6, 5))
    plt.title(labels[train_labels.item()])
    heatmap = plt.imshow(train_features[0].T, extent=[x_min, x_max, y_min, y_max], aspect='auto')
    # 3. Add a colorbar legend to decode the values
    plt.colorbar(heatmap, label='Magnitude')
    plt.show()
    incrementor[labels[train_labels.item()]]+=1
    train_features[0].numpy().tofile(f'{labels[train_labels.item()]}/data_{incrementor[labels[train_labels.item()]]}.bin')
    # Pauses and waits for Enter
    user_input = input("Press Enter to run the next step (or type 'q' to quit): ")
    
    # Optional: Break out of the loop if you type something else
    if user_input.lower() == 'q':
        print("Quitting program...")
        break
