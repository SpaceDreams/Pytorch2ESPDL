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
Window_size=fs*0.6#in samples
Window_stride=Window_size
frame_length=0.02#ms
frame_shift=0.01#ms
n_of_coeffs = 40
filter_number = 40
wavtransfrom = KaldiSpectrogram(sample_frequency=fs,frame_length=frame_length, frame_shift=frame_shift)
training_data = WavDataset(AudioStruct(Path(__file__).parent/"Dec10CoquiFrog_Testing",Window_size,Window_stride),\
    transform=wavtransfrom)
labels = [i.item for i in training_data.WavData.wav_labels]
batch_size = 1
#in_channels=60 #for fbank this is the filter number
in_channels = Window_size // 2 + 1 #for spectrogram
#in_channels = n_of_coeffs #for mfcc
print(int((Window_size-frame_length*fs)/(frame_shift*fs)))
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)

# Display image and label.
# 1. Set the domain ranges
x_min, x_max = 0, Window_size/fs
y_min, y_max = 0,in_channels
fmin = 1000
fmax = 4000
N_min = int(fmin/(1/frame_length))
N_max = int(fmax/(1/frame_length))
incrementor={lab:0 for lab in labels}
for train_features, train_labels in train_dataloader:
    train_features = train_features[:,:,N_min:N_max]
    print(train_features.shape)
    torch.transpose(train_features, 1, 2)
    ## 2. Plot Z as colors on a 2D plane
    plt.figure(figsize=(6, 5))
    plt.title(labels[train_labels.item()])
    heatmap = plt.imshow(train_features[0].T, extent=[x_min, x_max, y_max, y_min], aspect='auto')
    # 3. Add a colorbar legend to decode the values
    plt.colorbar(heatmap, label='Magnitude')
    plt.show()
    # Pauses and waits for Enter
    user_input = input("Press Enter to run the next step (or type 'q' to quit): ")
    
    # Optional: Break out of the loop if you type something else
    if user_input.lower() == 'q':
        print("Quitting program...")
        break
