import os
import torch
from torch.utils.data import DataLoader
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
sys.path.append(parent_dir)
# My Library:
from SignalTransforms import Custom24BitSpectrogram,KaldiMFCC
from main import WavDataset, AudioCNN, train_loop, test_loop
from LoadWavFiles import AudioStruct

EPOCHS = 100
LEARNING_RATE = 0.005
sample_rate = 48000
Windowsize=sample_rate#in samples
Windowstride=int(sample_rate/2)
nfft=512
hop_length=int(nfft/2)
batch_size = 64
#wavtransfrom = Custom24BitSpectrogram(sample_rate=sample_rate, n_fft=nfft, hop_length=hop_length)
wavtransfrom = KaldiMFCC(sample_frequency=sample_rate)
in_channels=13 #for mfcc this is num_of_ceps, for spectrogram it's nfft
training_data = WavDataset(AudioStruct(Path(__file__).parent/"training",Windowsize,Windowstride),\
    transform=wavtransfrom)

train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=False)

validation_data = WavDataset(AudioStruct(Path(__file__).parent/"testing",Windowsize,Windowstride),\
    transform=wavtransfrom)

validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Instantiate model
model = AudioCNN(in_channels=in_channels, classes=2).to(device)
print(model)

# Equivalent to Keras Adam optimizer (beta_1, beta_2 match PyTorch's defaults: betas=(0.9, 0.999))
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))

# Equivalent to categorical_crossentropy loss
# Note: If your targets are one-hot encoded, use nn.CrossEntropyLoss (which expects class indices) 
# or nn.BCEWithLogitsLoss depending on your exact label format.
criterion = torch.nn.CrossEntropyLoss()

epochs = 100
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, criterion, optimizer)
    test_loop(validation_dataloader, model, criterion)
print("Done!")