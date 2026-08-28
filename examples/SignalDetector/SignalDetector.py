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
from SignalTransforms import Custom24BitSpectrogram
from main import WavDataset, AudioCNN, train_loop, test_loop
from LoadWavFiles import AudioStruct

EPOCHS = 100
LEARNING_RATE = 0.005
sample_rate = 48000
Windowsize=sample_rate#in samples
Windowstride=int(sample_rate/2)
nfft=512
hop_length=int(nfft/2)
training_data = WavDataset(AudioStruct(Path(__file__).parent/"training",Windowsize,Windowstride),\
    transform=Custom24BitSpectrogram(sample_rate=sample_rate, n_fft=nfft, hop_length=hop_length))

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=False)

testing_data = WavDataset(Path(__file__).parent/"testing",\
    transform=Custom24BitSpectrogram(sample_rate=48000, n_fft=nfft, hop_length=hop_length))

validation_dataloader = DataLoader(testing_data, batch_size=64, shuffle=False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Instantiate model
model = AudioCNN(in_channels=sample_rate*int(nfft/hop_length), classes=2).to(device)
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
    test_loop(test_dataloader, model, criterion)
print("Done!")