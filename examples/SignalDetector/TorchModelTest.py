import os
import torch
from torch.utils.data import DataLoader
import onnx
import onnxsim
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
sys.path.append(parent_dir)
# My Library:
from SignalTransforms import Kaldifbank, KaldiSpectrogram
from main import WavDataset, AudioCNN, CoquiCNN, train_loop, test_loop
from LoadWavFiles import AudioStruct

##################
# Here I am modifying the spectrogram a little; I want to retain only the frequencies of interest
fmin = 1000
fmax = 4000
class filterspectrogram(KaldiSpectrogram):
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        res = super().forward(waveform)
        N_min = int(fmin/(1/self.frame_length))
        N_max = int(fmax/(1/self.frame_length))
        return res[:,N_min:N_max]
##################

######### Model Preperation:
sample_rate = 48000
Windowsize=sample_rate*0.6#in samples
Windowstride=int(sample_rate/4)
frame_length=0.02#ms
frame_shift=0.01#ms
length_timesamples=int((Windowsize-frame_length*sample_rate)/(frame_shift*sample_rate))+1
wavtransfrom = filterspectrogram(sample_frequency=sample_rate)
batch_size = 1 #for the esp32 the batch size is 1
validation_data = WavDataset(AudioStruct(Path(__file__).parent.parent/"rawdata"/"Dec10CoquiFrog_Unlabeled",Windowsize,Windowstride),\
    transform=wavtransfrom)
validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
in_channels=40 #for mfcc this is num_of_ceps, for spectrogram it's nfft
model = CoquiCNN(in_channels=in_channels, classes=2,timeframes=99)
model.load_state_dict(torch.load(Path(__file__).parent/"output"/"CoquiFrogDec10.pth"))
model.eval()
#############
numoftests=0
for inputs, targets in validation_dataloader:
	pred = model(inputs)
	# Convert raw logits to probabilities (summing to 1 along class dimension)
	probabilities = torch.nn.functional.softmax(pred, dim=1)
	# Print the resulting probabilities
	print(probabilities)
	numoftests+=1
print(numoftests)