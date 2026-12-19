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
from SignalTransforms import KaldiSpectrogram#Kaldifbank#ESP32s3Transform
from main import WavDataset, AudioCNN,CoquiCNN, train_loop, test_loop, Audio2D_CNN
from LoadWavFiles import AudioStruct#TransStruct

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
EPOCHS = 100
LEARNING_RATE = 0.005
sample_rate = 48000
Windowsize=sample_rate*0.6#in samples
Windowstride=int(sample_rate/2)
nfft=512
hop_length=int(nfft/2)
batch_size = 1
frame_length=0.02
frame_shift=0.01
N_min = int(fmin/(1/frame_length))
N_max = int(fmax/(1/frame_length))
timeframe = int(((Windowsize/sample_rate)-(frame_length))/(frame_shift)+1)
#wavtransfrom = Custom24BitSpectrogram(sample_rate=sample_rate, n_fft=nfft, hop_length=hop_length)
wavtransfrom = filterspectrogram(sample_frequency=sample_rate,frame_length=frame_length, frame_shift=frame_shift)
#wavtransfrom = None#ESP32s3Transform()
in_channels=N_max-N_min #for mfcc this is num_of_ceps, for spectrogram it's nfft, for fbank it's filternumber
training_data = WavDataset(AudioStruct(Path(__file__).parent/"CoquiFrogDec10_training", Windowsize,Windowstride),\
    transform=wavtransfrom)

train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=False)

validation_data = WavDataset(AudioStruct(Path(__file__).parent/"CoquiFrogDec10_testing", Windowsize,Windowstride),\
    transform=wavtransfrom)

validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Instantiate model
#model = AudioCNN(in_channels=in_channels, classes=2,timeframes=timeframe).to(device)
model = CoquiCNN(classes=2, Ntime=timeframe, Nfreq=N_max-N_min).to(device)
print(model)

# Equivalent to Keras Adam optimizer (beta_1, beta_2 match PyTorch's defaults: betas=(0.9, 0.999))
#optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

# Provide weights since I have so few wings flapping samples:
class_samples=torch.tensor([i.samples for i in training_data.WavData.wav_labels])
total_samples=len(training_data.WavData)
class_weights=total_samples/(len(class_samples)*class_samples)
# Equivalent to categorical_crossentropy loss
# Note: If your targets are one-hot encoded, use nn.CrossEntropyLoss (which expects class indices) 
# or nn.BCEWithLogitsLoss depending on your exact label format.
criterion = torch.nn.CrossEntropyLoss(weight= class_weights.to(device))

for t in range(EPOCHS):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, criterion, optimizer)
    test_loop(validation_dataloader, model, criterion)
print("Done!")

# Print in_features and out_features
print("In features:", model.classifier.in_features)
print("Out features:", model.classifier.out_features)

# Save pytorch model weights
torch.save(model.state_dict(), Path(__file__).parent/"output"/"CoquiFrogDec10.pth")
# Export onnx model
# esp-dl currently only supports batch size=1
#dummy_input = torch.randn([1, 99,13], dtype=torch.float32)
#torch.onnx.export(
#    model,
#    dummy_input,
#    "signaldect.onnx",
#    input_names=["input"],
#    output_names=["output"],
#)
#onnx_model = onnx.load_model("signaldect.onnx")
#onnx.checker.check_model(onnx_model)
#onnx_model, check = onnxsim.simplify(onnx_model)
#assert check, "Simplified ONNX model could not be validated"
#onnx.save(onnx_model, "signaldect.onnx")