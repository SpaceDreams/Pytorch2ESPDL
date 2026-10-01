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
from SignalTransforms import Kaldifbank
from main import BinDataset, AudioCNN, train_loop, test_loop
from LoadBinFiles import BinStruct

EPOCHS = 100
LEARNING_RATE = 0.005
in_channels=40 #for mfcc this is num_of_ceps, for spectrogram it's nfft, for fbank it's filternumber
timeframes=99
batch_size = 16
training_data = BinDataset(BinStruct(Path(__file__).parent/"training",timeframes,in_channels))

train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)

validation_data = BinDataset(BinStruct(Path(__file__).parent/"testing",timeframes,in_channels))

validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=True)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Instantiate model
model = AudioCNN(in_channels=in_channels, classes=2,timeframes=99).to(device)
print(model)

# Equivalent to Keras Adam optimizer (beta_1, beta_2 match PyTorch's defaults: betas=(0.9, 0.999))
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))

# Equivalent to categorical_crossentropy loss
# Note: If your targets are one-hot encoded, use nn.CrossEntropyLoss (which expects class indices) 
# or nn.BCEWithLogitsLoss depending on your exact label format.
criterion = torch.nn.CrossEntropyLoss()

EPOCHS
for t in range(EPOCHS):
    print(f"Epoch {t+1}\n-------------------------------")
    train_loop(train_dataloader, model, criterion, optimizer)
    test_loop(validation_dataloader, model, criterion)
print("Done!")

# Print in_features and out_features
print("In features:", model.classifier.in_features)
print("Out features:", model.classifier.out_features)

# Save pytorch model weights
torch.save(model.state_dict(), Path(__file__).parent/"output"/"signaldect_2D_efloor.pth")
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