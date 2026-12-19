from torch.utils.data import DataLoader, TensorDataset
import torch
import numpy as np
from esp_ppq.api import espdl_quantize_torch
from esp_ppq.executor.torch import TorchExecutor
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
sys.path.append(parent_dir)
# My Library:
from main import WavDataset, AudioCNN
from LoadWavFiles import TransStruct
from SignalTransforms import Kaldifbank

######### Model Preperation:
sample_rate = 48000
Windowsize=sample_rate#in samples
Windowstride=int(sample_rate/2)
frame_length=0.02#ms
frame_shift=0.01#ms
length_timesamples=int((Windowsize-frame_length*sample_rate)/(frame_shift*sample_rate))+1
wavtransfrom = None#Kaldifbank(sample_frequency=sample_rate)
batch_size = 1 #for the esp32 the batch size is 1
validation_data = WavDataset(TransStruct(Path(__file__).parent/"NoLabels",Windowsize,Windowstride),\
    transform=wavtransfrom)
validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
in_channels=40 #for mfcc this is num_of_ceps, for spectrogram it's nfft
model = AudioCNN(in_channels=in_channels, classes=2,timeframes=length_timesamples)
model.load_state_dict(torch.load(Path(__file__).parent/"output"/"signaldect_2D_ESP32.pth"))
model.eval()
#############

def collate_fn(batch):
    # When iterating over TensorDataset, it returns Tuple(x, y). For quantization, only x is needed, not label y.
    batch = batch[0].to(DEVICE)
    return batch
ESPDL_MODEL_PATH = Path(__file__).parent/"output"/"test"/"signaldect_2D_ESP32_dummy1.espdl"
INPUT_SHAPE = [batch_size, length_timesamples, in_channels]  # 1 input feature
print(INPUT_SHAPE)
TARGET = (
    "esp32s3"  # Quantization target type, options: 'c', 'esp32s3', or 'esp32p4'
)
NUM_OF_BITS = 8  # Number of quantization bits
DEVICE = "cpu"  # 'cuda' or 'cpu', if you use cuda, please make sure that cuda is available

quant_ppq_graph = espdl_quantize_torch(
    model=model,
    espdl_export_file=ESPDL_MODEL_PATH,
    calib_dataloader=validation_dataloader,
    calib_steps=32,  # Number of calibration steps
    input_shape=INPUT_SHAPE,  # Input shape, batch size is 1
    inputs=None,
    target=TARGET,  # Quantization target type
    num_of_bits=NUM_OF_BITS,  # Number of quantization bits
    collate_fn=collate_fn,
    dispatching_override=None,
    device=DEVICE,
    error_report=True,
    skip_export=False,
    export_test_values=True,
    verbose=1,  # Output detailed log information
    #auto_streaming=True,  # Enable automatic streaming conversion
    #streaming_input_shape=[INPUT_SHAPE[0], INPUT_SHAPE[1], 1],  # Input shape for streaming mode
    #streaming_table=None,
)

# Test accuracy of the original model on the test set
# Test accuracy of the quantized model on the test set
executor = TorchExecutor(graph=quant_ppq_graph, device=DEVICE)
norm = len(validation_dataloader)
variance=np.zeros((2,2))
for inputs, targets in validation_dataloader:
    pred = model(inputs)
    probabilities_torch = torch.nn.functional.softmax(pred, dim=1)
    # Print the resulting probabilities
    print(probabilities_torch)
    pred = executor(inputs)
    probabilities_espdl = torch.nn.functional.softmax(pred[0], dim=1)
    print(probabilities_espdl)
    variance += ((probabilities_torch.detach().numpy()-probabilities_espdl.detach().numpy())**2)/norm
import math
print(variance)
#print(f"Standard Deviation for Faucet Off: {math.sqrt(variance[0])}")
#print(f"Standard Deviation for Faucet On: {math.sqrt(variance[1])}")