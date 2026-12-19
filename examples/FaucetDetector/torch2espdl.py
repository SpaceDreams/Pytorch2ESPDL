from torch.utils.data import DataLoader, TensorDataset
import torch
from esp_ppq.api import espdl_quantize_torch,QuantizationSettingFactory
from esp_ppq.executor.torch import TorchExecutor
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent.parent)
sys.path.append(parent_dir)
# My Library:
from main import WavDataset, AudioCNN, Audio2D_CNN
from LoadWavFiles import AudioStruct#TransStruct
from SignalTransforms import Kaldifbank

######### Model Preperation:
sample_rate = 16000
Windowsize=sample_rate#in samples
Windowstride=int(sample_rate/2)
frame_length=0.02#ms
frame_shift=0.01#ms
length_timesamples=int((Windowsize-frame_length*sample_rate)/(frame_shift*sample_rate))+1
wavtransfrom = Kaldifbank(sample_frequency=sample_rate)
batch_size = 1 #for the esp32 the batch size is 1
validation_data = WavDataset(AudioStruct(Path(__file__).parent/"CoquiFrog_testing",Windowsize,Windowstride),\
    transform=wavtransfrom)
validation_dataloader = DataLoader(validation_data, batch_size=batch_size, shuffle=False)
in_channels=40 #for mfcc this is num_of_ceps, for spectrogram it's nfft
model = Audio2D_CNN(in_channels=in_channels, classes=2,timeframes=length_timesamples)
model.load_state_dict(torch.load(Path(__file__).parent/"output"/"CoquiFrog.pth"))
model.eval()
#############

def collate_fn(batch):
    # When iterating over TensorDataset, it returns Tuple(x, y). For quantization, only x is needed, not label y.
    return batch[0].to(DEVICE)
ESPDL_MODEL_PATH = Path(__file__).parent/"output"/"CoquiFrog.espdl"
INPUT_SHAPE = [batch_size, length_timesamples, in_channels]  # 1 input feature
print(INPUT_SHAPE)
TARGET = (
    "esp32s3"  # Quantization target type, options: 'c', 'esp32s3', or 'esp32p4'
)
NUM_OF_BITS = 8  # Number of quantization bits
DEVICE = "cpu"  # 'cuda' or 'cpu', if you use cuda, please make sure that cuda is available


## 1. Initialize the default settings template
#quant_setting = QuantizationSettingFactory.default_setting()
#
## 2. Tell the underlying PPQ engine to use strict 'MinMax' mapping 
## instead of its default KL-Divergence / Histogram observer.
#quant_setting.append_activation_override(
#    operation_name='input_0', 
#    setting={
#        'num_of_bits': 8, 
#        'quant_scale': 1 / 128.0,  # Forces Scale = 1/128, which means Exponent = -7
#        'quant_offset': 0
#    }
#)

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
    #setting=quant_setting
)
criterion = torch.nn.CrossEntropyLoss()
# Test accuracy of the original model on the test set
loss = 0
for inputs, targets in validation_dataloader:
    pred = model(inputs)
    targets = targets.reshape(-1).long()
    loss += criterion(pred, targets).item()
loss /= len(validation_dataloader)
print(f"origin model loss: {loss:.5f}")
# Test accuracy of the quantized model on the test set
executor = TorchExecutor(graph=quant_ppq_graph, device=DEVICE)
loss = 0
for inputs, targets in validation_dataloader:
    pred = executor(inputs)
    targets = targets.reshape(-1).long()
    loss += criterion(pred[0], targets).item()
loss /= len(validation_dataloader)
print(f"quant model loss: {loss:.5f}")