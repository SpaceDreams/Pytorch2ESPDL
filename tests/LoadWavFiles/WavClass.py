import os
import torch
from torch.utils.data import DataLoader
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
lib_dir = str(Path(__file__).resolve().parents[2])
print(lib_dir)
sys.path.append(lib_dir)
# My Library:
from pytorch2ESPDL.LoadWavFiles import AudioStruct

import numpy as np
import matplotlib.pyplot as plt
fs = 48000
windowlength=48000
audiodir = Path(__file__).parent/"rawdata"
alldata = AudioStruct(audiodir,windowlength,fs)
duration = 60 #number of total windowlength size samples to get
audiodata = np.empty((duration*windowlength,1))
audiolabels=set()
offset = 0 #number of windowlength size samples to offset by
if offset > duration +len(alldata):
    print("error, offset is too big")
    offset = len(alldata)-duration
for i in range(duration):
    audiodata[(i*windowlength):((i+1)*windowlength)],label = alldata[i+offset]
    audiolabels.add(alldata.wav_labels[label].item)
time = np.linspace(0, duration, num=duration*fs)
# Initialize output with fallback values (e.g., 0)
# --- 4. Plot the waveform ---
plt.figure(figsize=(15, 5))
plt.plot(time, audiodata)
plt.title(f"Waveform of labels:{audiolabels}")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.show()

#for troubleshooting:
from LoadWavFiles.WavClass import getwavframes
wavfile=alldata.getwavefile(offset)
print(audiolabels)
rawnparray=getwavframes(audiodir/audiolabels.pop()/wavfile,\
    startframe=offset*windowlength,framelength=duration*windowlength)
if not np.array_equal(rawnparray, audiodata):
    print("Raw Data is different from the Audio Class data")
else:
    print("Success!")
plt.figure(figsize=(15, 5))
plt.plot(time, rawnparray)
plt.title(f"Waveform of labels:{audiolabels}")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.show()