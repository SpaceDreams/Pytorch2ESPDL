from .WavClass import AudioStruct
import sys
from pathlib import Path
import numpy as np
import torch
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent)
sys.path.append(parent_dir)
from SignalTransforms.TransformOverJTAG import stream_floats_to_esp32
class TransStruct(AudioStruct):
    def __getitem__(self, indx):
        sample,label = super().__getitem__(indx)
        try:
            res = np.load(self.wavdir/f"file-{indx}.npy")
        except FileNotFoundError:
            res = stream_floats_to_esp32(sample)
            np.save(self.wavdir/f"file-{indx}", res)
        return torch.from_numpy(res), label