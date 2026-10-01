import numpy as np
from pathlib import Path
import torch
from itertools import accumulate

class BinStruct:
    """
    This reads all transformed data files in the local directory labeled "bindir". The binary files have to be seperated
    by there classification labels. The directory names will create a list of labels. Within each directory
    are the wav files. This struct assumes all sampling frequencies are the same with no error checking.

    :param bindir: directory where the binary files are located
    :type instr: string
    """
    def __init__(self, bindir, timesize,binnums):
        self.bindir = Path(bindir)
        # First create Labels based on the directory given:
        self.filenames = list(([item for item in self.bindir.iterdir() if item.is_file()]))
        self.labels = [item.stem for item in self.filenames]
        self.labels_tensors={lab:torch.tensor([i],dtype=torch.long) for i,lab in enumerate(self.labels)}
        # Open them all as memory maps
        self.memmaps = [np.fromfile(f, dtype=np.float32).reshape((-1,timesize,binnums)) for f in self.filenames]
        self.samp_shapes=[self.memmaps[i].shape[0] for i in range(len(self.labels))]
        self.accumulated = list(accumulate(self.samp_shapes))
        print(f"Total {self.accumulated[-1]}")
        self.timesize=timesize
        self.binnums=binnums

    def __len__(self):
        return self.accumulated[-1]

    def __getitem__(self, indx):
        #each sample has rows timesize and columns binnums:
        index = sum(1 for x in self.accumulated if x <= indx)
        #indx=(x*timesize+y)*binnums+z=>y=0,z=0,x=indx/(timesize*binnums)
        sample = torch.tensor(self.memmaps[index][indx//(self.timesize*self.binnums),:,:])
        label_tensor = self.labels_tensors[self.labels[index-1]]
        return sample, label_tensor