import os
import torch
from torch import nn

class AudioCNN(nn.Module):
    """This model is specifically created to detect a faucet. So its modeled to classify a mel-fbank spectrogram.
    This class is modeled off of pytorch's example 
    `here <https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html#define-the-class>`_
    and off of Edge Impulse examples. These are also modeled in such a way so that it can be used with ESP-DL. The ESP-DL
    functions require all known sizes so the sizes for each layer has to be known.
    """
    def __init__(self, classes,Ntime,Nfreq):
        """Initializes the model taking the number of classes, time bins and frequency bins. It determines the final size so
        it can linearize at the final step. Because of the ESP-32 the layers are designed so that little permutations are required
        reducing total number of operations and making it more compatible with the ESP-DL library. This means 2D layers are used 
        instead of the 1D layers that edge impulse uses.

        :param classes: This is the number of total classes and was designed for 2.
        :param Ntime: This is the number of time bins of a spectrogram.
        :param Nfreq: This is an unused feature.
        """
        super().__init__()
        finallinearsize= 16*((Ntime//2)//2) # `//' is integer division; this computes the dimensions as it goes down the model

        self.features = nn.Sequential(
            # Conv1D in PyTorch: in_channels=40 (since features are second dim), out_channels=8
            #nn.Conv1d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1),#for odd kernal size: padding = (kernal_size-1)/2
            nn.Conv2d(in_channels=1, out_channels=8, 
                kernel_size=(3, Nfreq),  # (kernel_time, kernel_fbanks) The "kernel_time": 3 matches with edge impulse
                padding=(3, 0)                # (padding_time, padding_fbanks)
                ),
            nn.ReLU(),
            #nn.MaxPool1d(kernel_size=2, stride=2, padding=0), # PyTorch MaxPool1d padding logic differs slightly, but standard is fine
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1), padding=0), 
            nn.Dropout(0.25),
            
            #nn.Conv1d(in_channels=8, out_channels=16, kernel_size=3, padding=1),#for odd kernal size: padding = (kernal_size-1)/2
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            #nn.MaxPool1d(kernel_size=2, stride=2, padding=0),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1), padding=0),
            nn.Dropout(0.25),
            
            nn.Flatten()
        )
        self.classifier = nn.Linear(finallinearsize, classes)

    def forward(self, x):
        """This performs the classification. Because of the ESP-32 the sizes and dimensions are chosen to reduce the 
        total number of operations.

        :param classes: This is the number of total classes and was designed for 2.
        :param Ntime: This is the number of time bins of a spectrogram.
        :param Nfreq: This is an unused feature.
        """
        x = x.view(x.size(0), 1, x.size(1), x.size(2)) # Shape becomes (1, 1, 99, 40) the 0th dimension is the batch number
        x = self.features(x)
        x = self.classifier(x)
        return x