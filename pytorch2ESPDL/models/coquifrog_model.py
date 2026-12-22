import os
import torch
from torch import nn

class CoquiCNN(nn.Module):
    """This model is specifically created to detect a Coqui Frog. So its modeled to classify a spectrogram with the unique
    signature of the noise a coqui frog makes.
    """
    def __init__(self, classes, Ntime, Nfreq):
        """Initializes the model taking the number of classes, time bins and frequency bins. It is used to fit to the 
        unique signature of the sound of a coqui frog.

        :param classes: This is the number of total classes and was designed for 2.
        :param Ntime: This is the number of time bins of a spectrogram.
        :param Nfreq: This is an unused feature.
        """
        super().__init__()
        finallinearsize= 384 # `//' is integer division; this computes the dimensions as it goes down the model
        H_in = Ntime // 2
        W_in = (Nfreq - 2) // 2

        stride_h, stride_w = H_in // 3, W_in // 4
        kernel_h = H_in - (3 - 1) * stride_h
        kernel_w = W_in - (4 - 1) * stride_w
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, 
                kernel_size=3, 
                padding=(1, 0)     
                ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(in_channels=16, out_channels=32, 
                kernel_size=3,
                padding=1
                ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0), 
            nn.Conv2d(in_channels=32, out_channels=32, 
                kernel_size=3,
                padding=1
                ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=(kernel_h, kernel_w), stride=(stride_h, stride_w)),
            nn.Flatten(),
            nn.Dropout(p=0.5) 
        )
        self.classifier = nn.Linear(finallinearsize, classes)

    def forward(self, x):
        """ This is the required forward function which simply calls computes the features of the model 
        then classifies them. 
        :param x: This is a pytorch 4D tensor defined as: (batchs,channels,Ntime,Nfreq) where channels should be 1.
        """
        return self.classifier(self.features(x))