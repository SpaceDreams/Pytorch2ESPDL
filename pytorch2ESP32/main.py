import os
import torch
from torch import nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from SignalTransforms import Custom24BitSpectrogram
from LoadWavFiles import AudioStruct

class WavDataset(Dataset):
    """This class is modeled off of pytorch's example 
    `here <https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html#creating-a-custom-dataset-for-your-files>`_
    """
    def __init__(self, WavData:AudioStruct, transform=None, target_transform=None):
        """Initializes the dataset with the AudioStruct type 

        :param WavData: This is the AudioStruct data.
        :param transform: This is the transform which must be a class with forward defined.
        :param target_transform: This is an unused feature.
        """
        self.WavData = WavData # This needs to be an audiostruct
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.WavData)

    def __getitem__(self, idx):
        sample, label = self.WavData[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.target_transform:
            label = self.target_transform(label)
        return sample, label

class BinDataset(Dataset):
    def __init__(self, BinData, transform=None, target_transform=None):
        self.BinData = BinData # This needs to be an binstruct
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.BinData)

    def __getitem__(self, idx):
        sample, label = self.BinData[idx]
        if self.transform:
            sample = self.transform(sample)
        if self.target_transform:
            label = self.target_transform(label)
        return sample, label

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

class Audio2D_CNN(nn.Module):
    def __init__(self, in_channels, classes,timeframes):
        super().__init__()
        self.in_channels=in_channels
        self.finallinearsize= 16
        self.features = nn.Sequential(
            # Conv1D in PyTorch: in_channels=40 (since features are second dim), out_channels=8
            #nn.Conv1d(in_channels=in_channels, out_channels=8, kernel_size=3, padding=1),#for odd kernal size: padding = (kernal_size-1)/2
            nn.Conv2d(in_channels=1, out_channels=8, 
                kernel_size=(3, in_channels),  # (kernel_time, kernel_fbanks) The "kernel_time" is 3 only because it matches with edge impulse
                padding=(1, 0)                # (padding_time, padding_fbanks)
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
            nn.AdaptiveMaxPool2d((1, 1)),# This only determines if an event occurred; so left and right shifts don't effect the network
            nn.Flatten()
        )
        self.classifier = nn.Linear(self.finallinearsize, classes)

    def forward(self, x):
        x = x.view(x.size(0), 1, x.size(1), x.size(2)) # Shape becomes (1, 1, 99, 40) the 0th dimension is the batch number
        x = self.features(x)
        x = self.classifier(x)
        return x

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

def train_loop(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    # Set the model to training mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.train()
    batch_size = dataloader.batch_size
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        optimizer.zero_grad()          # Clear previous gradients
        outputs = model(inputs)        # Forward pass
        targets = targets.reshape(-1).long()
        loss = loss_fn(outputs, targets) # Compute loss
        loss.backward()                # Backward pass (gradients)
        optimizer.step()               # Update weights

        
    loss, current = loss.item(), batch_idx * batch_size + len(inputs)
    print(f"loss: {loss:>10f}  [{current:>5d}/{size:>5d}]")


def test_loop(dataloader, model, loss_fn):#loss_fn is the criterion function
    # Set the model to evaluation mode - important for batch normalization and dropout layers
    # Unnecessary in this situation but added for best practices
    model.eval()
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    test_loss, correct = 0, 0

    # Evaluating the model with torch.no_grad() ensures that no gradients are computed during test mode
    # also serves to reduce unnecessary gradient computations and memory usage for tensors with requires_grad=True
    with torch.no_grad():
        for inputs,targets in dataloader:
            pred = model(inputs)
            targets = targets.reshape(-1).long()
            test_loss += loss_fn(pred, targets).item()
            correct += (pred.argmax(1) == targets).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.001f}%, Avg loss: {test_loss:>10f} \n")
    return test_loss