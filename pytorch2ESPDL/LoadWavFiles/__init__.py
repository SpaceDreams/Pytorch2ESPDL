"""
AudioStruct Class
=================

This library is created to be compatible with pytorches Dataset and Dataloader structure. They take discrete samples, so AudioStruct transforms
each wav file into an ordered sample where the user determines the length of each sample; ie: the Window. However, the window is not given in
seconds, instead; for better consistancy, it is given in total number of frames. Example: if a wave file's sampling frequency is 1Hz then a frame is
1 second and if a window is 60 frames, then that corresponds to 60 seconds. This means you must know the sampling frequency of each wav file
and each wav file must have the same sampling frequency.

"""
from .WavClass import AudioStruct
from .TransformClass import TransStruct
from .WavDataset import WavDataset
__all__=[]