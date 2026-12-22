"""
Datastructure
=============

The audio directory assumes the structure

Audio Directory Structure:

.. code-block:: text

   audio_dir/
   ├── label1/
   │   ├── firstwav.wav
   │   └── secondwav.wav
   ├── label2/
   │   ├── name2.wav
   │   └── anyname.wav
   ├── label3/
   │   └── finally.wav

There can be many labels, many wav files.

Each wav file has a sample length, the sum of each wave files sample length, divided by the window length is the total length.
The ``get_item`` function will take an index that is between zero and the total length; it will have to find the wav file, then extract only
a window's length worth of data.

Each directory has a length, and each wav has a length. So, to determine the label I loop through the directory lengths until the sum is greater. Then I do the same for the wav file in that directory.
"""

import numpy as np
import wave
from pathlib import Path
import torch

class labelstruct:
    def __init__(self,item):
        self.item=item #This is label only
        self.samples=0

class wavfilestruct:
    def __init__(self,item):
        self.item=item #This is the filename only
        self.samples=0
        self.sample_rate=0
        self.channels=1

class AudioStruct:
    """
    This reads all wav file information in the local directory passed by the string "wavdir". The subdirectory has to be seperated
    by there classification labels. The directory names will create a list of labels. Within each directory
    are the wav files. Initially this does not store any of the wav files in RAM, instead it opens each one, reads it's total number
    of windows per file and stores that; when the data is needed it then loads it into a numpy array. 
    Note: This struct assumes all sampling frequencies are the same with no error checking.

    :param wavdir: This is the directory of the labeled wav files; i.e: where "audio_dir" is.
    :type wavdir: str

    :param Samples_per_Window: The number of samples per window; this assumes a fixed sampling frequency. Minimum is the smallest wav file
    :type Samples_per_Window: int

    :param sample_stride: how many samples to shift per window, without skipping samples the max is Samples_per_Window
    :type sample_stride: int
    """
    def __init__(self, wavdir, Samples_per_Window, sample_stride):
        self.wavdir = Path(wavdir)
        self.Window_Length=int(Samples_per_Window)
        self.Window_Stride=int(sample_stride) # To prevent errors make sure there ints before initializing the struct
        self.totsamples=0
        # First create Labels based on the directory given:
        self.wav_labels = [labelstruct(item.name) for item in wavdir.iterdir() if item.is_dir()]
        self.wav_labels_tensors={ele.item:torch.tensor([i],dtype=torch.long) for i,ele in enumerate(self.wav_labels)}
        # Now for each label I read the length of each wav file
        self.wav_files={}
        for ele in self.wav_labels:
            label = ele.item
            #print(f"Now Processing: {label}") #here for troubleshooting
            self.wav_files[label] = [wavfilestruct(item.name) for item in Path(self.wavdir/label).glob("*.wav")]
            for wav_file in self.wav_files[label]:
                #print(f"Now Processing: {wav_file.item}") #here for troubleshooting
                wav_file.sample_rate,wav_file.channels,frames = getwavinfo(self.wavdir/label/wav_file.item)
                if frames < self.Window_Length:
                    print(f"Wave file: {wav_file} containes fewer frames than the frames in a window: {frames}<{self.Window_Length}")
                    print(f"skipping file: {wav_file}")
                    continue
                wav_file.samples = int((frames-self.Window_Length)/self.Window_Stride+1)# this converts raw frames to number of windows per file
                ele.samples+=wav_file.samples
            self.totsamples+=ele.samples

    def __len__(self):
        return self.totsamples

    def __getitem__(self, indx):
        indxhandler = indx
        # 1. Handle slice objects
        if isinstance(indx, slice):
            # Resolve the slice against the length of your internal data sequence
            print("Error: This object does not handle splicing, considering only the first element")
            indxhandler=indx[0]
        label, wavfile, offset = label_and_wavfile(self, indxhandler)
        startframe = offset*self.Window_Stride
        sample = getwavframes(self.wavdir/label/wavfile,
                          startframe=startframe,framelength=self.Window_Length)
        return sample, self.wav_labels_tensors[label]

    def getwavefile(self,indx):
        label, wavfile, offset = label_and_wavfile(self, indx)
        return wavfile

def altwavfile(wav_file_path):
    import struct
    with open(wav_file_path, "rb") as f:
        # 1. Read the first 44 bytes to get to the end of Subchunk1Size
        start_bytes = f.read(44)
        
        # 2. Unpack Subchunk1Size (4-byte little-endian integer at the end)
        subchunk1_size = struct.unpack("<I", start_bytes[16:20])[0]
        
        # 3. Calculate total header size
        # 20 bytes (already read) + Subchunk1Size + 8 bytes (Data ID & Data Size)
        total_header_size = 44 + subchunk1_size + 8
        
        print(f"Subchunk1Size: {subchunk1_size} bytes")
        print(f"Total Header Size: {total_header_size} bytes")
        # Bytes 20 and 21 contain the Audio Format Tag
        # '<H' means little-endian, unsigned short (2 bytes)
        format_tag = struct.unpack("<H", start_bytes[20:22])[0]
        
        print(f"Raw hex bytes: {start_bytes[20:22].hex(' ')}")
        print(f"Format Tag Integer: {format_tag}")
        
        # Identify the type
        if format_tag == 1:
            print("Meaning: Standard PCM (Uncompressed)")
        elif format_tag == 3:
            print("Meaning: IEEE Float")
        elif format_tag == 65534: # 0xFFFE
            print("Meaning: WAVE_FORMAT_EXTENSIBLE (Expects 56-byte header)")
        else:
            print(f"Meaning: Other/Compressed format (Code: {format_tag})")
        
        sample_rate=struct.unpack("<I", start_bytes[24:28])[0]
        channels=struct.unpack("<H", start_bytes[22:24])[0]
        bitwidth=struct.unpack("<H", start_bytes[34:36])[0]
    return sample_rate,channels,bitwidth

def getwavinfo(wav_file_path):
    try:
        with wave.open(str(wav_file_path), "rb") as w:
            # 1. Extract audio specs
            sample_rate = w.getframerate()
            channels = w.getnchannels()
            totframes = w.getnframes()
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        print(f"On File: {str(wav_file_path)}")
        sample_rate,channels,totframes=altwavfile(wav_file_path)
    return sample_rate,channels,totframes

def getwavframes(wav_file_path,startframe=0,framelength=None):
    """
    This is the function which retrieves the samples from the start frame to the framelength. A frame can be 2 channels or more, but it is only
    one single sample with respect to the sampling frequency of the wav file opened.

    :param wav_file_path: this is the total path and name of the wav file which needs to be read.
    :type wav_file_path: Path

    :param startframe: This is the start postion of the exact frame number.
    :type startframe: int

    :param framelength: This is the number of total frames needed.
    :type framelength: int

    :returns: a numpy array of just the samples that can fit within the start frame to end frame
    :rtype: numpy.ndarray
    """
    with wave.open(str(wav_file_path), "rb") as w:
        # 1. Extract audio specs
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        sample_width = w.getsampwidth() # 2 = 16-bit, 3 = 24-bit, 4 = 32-bit
        w.setpos(startframe)
        readframes = w.getnframes()-startframe
        if (framelength is not None) and (readframes >= framelength):
            readframes = framelength
        else:
            print("Error: requested frame number past the EOF")
        # 2. Read raw audio data
        raw_frames = w.readframes(readframes)

        # 3. Safe conversion into a NumPy array
        if sample_width == 2:
            audio_data = np.frombuffer(raw_frames, dtype=np.int16)
        elif sample_width == 4:
            audio_data = np.frombuffer(raw_frames, dtype=np.int32)
        elif sample_width == 3:
            # Handles tricky 24-bit audio that often breaks SciPy
            raw_bytes = np.frombuffer(raw_frames, dtype=np.uint8)
            audio_data = np.zeros(len(raw_bytes) // 3, dtype=np.int32)
            for i in range(3):
                audio_data |= raw_bytes[i::3].astype(np.int32) << (8 * (i + 1))
            audio_data >>= 8 # Shift back to sign-extend
        else:
            audio_data = np.frombuffer(raw_frames, dtype=np.int8)
    
        # 4. Reshape data if it is Stereo or Multi-channel
        audio_data = audio_data.reshape(-1,channels)
        audio_data = audio_data[:,0]#keep only one channel
        audio_data = audio_data.reshape(len(audio_data),1)
        #print(f"Successfully loaded! Sample Rate: {sample_rate} Hz, bit-width: {sample_width}, Shape: {audio_data.shape}")
    return audio_data

def label_and_wavfile(audiodataset,indx,datalabel=None):
    """
    This function relates the sample index number to the label or if the label is given then the wav file

    :param audiodataset: this is the total path and name of the wav file which needs to be read.
    :type audiodataset: Path

    :param indx: This is the start postion of the exact frame number.
    :type indx: int

    :param datalabel: This is the number of total frames needed.
    :type datalabel: int

    :return: returns a 3 dimension tuple of the label, the wav file and the offset 
    :rtype: tuple
    """
    offset = indx
    foundname = ""
    names = audiodataset.wav_labels
    if datalabel is not None:
        names = audiodataset.wav_files[datalabel]
        label = datalabel
    for ind in names:
        if offset < ind.samples:
            foundname = ind.item
            break
        elif(offset<ind.samples):
            offset = 0
        else:
            offset -= ind.samples
    if datalabel is None:
        label, wavfile, offset = label_and_wavfile(audiodataset,offset,datalabel=foundname)
    else:
        wavfile = foundname

    return label, wavfile, offset
