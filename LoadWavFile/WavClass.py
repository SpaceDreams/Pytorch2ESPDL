import numpy as np
import wave

# --- 1. Load the audio file ---
# Ensure you have a .wav file named "sample.wav" in the same directory, 
# or provide the full path to your audio file.
# For other formats (like .mp3), you would need to use a different library 
# like pydub to convert it to raw data first.

import struct
from pathlib import Path

class lablestruct:
    def __init__(self,item):
        self.item=item
        self.samples=0
        self.windows=0
class wavfilestruct:
    def __init__(self,item):
        self.item=item
        self.samples=0
        self.windows=0
        self.sample_rate=0
        self.channels=1

class AudioStruct:
    """
    This reads all wav files in the local directory labeled "audio_dir". The subdirectory has to be seperated
    by there classification labels. The directory names will create a list of labels. Within each directory
    are the wav files.

    :param Window_Samples: The number of seconds it would take to classify the signal; 
                          should be smaller than the minimum sized wav file.
    :type instr: float

    :param Window_Stride: estimated overlapping time, without skipping samples the max is Window_Length
    :type instr: float
    """
    def __init__(self, audio_dir,Window_Length,Window_Stride):
        self.audiodir = Path(audio_dir)
        self.Window_Length=Window_Length
        self.Window_Stride=Window_Stride
        self.totwindows=0
        # First create Labels based on the directory given:
        self.wav_labels = [lablestruct(item) for item in base_dir.iterdir() if item.is_dir()]

        # Now for each label I read the length of each wav file
        self.wav_files={}
        for label in self.wav_labels:
            self.wav_files[label.item] = [wavfilestruct(item) for file in label.item.glob("*.wav")]
            for wav_file in self.wav_files[label.item]:
                wav_file.sample_rate,wav_file.channels,wav_file.samples = getwavinfo(wav_file.item)
                wav_file.windows=(wav_file.samples/wav_file.sample_rate)/Window_Stride
                label.samples+=wav_file.samples
                label.windows+=wav_file.windows
                self.totwindows+=label.windows

    def __len__(self):
        return self.totwindows

    def __getitem__(self, window_number):

        label, wavfile = label_and_wavfile(self, window_number)
        sample = getwavframes(self.audiodir+label+wavefile,startframe=)
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label

def getwavinfo(wav_file_path):
    with wave.open(wav_file_path, "rb") as w:
        # 1. Extract audio specs
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        totframes = w.getnframes()
    return sample_rate,channels,totframes

def getwavframes(wav_file_path,startframe=0,framelength=None):
    with wave.open(wav_file_path, "rb") as w:
        # 1. Extract audio specs
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        sample_width = w.getsampwidth() # 2 = 16-bit, 3 = 24-bit, 4 = 32-bit
        w.setpos(start_frame)
        readframes = w.getnframes()-start_frame
        if (framelength is not None) and (readframes > framelength):
            readframes = framelength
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
        if channels > 1:
            audio_data = audio_data.reshape(-1, channels)
        print(f"Successfully loaded! Sample Rate: {sample_rate} Hz, bit-width: {sample_width}, Shape: {audio_data.shape}")
    return audio_data

def label_and_wavfile(audiodataset,window_number,label=None):
    """
    This function relates the sample index number to the label or if the label is given then the wav file
    """
    tot = window_number
    foundname = ""
    names = audiodataset.wav_labels
    if label is not None:
        names = audiodataset.wav_files[label]
    for ind in enumerate(names):
        if tot < ind.windows:
            foundname = names.item
            break
        else:
            tot -= ind.windows
    if label is None:
        offset,wavfile = label_and_wavfile(audiodataset,tot,label=foundname)
        newlabel = foundname

    return offset, wavfile, newlabel


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    from pathlib import Path
    audio_file_path = "FaucetData_48000_boot3.wav"
    # Get the directory of the current script, move two levels up, and target the file
    #file_path = (Path(__file__).parents[2] / "RawAudio").absolute() / audio_file_path
    audio_data,sample_rate=getaudiodata("../"+audio_file_path)
    duration = len(audio_data) / sample_rate
    time = np.linspace(0, duration, num=len(audio_data))
    # Initialize output with fallback values (e.g., 0)
    # --- 4. Plot the waveform ---
    plt.figure(figsize=(15, 5))
    plt.plot(time, audio_data)
    plt.title(f"Waveform of {audio_file_path}")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.show()
