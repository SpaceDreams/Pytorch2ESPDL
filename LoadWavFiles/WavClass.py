import numpy as np
import wave
from pathlib import Path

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
    This reads all wav files in the local directory labeled "audio_dir". The subdirectory has to be seperated
    by there classification labels. The directory names will create a list of labels. Within each directory
    are the wav files. This struct assumes all sampling frequencies are the same with no error checking.

    :param Samples_per_Window: The number of samples per window; this assumes a fixed sampling frequency. Minimum is the smallest wav file
    :type instr: int

    :param sample_stride: how many samples to shift per window, without skipping samples the max is Samples_per_Window
    :type instr: int
    """
    def __init__(self, wavdir, Samples_per_Window, sample_stride):
        self.wavdir = Path(wavdir)
        self.Window_Length=int(Samples_per_Window)
        self.Window_Stride=int(sample_stride) # To prevent errors make sure there ints before initializing the struct
        self.totsamples=0
        # First create Labels based on the directory given:
        self.wav_labels = [labelstruct(item.name) for item in wavdir.iterdir() if item.is_dir()]
        # Now for each label I read the length of each wav file
        self.wav_files={}
        for ele in self.wav_labels:
            label = ele.item
            self.wav_files[label] = [wavfilestruct(item.name) for item in Path(self.wavdir/label).glob("*.wav")]
            for wav_file in self.wav_files[label]:
                wav_file.sample_rate,wav_file.channels,wav_file.samples = getwavinfo(self.wavdir/label/wav_file.item)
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
        sample = getwavframes(self.wavdir/label/wavfile,
                          startframe=offset*self.Window_Stride,framelength=self.Window_Length)
        return sample, label

    def getwavefile(self,indx):
        label, wavfile, offset = label_and_wavfile(self, indx)
        return wavfile

def getwavinfo(wav_file_path):
    with wave.open(str(wav_file_path), "rb") as w:
        # 1. Extract audio specs
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        totframes = w.getnframes()
    return sample_rate,channels,totframes

def getwavframes(wav_file_path,startframe=0,framelength=None):
    with wave.open(str(wav_file_path), "rb") as w:
        # 1. Extract audio specs
        sample_rate = w.getframerate()
        channels = w.getnchannels()
        sample_width = w.getsampwidth() # 2 = 16-bit, 3 = 24-bit, 4 = 32-bit
        w.setpos(startframe)
        readframes = w.getnframes()-startframe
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
        audio_data = audio_data.reshape(len(audio_data),channels)
        #print(f"Successfully loaded! Sample Rate: {sample_rate} Hz, bit-width: {sample_width}, Shape: {audio_data.shape}")
    return audio_data

def label_and_wavfile(audiodataset,indx,datalabel=None):
    """
    This function relates the sample index number to the label or if the label is given then the wav file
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
        else:
            offset -= ind.samples
    if datalabel is None:
        label, wavfile, offset = label_and_wavfile(audiodataset,offset,datalabel=foundname)
    else:
        wavfile = foundname

    return label, wavfile, offset


#if __name__ == '__main__':
#    import matplotlib.pyplot as plt
#    from pathlib import Path
#    audio_file_path = "FaucetData_48000_boot3.wav"
#    # Get the directory of the current script, move two levels up, and target the file
#    #file_path = (Path(__file__).parents[2] / "RawAudio").absolute() / audio_file_path
#    audio_data,sample_rate=getaudiodata("../"+audio_file_path)
#    duration = len(audio_data) / sample_rate
#    time = np.linspace(0, duration, num=len(audio_data))
#    # Initialize output with fallback values (e.g., 0)
#    # --- 4. Plot the waveform ---
#    plt.figure(figsize=(15, 5))
#    plt.plot(time, audio_data)
#    plt.title(f"Waveform of {audio_file_path}")
#    plt.xlabel("Time [s]")
#    plt.ylabel("Amplitude")
#    plt.show()
