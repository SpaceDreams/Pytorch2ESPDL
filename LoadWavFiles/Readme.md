
# Dataset
The torch spectrograms are [here](https://docs.pytorch.org/audio/stable/transforms.html)
The esp-dl transforms that are computed similar to torch are [here](https://docs.pytorch.org/audio/stable/compliance.kaldi.html)
The esp-dl github is [here](https://github.com/espressif/esp-dl/tree/master/esp-dl/audio)

The the audio directory assumes the structure
```
Audio Directory Structure:
audio_dir/
├── label1/
│   ├── firstwav.wav
│   └── secondwav.wav
├── label2/
│   ├── name2.wav
│   └── anyname.wav
├── label3/
│   └── finally.wav
```
There can be many labels, many wav files.

Each wav file has a sample length, the sum of each wave files sample length, divided by the window length is the total length.
The get_item function will take an index that is between zero and the total length; it will have to find the wav file, then extract only
a window's length worth of data.

Each directory has a length, and each wav has a length. So, to determine the label I loop through the directory lengths until the sum is greater. Then I do the same for the wav file in that directory.