# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
lib_dir = Path(__file__).resolve().parents[2]
print(lib_dir)
sys.path.append(str(lib_dir))
# My Library:
from pytorch2ESPDL.LoadWavFiles.WavClass import getwavinfo
audiopath = [lib_dir/"examples"/"rawdata"/"Coqui frog samples"/"1 06-18-2025.wav"]
audiopath.extend([lib_dir/"examples"/"rawdata"/"coqui frog one sec"/"coqui-1-001.wav"])
audiopath.extend([lib_dir/"examples"/"rawdata"/"coqui frog field sound"/"SMM001"/"SMM001_20221026_165300.wav"])
for itm in audiopath:
    print(itm.stem)
    srate, channels, totframes = getwavinfo(itm)
    print(f"Sampling Rate: {srate}")
    print(f"Channels: {channels}")
    print(f"Total Frames: {totframes}")