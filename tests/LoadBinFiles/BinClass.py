import os
from torch.utils.data import DataLoader
import torch
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
lib_dir = str(Path(__file__).resolve().parent.parent.parent)
print(lib_dir)
sys.path.append(lib_dir)
# My Library:
from LoadBinFiles import BinStruct
import matplotlib.pyplot as plt

bindir = Path(__file__).parent.parent.parent/"examples"/"bindata"
alldata = BinStruct(bindir,99,40)#timedim =99; num_of_mel_coeffs=40
labels = alldata.labels
train_dataloader = DataLoader(alldata, batch_size=1, shuffle=False)
# Display image and label.
# 1. Set the domain ranges
x_min, x_max = 0, 1
y_min, y_max = 40,0
for train_features, train_labels in train_dataloader:
    print(train_features.shape)
    torch.transpose(train_features, 1, 2)
    ## 2. Plot Z as colors on a 2D plane
    plt.figure(figsize=(6, 5))
    plt.title(labels[train_labels.item()])
    heatmap = plt.imshow(train_features[0].T, extent=[x_min, x_max, y_min, y_max], aspect='auto')
    # 3. Add a colorbar legend to decode the values
    plt.colorbar(heatmap, label='Magnitude')
    plt.show()
    # Pauses and waits for Enter
    user_input = input("Press Enter to run the next step (or type 'q' to quit): ")
    
    # Optional: Break out of the loop if you type something else
    if user_input.lower() == 'q':
        print("Quitting program...")
        break