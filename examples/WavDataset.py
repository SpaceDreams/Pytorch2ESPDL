import os
import torch
from torch.utils.data import DataLoader
# include the library:
import sys
from pathlib import Path
# Locate the parent directory and add it to the system path
parent_dir = str(Path(__file__).resolve().parent.parent)
sys.path.append(parent_dir)
# My Library:
from SignalTransforms import Custom24BitSpectrogram
from main import WavDataset, AudioCNN

EPOCHS = 100
LEARNING_RATE = 0.005

training_data = WavDataset("./training",\
    transform=Custom24BitSpectrogram(sample_rate=48000, n_fft=512, hop_length=256))

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=False)

testing_data = WavDataset("./testing",\
    transform=Custom24BitSpectrogram(sample_rate=48000, n_fft=512, hop_length=256))

validation_dataloader = DataLoader(testing_data, batch_size=64, shuffle=False)

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

# Instantiate model
model = AudioCNN(input_length=512*48000, classes=2).to(device)
print(model)

# Equivalent to Keras Adam optimizer (beta_1, beta_2 match PyTorch's defaults: betas=(0.9, 0.999))
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999))

# Equivalent to categorical_crossentropy loss
# Note: If your targets are one-hot encoded, use nn.CrossEntropyLoss (which expects class indices) 
# or nn.BCEWithLogitsLoss depending on your exact label format.
criterion = nn.CrossEntropyLoss()

# Training Loop
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        optimizer.zero_grad()          # Clear previous gradients
        outputs = model(inputs)        # Forward pass
        loss = criterion(outputs, targets) # Compute loss
        loss.backward()                # Backward pass (gradients)
        optimizer.step()               # Update weights
        
        running_loss += loss.item()
        
    # Validation phase
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in validation_loader:
            outputs = model(inputs)
            val_loss += criterion(outputs, targets).item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            
    val_accuracy = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}, Val Acc: {val_accuracy:.2f}%")