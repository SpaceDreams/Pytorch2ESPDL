import os
import torch
from torch import nn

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