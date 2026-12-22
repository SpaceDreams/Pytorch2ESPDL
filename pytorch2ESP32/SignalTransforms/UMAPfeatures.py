from Spectrogram import compute_esp32s3_spectrogram
import numpy as np
import umap
import matplotlib.pyplot as plt

# --- 2. Generate Simulated Dataset (Audio Clones) ---
# We will create 100 total samples: 50 low-freq hums (Class 0) and 50 high-freq squeaks (Class 1)
np.random.seed(42)
fs = 16000
t = np.linspace(0, 1.0, fs, endpoint=False)

num_samples_per_class = 50
dataset_signals = []
labels = []

# Class 0: 500 Hz Tone + Noise
for _ in range(num_samples_per_class):
    noise = np.random.normal(0, 0.2, len(t))
    signal = np.sin(2 * np.pi * 500 * t) + noise
    dataset_signals.append(signal)
    labels.append(0)

# Class 1: 3000 Hz Tone + Noise
for _ in range(num_samples_per_class):
    noise = np.random.normal(0, 0.2, len(t))
    signal = np.sin(2 * np.pi * 3000 * t) + noise
    dataset_signals.append(signal)
    labels.append(1)

# --- 3. Process and Flatten Spectrograms for UMAP ---
NFFT = 512
HOP = 256
feature_vectors = []

for signal in dataset_signals:
    # Get 2D matrix (Bins x Frames)
    spec = compute_esp32s3_spectrogram(signal, fft_size=NFFT, hop_size=HOP)
    
    # Optional Edge Impulse trick: Convert to dB and clip noise floor to mimic their engine
    spec_db = 10 * np.log10(spec + 1e-10)
    spec_db = np.clip(spec_db, -52, None) # Clamped at -52 dB
    
    # CRITICAL STEP: Flatten 2D (256, 61) into 1D array of 15,616 elements
    flattened_spec = spec_db.flatten()
    feature_vectors.append(flattened_spec)

# Convert to 2D master matrix: Shape will be (100 samples, 15616 features)
X = np.array(feature_vectors)
y = np.array(labels)

print(f"Master Feature Matrix Shape: {X.shape}")

# --- 4. Initialize and Run UMAP ---
# n_neighbors controls local vs global structure grouping
# min_dist controls how tightly UMAP packs points together
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
embedding = reducer.fit_transform(X)

print(f"UMAP Output Coordinates Shape: {embedding.shape}")

# --- 5. Plot the UMAP Feature Explorer ---
plt.figure(figsize=(8, 6))
scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=y, cmap='coolwarm', edgecolors='k', alpha=0.8)
plt.title("UMAP Projection of ESP32-S3 Spectrogram Features")
plt.xlabel("UMAP Dimension 1")
plt.ylabel("UMAP Dimension 2")
cbar = plt.colorbar(scatter, ticks=[0, 1])
cbar.set_ticklabels(['500 Hz Hum', '3000 Hz Squeak'])
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()