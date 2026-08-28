import numpy as np

def esp32_hann_window(N):
    """Generates the standard Hann window used in ESP-DSP."""
    # Matches dsps_wind_hann_f32 logic
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N) / (N - 1)))

def compute_esp32s3_spectrogram(signal, fft_size=512, hop_size=256):
    """
    Computes a spectrogram mirroring the exact ESP-DSP pipeline 
    used on the ESP32-S3 hardware.
    :param: signal: 
    :type:  numpy array
    """
    num_samples = len(signal)
    # Calculate total matching frames (truncates remaining data just like rolling DMA)
    num_frames = (num_samples - fft_size) // hop_size + 1
    
    # 1. Initialize window coefficients (dsps_wind_hann_f32)
    window = esp32_hann_window(fft_size)
    window = window.reshape(len(window),1)
    # Pre-allocate output matrix (only positive frequencies up to Nyquist: N//2)
    spectrogram = np.zeros((fft_size // 2, num_frames))
    
    for frame_idx in range(num_frames):
        # 2. Extract window slice from time-domain stream
        start = frame_idx * hop_size
        end = start + fft_size
        time_slice = signal[start:end]
        # 3. Apply Windowing
        windowed_slice = time_slice * window
        
        # 4. Pack into Interleaved Complex Array (Real, Imag, Real, Imag...)
        # This matches the memory layout required by dsps_fft_r2_fc32
        esp_complex_buffer = np.zeros((fft_size,1), dtype=complex)
        esp_complex_buffer.real = windowed_slice
        esp_complex_buffer.imag = 0.0
        
        # 5. Execute Radix-2 Complex FFT (dsps_fft_r2_fc32)
        # Note: Standard numpy fft outputs reordered data; we use raw unshifted 1D transforms
        fft_output = np.fft.fft(esp_complex_buffer)
        fft_output.reshape(len(fft_output),1)
        
        # 7. Compute Power Spectrum Magnitude Squared
        # In C, this is: magnitude[i] = (real*real + imag*imag)
        power_spectrum = np.abs(fft_output) ** 2
        
        # 8. Squeeze to One-Sided Real Spectrum (Discard negative alias frequencies)
        spectrogram[:, frame_idx] = power_spectrum[:fft_size // 2,0]
        
    return spectrogram

# --- Verification & Example Usage ---
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # Simulate a 1-second 16kHz audio stream with a 1kHz tone
    fs = 16000  
    t = np.linspace(0, 1.0, fs, endpoint=False)
    simulated_signal = np.sin(2 * np.pi * 1000 * t)  
    
    # Run the ESP32-S3 pipeline emulator
    NFFT = 512
    HOP = 256
    esp32_spec = compute_esp32s3_spectrogram(simulated_signal, fft_size=NFFT, hop_size=HOP)
    
    # 1. Set the domain ranges
    x_min, x_max = t[0], t[-1]
    y_min, y_max = fs/2,0

    # 2. Plot Z as colors on a 2D plane
    plt.figure(figsize=(6, 5))
    heatmap = plt.imshow(esp32_spec, extent=[x_min, x_max, y_min, y_max], aspect='auto')
    # 3. Add a colorbar legend to decode the values
    plt.colorbar(heatmap, label='Magnitude')
    plt.show()

    print(f"Spectrogram shape (Frequency Bins x Time Frames): {esp32_spec.shape}")
    print(f"Top 5 Peak values in frame 0: {np.sort(esp32_spec[:, 0])[-5:]}")
