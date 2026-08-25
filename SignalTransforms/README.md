This library will do the following:
1) take the FFT of a signal using methods exactly the same as the ESP32s3. This only needs the sampling frequency, and the number of binning frequencies.
2) Build a spectrogram from fft's based on the desired model window size and the stride