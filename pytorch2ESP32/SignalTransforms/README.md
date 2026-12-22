# Functionality:
The torch spectrograms are [here](https://docs.pytorch.org/audio/stable/transforms.html)
The esp-dl transforms that are computed similar to torch are [here](https://docs.pytorch.org/audio/stable/compliance.kaldi.html)
The esp-dl github is [here](https://github.com/espressif/esp-dl/tree/master/esp-dl/audio)

This library will do the following:
1) take the FFT of a signal using methods exactly the same as the ESP32s3. This only needs the sampling frequency, and the number of binning frequencies.
2) Build a spectrogram from fft's based on the desired model window size and the stride
3) Transpose the output to make it compliant with torch's [conv1D](https://docs.pytorch.org/docs/2.13/generated/torch.nn.Conv1d.html), with time on the far axis. This also works with esp-dl streaming [functionality](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_deploy_streaming_model.html#model-quantization) 