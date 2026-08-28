import torch
import torch.nn.functional as F
from .Spectrogram import compute_esp32s3_spectrogram

class Custom24BitSpectrogram(torch.nn.Module):
    """
    This uses a Spectrogram calculation that is easy to replicate on the esp32s3 

    :param n_fft: This is dictad by the sampling frequency and the desired frequency resolution :math:`\\Delta f = f_s / n_fft`
    :type instr: int

    :param hop_length: how many samples to shift per window, without skipping samples the max is Samples_per_Window
    :type instr: int
    """
    def __init__(self, sample_rate=48000, n_fft=512, hop_length=256):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        # Use full 24-bit scaling: 2^23 - 1
        self.scale_factor = 8388607.0 
        self.window = torch.hann_window(n_fft)

    def forward(self, waveform):
        # waveform expected as int32 or float scaled by 2^23
        waveform = waveform / self.scale_factor
        power_spec = compute_esp32s3_spectrogram(
            waveform, 
            fft_size=self.n_fft, 
            hop_size=self.hop_length
        )
        return torch.log(torch.from_numpy(power_spec))#The only time a zero will occur is if there's an error