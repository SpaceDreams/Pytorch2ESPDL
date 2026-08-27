import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as kaldi

class KaldiSpectrogram(nn.Module):
    def __init__(self, sample_frequency=16000.0, frame_length=25.0, frame_shift=10.0):
        super().__init__()
        self.sample_frequency = sample_frequency
        self.frame_length = frame_length
        self.frame_shift = frame_shift

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # kaldi.spectrogram expects a 2D tensor of shape (channel, time)
        # and expects un-normalized 16-bit PCM scale values (e.g., float range [-32768, 32767])
        return kaldi.spectrogram(
            waveform,
            sample_frequency=self.sample_frequency,
            frame_length=self.frame_length,
            frame_shift=self.frame_shift
        )