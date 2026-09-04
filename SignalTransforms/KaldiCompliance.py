import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as kaldi

class KaldiSpectrogram(nn.Module):
    def __init__(self, sample_frequency=48000.0, frame_length=25.0, frame_shift=10.0):
        super().__init__()
        self.sample_frequency = sample_frequency
        self.frame_length = frame_length
        self.frame_shift = frame_shift

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        torchwaveform = torch.from_numpy(waveform).float().T/(2**23-1)*2**15
        # kaldi.spectrogram expects a 2D tensor of shape (channel, time)
        # and expects un-normalized 16-bit PCM scale values (e.g., float range [-32768, 32767])
        res= kaldi.spectrogram(
            torchwaveform,
            sample_frequency=self.sample_frequency,
            frame_length=self.frame_length,
            frame_shift=self.frame_shift
        )
        return torch.transpose(res, 0, 1)/2**15 # This places time on the 3rd dim, compliant with esp-dl streaming

class Kaldifbank(nn.Module):#Mel-filterbank
    def __init__(self, sample_frequency=48000.0,frame_length=0.02, frame_shift=0.01,filter_number=40,
                 low_frequency=0,high_frequency=0,noise_floor=-52):
        super().__init__()
        self.sample_frequency = sample_frequency
        self.frame_length = frame_length#Units are seconds
        self.frame_shift = frame_shift#Units are seconds
        self.filter_number = filter_number
        self.low_frequency=low_frequency
        self.high_frequency=high_frequency
        self.noise_floor = noise_floor #in dB

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        torchwaveform = torch.from_numpy(waveform).float().T/(2**23-1)*2**15
        # kaldi.spectrogram expects a 2D tensor of shape (channel, time)
        # and expects un-normalized 16-bit PCM scale values (e.g., float range [-32768, 32767])
        res = kaldi.fbank(
            torchwaveform,
            sample_frequency=self.sample_frequency,
            frame_length=self.frame_length*1000,#Units are milliseconds
            frame_shift=self.frame_shift*1000,#Units are milliseconds
            num_mel_bins=self.filter_number,
            low_freq=self.low_frequency,
            high_freq=self.high_frequency,
            raw_energy = self.noise_floor,
            round_to_power_of_two=True,
            window_type="hamming",
            dither=0.0,
            preemphasis_coefficient=0.0
        )
        return torch.transpose(res, 0, 1)/2**15 # This places time on the 3rd dim, compliant with esp-dl streaming

class KaldiMFCC(nn.Module):
    def __init__(self, sample_frequency=48000.0,n_of_coeffs=13,frame_length=0.02, frame_shift=0.01,
                 filter_number=32, low_frequency=0, high_frequency=0,preemphasis_coefficient=0.98):
        super().__init__()
        self.sample_frequency = sample_frequency
        self.n_of_coeffs=n_of_coeffs
        self.frame_length = frame_length#Units are seconds
        self.frame_shift = frame_shift#Units are seconds
        self.filter_number = filter_number
        self.low_frequency = low_frequency
        self.high_frequency = high_frequency
        self.preemphasis_coefficient = preemphasis_coefficient #in dB

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        torchwaveform = torch.from_numpy(waveform).float().T/(2**23-1)*2**15
        # kaldi.spectrogram expects a 2D tensor of shape (channel, time)
        # and expects un-normalized 16-bit PCM scale values (e.g., float range [-32768, 32767])
        res= kaldi.mfcc(
            torchwaveform,
            sample_frequency=self.sample_frequency,
            num_ceps=self.n_of_coeffs,
            frame_length=self.frame_length*1000,#Units are milliseconds
            frame_shift=self.frame_shift*1000,#Units are milliseconds
            num_mel_bins=self.filter_number,
            low_freq=self.low_frequency,
            high_freq=self.high_frequency,
            preemphasis_coefficient = self.preemphasis_coefficient,
            window_type="hamming",      # Force Hamming match
            dither=0.0                  # Turn off Kaldi's random noise element
        )
        return torch.transpose(res, 0, 1)/2**15 # This places time on the 3rd dim, compliant with esp-dl streaming