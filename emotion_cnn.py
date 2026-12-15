"""Shared audio processing and lightweight CNN components for EmoRoute."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    import torch
    from torch import nn
except ImportError as exc:  # Give a clearer message than a nested import failure.
    raise SystemExit(
        "PyTorch is required. Install it with:\n"
        "  ..\\.venv\\Scripts\\python.exe -m pip install torch"
    ) from exc


TARGET_SR = 16_000
LABEL_NAMES = ["neutral", "angry", "sad", "fearful"]
EMOTION_ZH = {
    "neutral": "中性",
    "angry": "愤怒",
    "sad": "悲伤",
    "fearful": "恐惧或紧张",
}


def load_audio(path: str | Path, target_sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file as finite mono float32 samples at target_sr."""
    path = Path(path)
    signal, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if signal.shape[0] == 0:
        raise ValueError(f"Empty audio file: {path}")
    signal = signal.mean(axis=1, dtype=np.float32)
    if sample_rate != target_sr:
        divisor = math.gcd(int(sample_rate), target_sr)
        signal = resample_poly(
            signal,
            target_sr // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    if not np.isfinite(signal).all():
        raise ValueError(f"Audio contains NaN or infinite samples: {path}")
    return np.clip(signal, -1.0, 1.0)


def fix_audio_length(signal: np.ndarray, length: int, training: bool) -> np.ndarray:
    """Randomly crop/place during training and center crop/pad otherwise."""
    if len(signal) >= length:
        if training:
            start = random.randint(0, len(signal) - length)
        else:
            start = (len(signal) - length) // 2
        return signal[start : start + length].copy()

    missing = length - len(signal)
    left = random.randint(0, missing) if training else missing // 2
    return np.pad(signal, (left, missing - left)).astype(np.float32, copy=False)


def augment_waveform(signal: np.ndarray) -> np.ndarray:
    """Apply mild gain, shift, and noise augmentation to training audio."""
    signal = signal * random.uniform(0.75, 1.25)

    if random.random() < 0.5:
        max_shift = max(1, int(0.10 * len(signal)))
        shift = random.randint(-max_shift, max_shift)
        signal = np.roll(signal, shift)
        if shift > 0:
            signal[:shift] = 0.0
        elif shift < 0:
            signal[shift:] = 0.0

    if random.random() < 0.5:
        signal_power = float(np.mean(signal**2))
        if signal_power > 1e-10:
            snr_db = random.uniform(15.0, 30.0)
            noise_power = signal_power / (10.0 ** (snr_db / 10.0))
            noise = np.random.normal(0.0, math.sqrt(noise_power), len(signal))
            signal = signal + noise.astype(np.float32)

    return np.clip(signal, -1.0, 1.0).astype(np.float32, copy=False)


def _hz_to_mel(value: float | torch.Tensor) -> float | torch.Tensor:
    return 2595.0 * torch.log10(1.0 + value / 700.0) if isinstance(value, torch.Tensor) else 2595.0 * math.log10(1.0 + value / 700.0)


def _mel_to_hz(value: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, value / 2595.0) - 1.0)


def make_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Create a triangular mel filterbank without requiring librosa/torchaudio."""
    f_max = float(f_max or sample_rate / 2)
    mel_points = torch.linspace(
        float(_hz_to_mel(f_min)),
        float(_hz_to_mel(f_max)),
        n_mels + 2,
    )
    hz_points = _mel_to_hz(mel_points)
    frequencies = torch.linspace(0.0, sample_rate / 2, n_fft // 2 + 1)
    filters = torch.zeros(n_mels, len(frequencies))
    for index in range(n_mels):
        lower, center, upper = hz_points[index : index + 3]
        rising = (frequencies - lower) / torch.clamp(center - lower, min=1e-8)
        falling = (upper - frequencies) / torch.clamp(upper - center, min=1e-8)
        filters[index] = torch.clamp(torch.minimum(rising, falling), min=0.0)
    return filters


class LogMelExtractor(nn.Module):
    """Convert batches of waveforms shaped [batch, samples] to log-Mel features."""

    def __init__(
        self,
        sample_rate: int = TARGET_SR,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 64,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "mel_filter",
            make_mel_filterbank(sample_rate, n_fft, n_mels),
            persistent=False,
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power = spectrum.abs().square()
        mel = torch.matmul(self.mel_filter, power)
        log_mel = torch.log(mel.clamp_min(1e-10))
        mean = log_mel.mean(dim=-1, keepdim=True)
        std = log_mel.std(dim=-1, keepdim=True).clamp_min(1e-5)
        return (log_mel - mean) / std


def apply_spec_augment(features: torch.Tensor) -> torch.Tensor:
    """Mask one frequency band and one time band in a log-Mel feature map."""
    features = features.clone()
    frequency_bins, time_steps = features.shape[-2:]
    frequency_width = random.randint(0, min(8, frequency_bins // 4))
    if frequency_width:
        start = random.randint(0, frequency_bins - frequency_width)
        features[..., start : start + frequency_width, :] = 0.0
    time_width = random.randint(0, min(30, time_steps // 5))
    if time_width:
        start = random.randint(0, time_steps - time_width)
        features[..., :, start : start + time_width] = 0.0
    return features


class ConvBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


class TemporalEmotionCNN(nn.Module):
    """A compact 1D-CNN that treats Mel bins as input channels over time."""

    def __init__(self, n_mels: int = 64, num_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(n_mels, 96, dropout),
            ConvBlock(96, 160, dropout),
            ConvBlock(160, 224, dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(224 * 2, 128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(features)
        average = encoded.mean(dim=-1)
        maximum = encoded.amax(dim=-1)
        return self.classifier(torch.cat([average, maximum], dim=1))


def split_audio_chunks(signal: np.ndarray, length: int, overlap: float = 0.5) -> list[np.ndarray]:
    """Split long recordings into overlapping fixed-size chunks for inference."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must satisfy 0 <= overlap < 1")
    if len(signal) <= length:
        return [fix_audio_length(signal, length, training=False)]
    hop = max(1, int(length * (1.0 - overlap)))
    starts = list(range(0, len(signal) - length + 1, hop))
    final_start = len(signal) - length
    if starts[-1] != final_start:
        starts.append(final_start)
    return [signal[start : start + length].copy() for start in starts]


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    """Load a state-dict checkpoint across recent and older PyTorch versions."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)
