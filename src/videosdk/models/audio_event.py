"""Optional CLAP audio-event encoder wrapper for non-speech sound retrieval.

Requires optional dependencies not installed by default:
    pip install transformers librosa

Enforces the same sequential memory lifecycle as OpenCLIP and Whisper:
- Weights are loaded lazily only during active inference.
- Calling unload() releases model references and clears CUDA cache.
"""

import logging
import wave
from pathlib import Path
from typing import Any

import numpy as np

from videosdk.config import Config
from videosdk.errors import VideoSDKError
from videosdk.models.memory import get_device, unload_model

logger = logging.getLogger(__name__)


def _read_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file into a float32 mono waveform in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    if sample_width == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sample_width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise VideoSDKError(f"Unsupported WAV sample width ({sample_width} bytes): {wav_path}")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), sample_rate


def slice_audio_windows(
    waveform: np.ndarray,
    sample_rate: int,
    window_seconds: float = 5.0,
    stride_seconds: float = 2.5,
) -> list[tuple[float, float, np.ndarray]]:
    """Split a mono waveform into overlapping fixed-duration windows.

    Returns:
        List of (start_sec, end_sec, chunk_waveform) tuples.
    """
    if waveform.size == 0 or sample_rate <= 0:
        return []
    if window_seconds <= 0 or stride_seconds <= 0:
        raise ValueError("window_seconds and stride_seconds must be positive")

    win_len = max(1, round(window_seconds * sample_rate))
    step_len = max(1, round(stride_seconds * sample_rate))
    total_len = waveform.shape[0]

    if total_len <= win_len:
        return [(0.0, total_len / sample_rate, waveform)]

    windows: list[tuple[float, float, np.ndarray]] = []
    pos = 0
    while pos < total_len:
        end_pos = min(total_len, pos + win_len)
        windows.append((pos / sample_rate, end_pos / sample_rate, waveform[pos:end_pos]))
        if end_pos >= total_len:
            break
        pos += step_len
    return windows


class AudioEventEncoder:
    """Lazy-loaded CLAP encoder for non-speech audio event search."""

    def __init__(self, config: Config | None = None, device: Any = "auto") -> None:
        self.config = config or Config()
        self.device = get_device(device) if isinstance(device, str) else device
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        """Load CLAP model and processor if optional dependencies are available."""
        if self.model is not None:
            return
        try:
            from transformers import ClapModel, ClapProcessor  # type: ignore[import-not-found]
        except ImportError as error:
            raise VideoSDKError(
                "CLAP audio-event search requires optional packages. "
                "Install them with: pip install transformers (or pip install 'videosdk[audio]')"
            ) from error

        logger.info("Loading CLAP model %s on %s", self.config.clap_model_name, self.device)
        self.processor = ClapProcessor.from_pretrained(self.config.clap_model_name)
        model = ClapModel.from_pretrained(self.config.clap_model_name)
        model.to(self.device)
        model.eval()
        self.model = model

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a sound description (e.g. 'applause', 'rain') into a 1xD unit vector."""
        if self.model is None or self.processor is None:
            self.load()

        import torch

        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        return np.asarray(features.cpu().to(torch.float32).numpy(), dtype=np.float32)

    def encode_audio_file(
        self, wav_path: str | Path
    ) -> tuple[list[tuple[float, float]], np.ndarray]:
        """Compute L2-normalized CLAP embeddings over overlapping windows of a WAV file."""
        path = Path(wav_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        waveform, sample_rate = _read_wav_mono(path)
        windows = slice_audio_windows(
            waveform,
            sample_rate,
            window_seconds=self.config.clap_window_seconds,
            stride_seconds=self.config.clap_stride_seconds,
        )
        if not windows:
            return [], np.empty((0, self.config.clap_dim), dtype=np.float32)

        if self.model is None or self.processor is None:
            self.load()

        import torch

        timestamps = [(start, end) for start, end, _ in windows]
        chunks = [chunk for _, _, chunk in windows]
        if sample_rate != self.config.clap_sample_rate:
            # Lightweight linear resampling without requiring torchaudio/librosa
            target_sr = self.config.clap_sample_rate
            resampled: list[np.ndarray] = []
            for chunk in chunks:
                target_len = max(1, round(len(chunk) * target_sr / sample_rate))
                old_idx = np.linspace(0.0, 1.0, num=len(chunk), endpoint=False)
                new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                resampled.append(np.interp(new_idx, old_idx, chunk).astype(np.float32))
            chunks = resampled
            sample_rate = target_sr

        inputs = self.processor(
            audio=chunks,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_audio_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
        matrix = np.asarray(features.cpu().to(torch.float32).numpy(), dtype=np.float32)
        return timestamps, matrix

    def unload(self) -> None:
        """Release CLAP model weights and clear GPU memory."""
        self.model = None
        self.processor = None
        unload_model(None)
