import fractions
import threading

import av
import numpy as np
import torch

from ltx_core.types import Audio


def decode_audio_from_file(
    path: str, device: torch.device, start_time: float = 0.0, max_duration: float | None = None
) -> Audio | None:
    """Decodes audio from a file, optionally seeking to a start time and limiting duration.
    Args:
        path: Path to the audio file.
        device: Device to place the resulting tensor on.
        start_time: Start time in seconds to begin reading audio from.
        max_duration: Maximum audio duration in seconds. If None, reads to end of file.
    Returns:
        An Audio object with waveform of shape (1, channels, samples), or None if decoding fails.
    """
    try:
        with av.open(path) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            sample_rate = stream.rate
            nchannels = stream.channels

            resampler = av.AudioResampler(format="flt", layout=stream.layout.name, rate=sample_rate)

            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    elif arr.shape[0] != nchannels and arr.shape[1] == nchannels:
                        arr = arr.T
                    chunks.append(arr)
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                elif arr.shape[0] != nchannels and arr.shape[1] == nchannels:
                    arr = arr.T
                chunks.append(arr)
    except av.AVError:
        return None

    if not chunks:
        return None

    audio = np.concatenate(chunks, axis=1).astype(np.float32)

    start_frame = int(start_time * sample_rate)
    audio = audio[..., start_frame:]
    if max_duration is not None:
        audio = audio[..., : int(max_duration * sample_rate)]

    if audio.shape[-1] == 0:
        return None

    waveform = torch.from_numpy(audio.copy()).to(device).unsqueeze(0)
    return Audio(waveform=waveform, sampling_rate=sample_rate)


def float32_to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert float32 audio [-1.0, 1.0] to int16, clipping before cast."""
    return np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)


def tensor_audio_to_numpy(audio_tensor: torch.Tensor, sample_rate: int) -> tuple[np.ndarray, int, int]:
    """Convert a torch tensor to a numpy array."""
    t = audio_tensor.cpu().float()
    if t.ndim == 3:
        t = t.squeeze(0)
    audio = t.numpy().astype(np.float32)
    if audio.ndim == 1:
        audio = audio.reshape(1, -1)
    nchannels = audio.shape[0]
    pcm = float32_to_int16(audio)
    result = pcm.T  # (samples, channels)
    if nchannels == 1:
        result = result.squeeze(-1)  # (samples,)
    return result.copy(order="C"), nchannels, sample_rate


def save_to_wav(file: str, wav: torch.Tensor | np.ndarray, sample_rate: int, nchannels: int=None) -> None:
    """Saves a tensor as a WAV file.
    Args:
        file: Path to save the WAV file.
        wav: Tensor of shape (channels, samples) or (1, channels, samples), or a numpy array.
        sample_rate: Sample rate of the audio.
        nchannels: Number of channels in the audio (required if wav is a numpy array).
    """
    if isinstance(wav, torch.Tensor):
        interleaved, nchannels, _ = tensor_audio_to_numpy(wav, sample_rate)
    elif isinstance(wav, np.ndarray) and nchannels is not None:
        interleaved = wav
    else:
        raise ValueError("wav must be a torch.Tensor or a numpy.ndarray")

    # normalise to packed (1, samples*channels) int16 for av
    arr = np.asarray(interleaved, dtype=np.int16)
    if arr.ndim == 1:
        packed = arr.reshape(1, -1)
    elif arr.ndim == 2 and arr.shape[0] != 1:
        # (samples, channels) -> (1, samples*channels)
        packed = arr.reshape(1, -1, order="C")
    else:
        packed = arr

    with av.open(file, mode="w", format="wav") as container:
        stream = container.add_stream("pcm_s16le", rate=sample_rate)
        layout = "mono" if nchannels == 1 else ("stereo" if nchannels == 2 else f"{nchannels}c")
        stream.layout = layout

        frame = av.AudioFrame.from_ndarray(packed, format="s16", layout=layout)
        frame.rate = sample_rate
        frame.pts = 0
        frame.time_base = fractions.Fraction(1, sample_rate)

        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def save_to_wav_async(file: str, wav: torch.Tensor | np.ndarray, sample_rate: int, nchannels: int=None) -> threading.Thread:
    """Fire-and-forget: runs save_to_wav in a background thread and returns immediately."""
    thread = threading.Thread(
        target=save_to_wav, args=(file, wav, sample_rate, nchannels), daemon=True
    )
    thread.start()
    return thread
