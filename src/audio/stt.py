import subprocess
import tempfile
import os
import sounddevice as sd
import numpy as np


def _get_default_input_device() -> int | None:
    """Get default input device index, handling tuple return from sounddevice."""
    default_device = sd.default.device
    # Handle _InputOutputPair (named tuple with [input, output] indices)
    if hasattr(default_device, '__getitem__'):
        try:
            return default_device[0] if default_device[0] >= 0 else None
        except (TypeError, IndexError):
            pass
    # Handle int
    if isinstance(default_device, int):
        return default_device if default_device >= 0 else None
    return None


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio from orig_sr to target_sr using scipy if available, else linear interpolation."""
    if orig_sr == target_sr:
        return audio

    try:
        from scipy.signal import resample
        # Calculate number of samples in target rate
        num_samples = int(len(audio) * target_sr / orig_sr)
        return resample(audio, num_samples)
    except ImportError:
        # Fallback: simple linear interpolation per channel
        duration = len(audio) / orig_sr
        t_orig = np.linspace(0, duration, len(audio))
        t_target = np.linspace(0, duration, int(duration * target_sr))
        if audio.ndim == 1:
            return np.interp(t_target, t_orig, audio).astype(audio.dtype)
        else:
            # Multi-channel: interpolate each channel separately
            result = np.empty((len(t_target), audio.shape[1]), dtype=audio.dtype)
            for ch in range(audio.shape[1]):
                result[:, ch] = np.interp(t_target, t_orig, audio[:, ch])
            return result


def _normalize_gain(audio: np.ndarray, target_rms_db: float = -20.0, max_gain_db: float = 40.0) -> np.ndarray:
    """
    Apply gain normalization to bring audio to a target RMS level.

    Args:
        audio: Float32 audio array (typically in range [-1, 1] but may exceed)
        target_rms_db: Target RMS level in dBFS (default -20 dBFS for speech)
        max_gain_db: Maximum gain magnitude in dB (allows up to 40dB attenuation for PipeWire over-gain)

    Returns:
        Normalized audio array, clipped to [-1, 1] range
    """
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)

    # Remove DC offset first (common with PipeWire over-gain)
    audio = audio - np.mean(audio)

    rms = np.sqrt(np.mean(audio ** 2))
    if rms == 0:
        return audio  # Silence, nothing to normalize

    current_rms_db = 20 * np.log10(rms)
    gain_db = target_rms_db - current_rms_db

    # Clamp gain magnitude to prevent excessive amplification of noise floor
    # Allow large attenuation (negative gain) for over-driven inputs like PipeWire
    gain_db = np.clip(gain_db, -max_gain_db, max_gain_db)

    if gain_db != 0:
        gain_linear = 10 ** (gain_db / 20)
        audio = audio * gain_linear

    # Hard clip to prevent any overflow when converting to int16
    return np.clip(audio, -1.0, 1.0)


def record_audio(
    duration: int,
    sample_rate: int = 16000,
    channels: int = 1,
    device: int | None = None,
    auto_gain: bool = True,
    target_rms_db: float = -20.0
) -> str:
    """
    Record audio from microphone and return path to WAV file.

    Args:
        duration: Recording duration in seconds
        sample_rate: Target sample rate for output WAV (default 16000 for whisper.cpp)
        channels: Number of channels (default 1 for mono)
        device: Specific device index to record from (None = system default)
        auto_gain: Whether to apply automatic gain normalization (default True)
        target_rms_db: Target RMS level for normalization in dBFS (default -20)

    Returns:
        Path to temporary WAV file
    """
    # Resolve device index
    if device is None:
        device = _get_default_input_device()

    # Query device capabilities to get native sample rate
    devices = sd.query_devices()
    if device is not None and device < len(devices):
        dev_info = devices[device]
        native_sr = int(dev_info['default_samplerate'])
        max_channels = dev_info['max_input_channels']
        # Clamp channels to device capability
        channels = min(channels, max_channels)
    else:
        native_sr = sample_rate

    # Record at native sample rate using float32 to avoid clipping during capture
    # Float32 can represent values beyond [-1, 1] which PipeWire seems to produce
    frames = int(duration * native_sr)
    audio = sd.rec(frames, samplerate=native_sr, channels=channels, dtype="float32", device=device)
    sd.wait()

    # Apply gain normalization if enabled (handles PipeWire over-gain)
    if auto_gain:
        audio = _normalize_gain(audio, target_rms_db=target_rms_db)

    # Resample to target sample rate if needed
    if native_sr != sample_rate:
        audio = _resample_audio(audio, native_sr, sample_rate)

    # Convert to int16 for WAV output
    audio_int16 = (audio * 32767).astype(np.int16)

    # Write WAV file
    import wave
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())

    return tmp.name


def transcribe(wav_path: str, model_path: str, language: str = "en",
               whisper_cli: str = "whisper-cli", threads: int = None) -> str:
    """Run whisper.cpp on a WAV file and return the transcript."""
    if threads is None:
        threads = os.cpu_count() or 4

    result = subprocess.run(
        [whisper_cli, "-m", model_path, "-f", wav_path, "--language", language,
         "-t", str(threads), "--no-prints", "--output-txt"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"whisper.cpp failed: {result.stderr}")

    # whisper.cpp writes output to <input_filename>.txt, i.e. it appends
    # ".txt" to the full wav_path rather than replacing the extension.
    txt_path = wav_path + ".txt"
    try:
        with open(txt_path) as f:
            return f.read().strip()
    finally:
        for p in (txt_path, wav_path):
            if os.path.exists(p):
                os.unlink(p)


def listen(duration: int, model_path: str, language: str = "en",
           sample_rate: int = 16000, whisper_cli: str = "whisper-cli",
           threads: int = None, device: int | None = None,
           auto_gain: bool = True) -> str:
    """Record + transcribe in one call."""
    wav = record_audio(duration, sample_rate, device=device, auto_gain=auto_gain)
    return transcribe(wav, model_path, language, whisper_cli, threads)