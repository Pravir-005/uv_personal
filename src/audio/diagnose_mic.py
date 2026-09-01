#!/usr/bin/env python3
"""
Microphone diagnostic script for hypervoice-agent STT pipeline.

Usage:
    python -m src.audio.diagnose_mic [--duration SECONDS] [--output PATH]

Outputs:
    - Lists all input devices with their capabilities
    - Shows current default device
    - Records test audio and saves to fixed path (/tmp/mic_diagnostic.wav by default)
    - Prints signal statistics (peak, RMS, zero-sample %, clipping detection)
"""

import argparse
import sys
import numpy as np
import sounddevice as sd
import wave
import tempfile


def list_devices():
    """Print all available input devices with their capabilities."""
    print("=" * 70)
    print("AVAILABLE INPUT DEVICES")
    print("=" * 70)
    devices = sd.query_devices()
    default_device = sd.default.device
    if isinstance(default_device, (list, tuple)):
        default_input = default_device[0]
    else:
        default_input = default_device

    print(f"\nCurrent default input device index: {default_input}")
    print(f"Current default device tuple: {sd.default.device}\n")

    input_devices = []
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            input_devices.append((i, dev))
            marker = " <- DEFAULT" if i == default_input else ""
            print(f"  [{i}] {dev['name']}{marker}")
            print(f"      Max input channels: {dev['max_input_channels']}")
            print(f"      Default sample rate: {dev['default_samplerate']:.0f} Hz")
            print(f"      Host API: {dev['hostapi']}")
            print()

    if not input_devices:
        print("  NO INPUT DEVICES FOUND!")
        sys.exit(1)

    return input_devices


def compute_signal_stats(audio: np.ndarray, sample_rate: int) -> dict:
    """Compute basic signal statistics on recorded audio."""
    # Flatten to mono if stereo for analysis
    if audio.ndim > 1:
        audio_mono = audio.mean(axis=1)
    else:
        audio_mono = audio

    # Convert to float for analysis (avoid int16 overflow in calculations)
    audio_float = audio_mono.astype(np.float32)

    peak = np.max(np.abs(audio_float))
    rms = np.sqrt(np.mean(audio_float ** 2))
    zero_samples = np.sum(audio_mono == 0)
    zero_percent = (zero_samples / len(audio_mono)) * 100

    # Check for clipping (hitting int16 max/min)
    int16_max = 32767
    int16_min = -32768
    clipping_max = np.sum(audio_mono == int16_max)
    clipping_min = np.sum(audio_mono == int16_min)
    clipping_total = clipping_max + clipping_min
    clipping_percent = (clipping_total / len(audio_mono)) * 100

    # Dynamic range estimate
    if rms > 0:
        crest_factor = peak / rms
    else:
        crest_factor = 0.0

    return {
        "peak_amplitude": peak,
        "rms_level": rms,
        "peak_db": 20 * np.log10(peak) if peak > 0 else -np.inf,
        "rms_db": 20 * np.log10(rms) if rms > 0 else -np.inf,
        "zero_samples": int(zero_samples),
        "zero_percent": zero_percent,
        "clipping_samples": int(clipping_total),
        "clipping_percent": clipping_percent,
        "clipping_at_max": int(clipping_max),
        "clipping_at_min": int(clipping_min),
        "crest_factor": crest_factor,
        "duration_seconds": len(audio_mono) / sample_rate,
        "total_samples": len(audio_mono),
    }


def print_signal_stats(stats: dict):
    """Pretty-print signal statistics."""
    print("=" * 70)
    print("SIGNAL STATISTICS")
    print("=" * 70)
    print(f"  Duration:          {stats['duration_seconds']:.2f} seconds")
    print(f"  Total samples:     {stats['total_samples']}")
    print(f"  Peak amplitude:    {stats['peak_amplitude']:.1f} ({stats['peak_db']:.1f} dBFS)")
    print(f"  RMS level:         {stats['rms_level']:.1f} ({stats['rms_db']:.1f} dBFS)")
    print(f"  Crest factor:      {stats['crest_factor']:.2f}")
    print(f"  Zero samples:      {stats['zero_samples']} ({stats['zero_percent']:.1f}%)")
    print(f"  Clipping samples:  {stats['clipping_samples']} ({stats['clipping_percent']:.2f}%)")
    print(f"    At +32767:       {stats['clipping_at_max']}")
    print(f"    At -32768:       {stats['clipping_at_min']}")

    # Interpretation hints
    print("\n  INTERPRETATION:")
    if stats['rms_db'] < -50:
        print("    ⚠ RMS very low (< -50 dBFS) — mic may be muted, wrong device, or gain too low")
    elif stats['rms_db'] < -30:
        print("    ⚠ RMS low (-30 to -50 dBFS) — speech may be too quiet for reliable transcription")
    elif stats['rms_db'] < -12:
        print("    ✓ RMS in healthy speech range (-12 to -30 dBFS)")
    else:
        print("    ⚠ RMS high (> -12 dBFS) — risk of clipping")

    if stats['clipping_percent'] > 0.1:
        print(f"    ⚠ CLIPPING DETECTED ({stats['clipping_percent']:.2f}%) — reduce input gain")
    elif stats['clipping_percent'] > 0:
        print(f"    ⚠ Minor clipping ({stats['clipping_percent']:.2f}%) — consider lowering gain")

    if stats['zero_percent'] > 90:
        print(f"    ⚠ {stats['zero_percent']:.1f}% zero samples — likely silence or dropped audio")
    elif stats['zero_percent'] > 50:
        print(f"    ⚠ {stats['zero_percent']:.1f}% zero samples — very quiet or gated audio")

    if stats['crest_factor'] > 20:
        print(f"    ⚠ High crest factor ({stats['crest_factor']:.1f}) — impulsive noise or clipping")
    elif stats['crest_factor'] < 3:
        print(f"    ⚠ Low crest factor ({stats['crest_factor']:.1f}) — compressed/limited or noise floor")


def record_test_audio(duration: float, sample_rate: int, channels: int, device: int | None, output_path: str):
    """Record audio using exact same logic as record_audio() but preserve the file."""
    print("=" * 70)
    print(f"RECORDING {duration}s TEST AUDIO")
    print("=" * 70)
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Channels:    {channels}")
    print(f"  Device:      {device if device is not None else 'default'}")
    print(f"  Output:      {output_path}")
    print()

    # Exact same call as record_audio()
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=channels,
        dtype="int16",
        device=device
    )
    print("  Recording... (speak now)")
    sd.wait()
    print("  Done recording.")

    # Compute stats BEFORE writing to file
    stats = compute_signal_stats(audio, sample_rate)
    print_signal_stats(stats)

    # Write WAV file (same logic as record_audio)
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())

    print(f"\n  Saved to: {output_path}")
    print(f"  Play with: aplay {output_path}")
    print(f"  Inspect with: sox {output_path} -n stat")

    return audio, stats


def test_native_rate(device_index: int, duration: float, channels: int, output_prefix: str):
    """Test recording at device's native sample rate vs forced 16000 Hz."""
    devices = sd.query_devices()
    dev = devices[device_index]
    native_rate = int(dev['default_samplerate'])

    print("\n" + "=" * 70)
    print(f"SAMPLE RATE COMPARISON (Device [{device_index}] {dev['name']})")
    print("=" * 70)
    print(f"  Native sample rate: {native_rate} Hz")
    print(f"  Forced sample rate: 16000 Hz")

    if native_rate == 16000:
        print("  → Native rate matches forced rate; no resampling needed")
        return

    print(f"\n  Testing at native rate ({native_rate} Hz)...")
    audio_native, stats_native = record_test_audio(
        duration, native_rate, channels, device_index,
        f"{output_prefix}_native_{native_rate}hz.wav"
    )

    print(f"\n  Testing at forced 16000 Hz...")
    audio_forced, stats_forced = record_test_audio(
        duration, 16000, channels, device_index,
        f"{output_prefix}_forced_16000hz.wav"
    )

    print("\n  COMPARISON:")
    print(f"    Native RMS:  {stats_native['rms_db']:.1f} dBFS")
    print(f"    Forced RMS:  {stats_forced['rms_db']:.1f} dBFS")
    print(f"    Native peak: {stats_native['peak_db']:.1f} dBFS")
    print(f"    Forced peak: {stats_forced['peak_db']:.1f} dBFS")
    print(f"    Native zero%:  {stats_native['zero_percent']:.1f}%")
    print(f"    Forced zero%:  {stats_forced['zero_percent']:.1f}%")

    rms_diff = stats_forced['rms_db'] - stats_native['rms_db']
    if abs(rms_diff) > 3:
        print(f"    ⚠ RMS difference > 3 dB ({rms_diff:+.1f} dB) — resampling may be degrading signal")
    else:
        print(f"    ✓ RMS difference < 3 dB ({rms_diff:+.1f} dB) — resampling likely OK")


def test_channel_count(device_index: int, duration: float, output_prefix: str):
    """Test recording with different channel counts to detect downmix issues."""
    devices = sd.query_devices()
    dev = devices[device_index]
    max_channels = dev['max_input_channels']

    print("\n" + "=" * 70)
    print(f"CHANNEL COUNT TEST (Device [{device_index}] {dev['name']})")
    print("=" * 70)
    print(f"  Max input channels: {max_channels}")

    if max_channels == 1:
        print("  → Device is mono-only; no downmix possible")
        return

    # Test mono (1 channel)
    print(f"\n  Testing mono (1 channel)...")
    audio_mono, stats_mono = record_test_audio(
        duration, 16000, 1, device_index,
        f"{output_prefix}_mono.wav"
    )

    # Test stereo (2 channels) if supported
    if max_channels >= 2:
        print(f"\n  Testing stereo (2 channels)...")
        audio_stereo, stats_stereo = record_test_audio(
            duration, 16000, 2, device_index,
            f"{output_prefix}_stereo.wav"
        )

        print("\n  COMPARISON:")
        print(f"    Mono RMS:   {stats_mono['rms_db']:.1f} dBFS")
        print(f"    Stereo RMS: {stats_stereo['rms_db']:.1f} dBFS")
        print(f"    Mono zero%:  {stats_mono['zero_percent']:.1f}%")
        print(f"    Stereo zero%: {stats_stereo['zero_percent']:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Microphone diagnostic for hypervoice-agent")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds (default: 5)")
    parser.add_argument("--output", type=str, default="/tmp/mic_diagnostic.wav", help="Output WAV path (default: /tmp/mic_diagnostic.wav)")
    parser.add_argument("--device", type=int, default=None, help="Specific device index to test (default: system default)")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate to test (default: 16000)")
    parser.add_argument("--channels", type=int, default=1, help="Channel count to test (default: 1)")
    parser.add_argument("--test-native-rate", action="store_true", help="Compare native vs forced sample rate")
    parser.add_argument("--test-channels", action="store_true", help="Test different channel counts")
    args = parser.parse_args()

    # List all devices
    input_devices = list_devices()

    # Determine which device to test
    if args.device is not None:
        device_index = args.device
        if device_index >= len(sd.query_devices()):
            print(f"ERROR: Device index {device_index} out of range")
            sys.exit(1)
        dev = sd.query_devices()[device_index]
        if dev['max_input_channels'] == 0:
            print(f"ERROR: Device {device_index} has no input channels")
            sys.exit(1)
    else:
        default_device = sd.default.device
        if isinstance(default_device, (list, tuple)):
            device_index = default_device[0]
        else:
            device_index = default_device
        print(f"\nUsing default device index: {device_index}")

    # Run main recording test
    audio, stats = record_test_audio(
        args.duration, args.sample_rate, args.channels, device_index, args.output
    )

    # Optional: test native rate comparison
    if args.test_native_rate:
        test_native_rate(device_index, args.duration, args.channels, args.output.replace('.wav', ''))

    # Optional: test channel count
    if args.test_channels:
        test_channel_count(device_index, args.duration, args.output.replace('.wav', ''))

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 70)
    print(f"Test file saved to: {args.output}")
    print("Next steps:")
    print("  1. Play the file: aplay " + args.output)
    print("  2. Check if audio sounds clear and at good level")
    print("  3. Share the printed statistics for analysis")


if __name__ == "__main__":
    main()