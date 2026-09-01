import subprocess
import tempfile
import os


def speak(text: str, model_path: str, piper_cli: str = "piper") -> None:
    """Synthesize text to speech and play it."""
    model_path = os.path.expanduser(model_path)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()

    proc = subprocess.run(
        ["bash", "-c", f'echo {text!r} | {piper_cli} --model {model_path} --output_file {tmp.name}'],
        capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"piper failed: {proc.stderr}")

    # Play the WAV — try pw-play (PipeWire), fall back to aplay (ALSA)
    for player in (["pw-play", tmp.name], ["aplay", tmp.name]):
        try:
            subprocess.run(player, check=True, capture_output=True)
            break
        except FileNotFoundError:
            continue
    else:
        raise RuntimeError("No audio player found (tried pw-play, aplay)")

    os.unlink(tmp.name)
