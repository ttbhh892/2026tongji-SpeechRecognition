"""Chinese Whisper inference shared by HTTP uploads and WebSocket segments."""
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

cache = Path.home() / ".cache/whisper"
default_model = next((cache / name for name in ("small.pt", "base.pt", "tiny.pt")
                      if (cache / name).is_file()), cache / "small.pt")
checkpoint = Path(os.environ.get("EMOROUTE_WHISPER", default_model)).expanduser()
_model_lock = Lock()


def available() -> bool:
    return checkpoint.is_file() and find_spec("whisper") is not None


@lru_cache(maxsize=1)
def recognizer():
    import whisper
    return whisper.load_model(str(checkpoint))


def transcribe(path: Path) -> str:
    import numpy as np
    from backend.algorithms.predict_emotion import load_audio

    samples = load_audio(path)
    if np.max(np.abs(samples)) < 0.003:
        return ""
    # Whisper shares decoder state. Serialize model loading and inference across workers.
    with _model_lock:
        model = recognizer()
        result = model.transcribe(
            samples, language="zh", fp16=model.device.type == "cuda",
            temperature=0, beam_size=3,
        )
    return result["text"].strip()
