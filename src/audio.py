"""Phase 7 -- offline text-to-speech (pyttsx3 / SAPI5 / espeak). No network access is ever attempted."""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def _engine():
    import pyttsx3
    eng = pyttsx3.init()
    eng.setProperty("rate", 150)
    return eng


def available() -> bool:
    """True if a local TTS engine can be created."""
    try:
        _engine()
        return True
    except Exception as e:  # pragma: no cover - platform dependent
        log.warning("TTS unavailable: %s", e)
        return False


def speak(text: str) -> None:
    """Read ``text`` aloud on the local audio device (blocking)."""
    eng = _engine()
    eng.say(text)
    eng.runAndWait()


def save_wav(text: str, path: str | Path) -> Path:
    """Render ``text`` to a WAV file (for the web UI's <audio> player). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    eng = _engine()
    eng.save_to_file(text, str(path))
    eng.runAndWait()
    return path


if __name__ == "__main__":
    import sys
    t = " ".join(sys.argv[1:]) or "Braille recognition test."
    print(save_wav(t, "outputs/tts_test.wav"))
