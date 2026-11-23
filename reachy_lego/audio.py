"""Play a laptop clip next to a dance, when the file is present.

Clips live in ``reachy_lego/audio/``. Missing files are skipped so a
demo can run with motion only. The scanner does not download music.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


AUDIO_DIR = Path(__file__).resolve().parent / "audio"
CLIP_NAMES = {
    "opening": ("opening.wav", "opening.m4a", "opening.mp3"),
    "intro": ("intro.wav", "intro.m4a", "intro.mp3"),
    "reward": ("reward.wav", "reward.m4a", "reward.mp3"),
    "final": ("final.wav", "final.m4a", "final.mp3"),
}


def clip_path(name: str) -> Path | None:
    """Return the first existing file for ``name``, or None."""
    for filename in CLIP_NAMES.get(name, ()):
        path = AUDIO_DIR / filename
        if path.is_file():
            return path
    return None


def play_clip(name: str) -> None:
    """Start ``name`` on the laptop and return immediately."""
    path = clip_path(name)
    if path is None:
        return
    if sys.platform == "darwin" and shutil.which("afplay"):
        subprocess.Popen(
            ["afplay", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    if shutil.which("ffplay"):
        subprocess.Popen(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
