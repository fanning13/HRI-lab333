"""Move videos for the task card and the program cards.

The files in ``move videos`` stay as they are. Task 1 joins its sequence
into one clip and plays that clip with the task's music.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import cv2


MOVE_DIR = Path(__file__).resolve().parent / "move videos"


def clip_path(key: str) -> Path:
    """The white-background clip for one move."""
    return MOVE_DIR / f"{key}.mp4"
MOVE_SECONDS = {
    "head_tilt_roll": 1.88,
    "grid_snap": 1.88,
    "jackson_square": 5.04,
    "pendulum_swing": 1.88,
    "side_peekaboo": 5.04,
}


def place_on_timeline(keys: tuple[str, ...], durations: dict[str, float], elapsed: float) -> tuple[str, float]:
    """Which move is on screen at ``elapsed`` seconds, and the time inside that move."""
    if not keys:
        return "", 0.0
    total = 0.0
    for key in keys:
        total += durations.get(key, 0.0)
    if total <= 0:
        return keys[0], 0.0
    if elapsed >= total:
        last = keys[-1]
        return last, max(0.0, durations.get(last, 0.0) - 0.04)
    cursor = 0.0
    for key in keys:
        dur = durations.get(key, 0.0)
        if elapsed < cursor + dur:
            return key, max(0.0, elapsed - cursor)
        cursor += dur
    return keys[-1], 0.0


def _ffmpeg() -> str | None:
    for candidate in ("ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        found = shutil.which(candidate) if "/" not in candidate else candidate
        if found and Path(found).is_file():
            return found
    return None


def merged_sequence(keys: tuple[str, ...]) -> Path | None:
    """Join the move videos into one file, in the background. The originals are not changed."""
    if not keys:
        return None
    folder = Path(tempfile.gettempdir()) / "disco-moo-video"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "task1.mp4"
    stamp = folder / "task1.txt"
    label = "\n".join(keys)
    if dest.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == label and dest.stat().st_size > 0:
        return dest
    with _MERGE_LOCK:
        thread = _MERGE_THREAD["worker"]
        if thread is not None and thread.is_alive():
            return None
        worker = threading.Thread(target=_build_sequence, args=(keys, dest, stamp, label), name="disco-film", daemon=True)
        _MERGE_THREAD["worker"] = worker
        worker.start()
    return None


_MERGE_LOCK = threading.Lock()
_MERGE_THREAD: dict[str, threading.Thread | None] = {"worker": None}


def _build_sequence(keys: tuple[str, ...], dest: Path, stamp: Path, label: str) -> None:
    ffmpeg = _ffmpeg()
    if ffmpeg is None:
        return
    lines = []
    for key in keys:
        path = clip_path(key)
        if not path.is_file():
            return
        quoted = str(path).replace("'", "'\\''")
        lines.append(f"file '{quoted}'")
    playlist = dest.with_suffix(".txt")
    playlist.write_text("\n".join(lines) + "\n", encoding="utf-8")
    partial = dest.with_suffix(".part.mp4")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(playlist), "-c", "copy", str(partial)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return
    if not partial.is_file() or partial.stat().st_size == 0:
        return
    partial.replace(dest)
    stamp.write_text(label, encoding="utf-8")


class MoveFilm:
    """Looping card videos, plus one joined clip for the Task 1 dance."""

    def __init__(self) -> None:
        self._loops: dict[str, cv2.VideoCapture] = {}
        self._latest: dict[str, object] = {}
        self._holds: dict[str, cv2.VideoCapture] = {}
        self._hold_pos: dict[str, float] = {}
        self._sequence = None
        self._sequence_keys: tuple[str, ...] = ()
        self._sequence_pos = 0.0
        self._sequence_frame = None

    def close(self) -> None:
        for capture in self._loops.values():
            capture.release()
        self._loops.clear()
        for capture in self._holds.values():
            capture.release()
        self._holds.clear()
        if self._sequence is not None:
            self._sequence.release()
            self._sequence = None

    def loop_frame(self, key: str):
        """Next frame of one move, looping. Shared by every card of that move."""
        path = clip_path(key)
        if not path.is_file():
            return self._latest.get(key)
        capture = self._loops.get(key)
        if capture is None:
            capture = cv2.VideoCapture(str(path))
            self._loops[key] = capture
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if ok:
            self._latest[key] = frame
        return self._latest.get(key)

    def sequence_frame(self, keys: tuple[str, ...], elapsed: float, playing: bool):
        """Frame of the joined dance at the music playhead."""
        if not keys:
            return None
        path = merged_sequence(keys)
        if path is None:
            return self._timeline_frame(keys, elapsed)
        if self._sequence is None or self._sequence_keys != keys:
            if self._sequence is not None:
                self._sequence.release()
            self._sequence = cv2.VideoCapture(str(path))
            self._sequence_keys = keys
            self._sequence_pos = -1.0
        capture = self._sequence
        if capture is None or not capture.isOpened():
            return self._timeline_frame(keys, elapsed)
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if self._sequence_pos < 0 or abs(self._sequence_pos - elapsed) > 0.45 or not playing:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, elapsed) * 1000.0)
            self._sequence_pos = elapsed
        if not playing:
            if self._sequence_frame is not None and abs(self._sequence_pos - elapsed) < 0.2:
                return self._sequence_frame
        ok, frame = capture.read()
        if not ok:
            return self._sequence_frame if self._sequence_frame is not None else self._timeline_frame(keys, elapsed)
        self._sequence_frame = frame
        self._sequence_pos += 1.0 / fps
        return frame

    def _timeline_frame(self, keys: tuple[str, ...], elapsed: float):
        key, local = place_on_timeline(keys, MOVE_SECONDS, elapsed)
        if not key:
            return None
        path = clip_path(key)
        if not path.is_file():
            return None
        capture = self._holds.get(key)
        if capture is None:
            capture = cv2.VideoCapture(str(path))
            self._holds[key] = capture
            self._hold_pos[key] = -1.0
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if abs(self._hold_pos.get(key, -1.0) - local) > 0.45:
            capture.set(cv2.CAP_PROP_POS_MSEC, max(0.0, local) * 1000.0)
        ok, frame = capture.read()
        if not ok:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = capture.read()
        if ok:
            self._hold_pos[key] = local + 1.0 / fps
            return frame
        return None


move_film = MoveFilm()
