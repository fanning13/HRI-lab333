"""Play each task's song on the Reachy Mini speaker.

The files in ``reachy_lego/music`` stay as they are. Each task plays one
section of its track. Voice clips in ``reachy_lego/audio/`` still play on
the laptop. The scanner does not download music.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path


AUDIO_DIR = Path(__file__).resolve().parent / "audio"
MUSIC_DIR = Path(__file__).resolve().parent / "music"

# Start and length, in seconds, cut from each file. The files themselves are not edited.
# Task 0 is 1:17–1:47, Task 1 is 1:05–1:20, Task 2 is 0:30–1:00.
TRACK_SPAN = {
    "task0": (77.0, 30.0),
    "task1": (65.0, 15.0),
    "task2": (30.0, 30.0),
}
CLIP_SECONDS = 30.0
TASK_TRACKS = {
    "task0": ("Bee Gees - Stayin' Alive - KidCutUp Club Edit.mp3", TRACK_SPAN["task0"][1]),
    "task1": ("Chaka Khan - I'm Every Woman - Party Pupils Remix.mp3", TRACK_SPAN["task1"][1]),
    "task2": ("Lipps, Inc. - Funkytown - Carlos Fas & Vicente Fas 2020 Remix (Short Edit).mp3", TRACK_SPAN["task2"][1]),
}
TRACK_LABELS = {
    "task0": ("Stayin' Alive", "Bee Gees"),
    "task1": ("I'm Every Woman", "Chaka Khan"),
    "task2": ("Funkytown", "Lipps, Inc."),
}
_PLAYER: subprocess.Popen | None = None
_PLAY_ON_ROBOT = None
_STOP_ON_ROBOT = None
_SET_VOLUME = None
_GET_VOLUME = None
_SAVED_VOLUME = 70
_MUTED = False
_GENERATION = 0
_LOCK = threading.Lock()
_PLAY_LOCK = threading.Lock()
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


def task_track(part_key: str) -> tuple[Path | None, float | None]:
    """Return the task's music file and optional duration cap, or (None, cap) if it is missing."""
    filename, limit = TASK_TRACKS.get(part_key, ("", None))
    if not filename:
        return None, None
    path = MUSIC_DIR / filename
    if path.is_file():
        return path, limit
    return None, limit


def missing_music_message(part_key: str) -> str:
    """A short sentence when this task's track is not in the music folder."""
    filename, _limit = TASK_TRACKS.get(part_key, ("", None))
    if not filename:
        return ""
    path, _limit = task_track(part_key)
    if path is not None:
        return ""
    return f"Music file missing: {filename}"


@dataclass(frozen=True)
class Playback:
    """What the music player draws. ``elapsed`` is already capped at ``duration``."""

    part_key: str = ""
    title: str = ""
    artist: str = ""
    elapsed: float = 0.0
    duration: float = CLIP_SECONDS
    note: str = ""
    active: bool = False
    paused: bool = False
    muted: bool = False


@dataclass
class _Playhead:
    generation: int = 0
    part_key: str = ""
    title: str = ""
    artist: str = ""
    duration: float = CLIP_SECONDS
    started: float | None = None
    offset: float = 0.0
    note: str = ""
    active: bool = False
    paused: bool = False


_HEAD = _Playhead()


def track_label(part_key: str) -> tuple[str, str]:
    """Title and artist for the on-screen player."""
    return TRACK_LABELS.get(part_key, ("", ""))


def bind_speaker(play, stop) -> None:
    """Send task music to these callables. ``None`` uses the laptop."""
    global _PLAY_ON_ROBOT, _STOP_ON_ROBOT
    _PLAY_ON_ROBOT = play
    _STOP_ON_ROBOT = stop


def bind_volume(set_volume, get_volume) -> None:
    """Mute uses the robot volume. Neither call plays a test sound."""
    global _SET_VOLUME, _GET_VOLUME
    _SET_VOLUME = set_volume
    _GET_VOLUME = get_volume


def bind_speaker_from_motion(motion) -> None:
    """Use the connected Reachy Mini speaker when this motion object has one."""
    mini = getattr(motion, "_mini", None)
    media = getattr(mini, "media", None) if mini is not None else None
    audio = getattr(media, "audio", None) if media is not None else None
    if media is None or not hasattr(media, "play_sound"):
        bind_speaker(None, None)
        bind_volume(None, None)
        return

    def play(path: str) -> None:
        if not getattr(audio, "daemon_url", ""):
            raise RuntimeError("Reachy speaker is not connected.")
        media.play_sound(str(path))

    def stop() -> None:
        stopper = getattr(media, "stop_playing", None)
        if stopper is not None:
            stopper()

    client = getattr(mini, "client", None)
    daemon = getattr(audio, "daemon_url", "") or ""

    def set_volume(level: int) -> None:
        from reachy_mini.io.protocol import SetVolumeCmd

        if client is None:
            raise RuntimeError("Reachy speaker is not connected.")
        client.send_command(SetVolumeCmd(volume=max(0, min(100, int(level)))))

    def get_volume() -> int:
        import requests

        if not daemon:
            raise RuntimeError("Reachy speaker is not connected.")
        response = requests.get(f"{daemon.rstrip('/')}/api/volume/current", timeout=3)
        response.raise_for_status()
        return int(response.json()["volume"])

    bind_speaker(play, stop)
    bind_volume(set_volume, get_volume)


def playback() -> Playback:
    """Current player state, safe to read from the window thread."""
    with _LOCK:
        head = _HEAD
        if head.paused:
            elapsed = head.offset
        elif head.started is not None:
            elapsed = min(head.duration, max(0.0, time.monotonic() - head.started))
        else:
            elapsed = head.offset
        return Playback(
            head.part_key,
            head.title,
            head.artist,
            elapsed,
            head.duration,
            head.note,
            head.active,
            head.paused,
            _MUTED,
        )


def tick_music() -> None:
    """Stop the speaker when this task's section is over. The bar stays full."""
    with _LOCK:
        head = _HEAD
        generation = head.generation
        due = head.active and head.started is not None and time.monotonic() - head.started >= head.duration
    if not due:
        return
    _halt_output()
    with _LOCK:
        if _HEAD.generation == generation:
            _HEAD.active = False


def _halt_output() -> None:
    global _PLAYER
    player = _PLAYER
    _PLAYER = None
    if player is not None and player.poll() is None:
        player.terminate()
    stopper = _STOP_ON_ROBOT
    if stopper is not None:
        try:
            stopper()
        except Exception:
            pass


def _ffmpeg() -> str | None:
    for candidate in ("ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        found = shutil.which(candidate) if "/" not in candidate else candidate
        if found and Path(found).is_file():
            return found
    return None


def _minute_clip(part_key: str, source: Path) -> Path:
    """Return this task's section. The file in ``music/`` is not changed."""
    ffmpeg = _ffmpeg()
    start, duration = TRACK_SPAN.get(part_key, (0.0, CLIP_SECONDS))
    if ffmpeg is None:
        return source
    folder = Path(tempfile.gettempdir()) / "disco-moo-music"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{part_key}-{int(start)}-{int(duration)}.mp3"
    if dest.is_file() and dest.stat().st_mtime >= source.stat().st_mtime and dest.stat().st_size > 0:
        return dest
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(source),
                "-ss",
                f"{start:.2f}",
                "-t",
                f"{duration:.2f}",
                "-vn",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(dest),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return source
    if not dest.is_file() or dest.stat().st_size == 0:
        return source
    return dest


def _slice_clip(part_key: str, source: Path, start: float, length: float) -> Path:
    """Return the rest of an already cut section after Pause."""
    ffmpeg = _ffmpeg()
    if ffmpeg is None or start <= 0.25:
        return source
    folder = Path(tempfile.gettempdir()) / "disco-moo-music"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{part_key}-from-{int(start)}.mp3"
    try:
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                f"{start:.2f}",
                "-t",
                f"{max(1.0, length):.2f}",
                "-i",
                str(source),
                "-vn",
                "-c:a",
                "copy",
                str(dest),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return source
    if not dest.is_file() or dest.stat().st_size == 0:
        return source
    return dest


def _play_local(path: Path, limit: float) -> None:
    global _PLAYER
    with _LOCK:
        audible = not _MUTED
    command: list[str] | None = None
    if sys.platform == "darwin" and shutil.which("afplay"):
        command = ["afplay", "-v", "1" if audible else "0", "-t", str(max(1, int(limit))), str(path)]
    elif shutil.which("ffplay"):
        command = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-t", str(max(1, int(limit))), str(path)]
        if not audible:
            command[1:1] = ["-volume", "0"]
    if command is None:
        raise RuntimeError("This computer has no afplay or ffplay.")
    _PLAYER = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _restore_volume() -> None:
    global _MUTED
    setter = _SET_VOLUME
    was_muted = _MUTED
    if setter is not None and was_muted:
        level = _SAVED_VOLUME if _SAVED_VOLUME > 0 else 70
        try:
            setter(level)
        except Exception:
            pass
    with _LOCK:
        _MUTED = False


def stop_task_music() -> None:
    """Stop the track, clear the player, and put the robot volume back."""
    global _GENERATION
    with _LOCK:
        _GENERATION += 1
        _HEAD.generation = _GENERATION
        _HEAD.active = False
        _HEAD.paused = False
        _HEAD.started = None
        _HEAD.offset = 0.0
        _HEAD.note = ""
    _halt_output()
    _restore_volume()


def _begin(part_key: str, offset: float) -> str:
    """Start this task at ``offset`` seconds. The original file is not changed."""
    global _GENERATION
    path, limit = task_track(part_key)
    title, artist = track_label(part_key)
    duration = float(limit or CLIP_SECONDS)
    offset = max(0.0, min(float(offset), duration))
    with _LOCK:
        _GENERATION += 1
        generation = _GENERATION
        _HEAD.generation = generation
        _HEAD.part_key = part_key
        _HEAD.title = title or "Music"
        _HEAD.artist = artist
        _HEAD.duration = duration
        _HEAD.offset = offset
        _HEAD.started = None
        _HEAD.active = False
        _HEAD.paused = False
        _HEAD.note = "Starting on Reachy…" if path is not None else missing_music_message(part_key)
    _halt_output()
    if path is None:
        return missing_music_message(part_key)

    def worker() -> None:
        try:
            section = _minute_clip(part_key, path)
            if offset > 0.25:
                clip = _slice_clip(part_key, section, offset, duration - offset)
            else:
                clip = section
        except Exception as exc:
            with _LOCK:
                if _HEAD.generation == generation:
                    _HEAD.note = f"Could not play on Reachy: {exc}"
                    _HEAD.active = False
            return
        with _PLAY_LOCK:
            with _LOCK:
                if _GENERATION != generation:
                    return
            try:
                speaker = _PLAY_ON_ROBOT
                if speaker is not None:
                    speaker(str(clip))
                else:
                    _play_local(clip, max(1.0, duration - offset))
            except Exception as exc:
                with _LOCK:
                    if _HEAD.generation == generation:
                        _HEAD.note = f"Could not play on Reachy: {exc}"
                        _HEAD.active = False
                return
            with _LOCK:
                current = _HEAD.generation == generation
                if current:
                    _HEAD.started = time.monotonic() - offset
                    _HEAD.offset = offset
                    _HEAD.active = True
                    _HEAD.paused = False
                    _HEAD.note = ""
            if not current:
                _halt_output()

    threading.Thread(target=worker, name="disco-music", daemon=True).start()
    return ""


def play_task_music(part_key: str) -> str:
    """Play this task's section from the start on the Reachy speaker."""
    return _begin(part_key, 0.0)


def pause_task_music() -> None:
    """Stop the speaker and hold the playhead where it is."""
    global _GENERATION
    with _LOCK:
        if not _HEAD.part_key:
            return
        if _HEAD.paused and not _HEAD.active:
            return
        if _HEAD.started is not None:
            elapsed = min(_HEAD.duration, max(0.0, time.monotonic() - _HEAD.started))
        else:
            elapsed = _HEAD.offset
        _GENERATION += 1
        _HEAD.generation = _GENERATION
        _HEAD.active = False
        _HEAD.paused = True
        _HEAD.offset = elapsed
        _HEAD.started = None
        if _HEAD.note.startswith("Starting"):
            _HEAD.note = ""
    _halt_output()


def resume_task_music() -> str:
    """Continue the held track from the playhead."""
    with _LOCK:
        part = _HEAD.part_key
        offset = _HEAD.offset
        duration = _HEAD.duration
    if not part:
        return ""
    if offset >= duration - 0.4:
        return _begin(part, 0.0)
    return _begin(part, offset)


def toggle_playback() -> None:
    """Pause while the song is going. Play continues it, or starts it from the beginning."""
    state = playback()
    if state.active:
        pause_task_music()
        return
    if state.paused and state.elapsed < state.duration - 0.4:
        resume_task_music()
        return
    if state.part_key:
        play_task_music(state.part_key)


def replay_task_music() -> str:
    """Start the current task's section over."""
    part = playback().part_key or "task0"
    return play_task_music(part)


def toggle_silence() -> bool:
    """Mute or restore the Reachy speaker. The playhead keeps moving."""
    global _MUTED, _SAVED_VOLUME
    with _LOCK:
        muted = not _MUTED
    if muted and _GET_VOLUME is not None:
        try:
            current = int(_GET_VOLUME())
            if current > 0:
                _SAVED_VOLUME = current
        except Exception:
            pass
    setter = _SET_VOLUME
    if setter is not None:
        try:
            setter(0 if muted else (_SAVED_VOLUME if _SAVED_VOLUME > 0 else 70))
        except Exception as exc:
            with _LOCK:
                _HEAD.note = f"Could not silence Reachy: {exc}"
            return _MUTED
    elif muted:
        _halt_output()
    with _LOCK:
        _MUTED = muted
    return muted


def control_player(action: str) -> None:
    """Apply one player button: mute, play, or replay."""
    if action == "mute":
        toggle_silence()
    elif action == "play":
        toggle_playback()
    elif action == "replay":
        replay_task_music()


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
