"""Tkinter window for the LEGO action scanner."""

from __future__ import annotations

import base64
import queue
import threading
from pathlib import Path

try:
    import tkinter as tk
except ModuleNotFoundError:
    tk = None

import cv2
import numpy as np

from reachy_lego.block_library import BY_KEY, MOVES, BlockAction, marker_ids_for
from reachy_lego.previews import PreviewPlayer
from reachy_lego.frames import fit_frame
from reachy_lego.game import TASK2_TARGET, Session
from reachy_lego.runner import (
    AppState,
    RunUpdate,
    run_demo,
    run_finale,
    run_frame,
    run_intro,
    scan_allowed,
)


BG = "#f6efe4"
INK = "#241c16"
MUTED = "#786858"
PANEL = "#fffcf7"
STATE_COLOR = {
    AppState.READY: "#0f6e56",
    AppState.SCANNING: "#1d4e89",
    AppState.SHOWING_SEQUENCE: "#1d4e89",
    AppState.RUNNING: "#a15c07",
    AppState.CELEBRATING: "#6d28d9",
    AppState.ERROR: "#9b1c1c",
}


class FrozenFrame:
    """A captured frame the window should animate before showing results."""

    def __init__(self, frame):
        self.frame = frame


class WorkerFinished:
    """The scan thread has exited. The button may be enabled again."""


def bgr_photo(master, bgr):
    """Tk image from a BGR array.

    Tk 8.5 accepts raw PPM bytes. Tk 8.6 accepts base64 PPM, and PNG if
    the build includes it.
    """
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    height, width = rgb.shape[:2]
    ppm = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb.tobytes()
    last_error = None
    for payload in (ppm, base64.b64encode(ppm)):
        try:
            return tk.PhotoImage(master=master, data=payload)
        except tk.TclError as exc:
            last_error = exc
    ok, encoded = cv2.imencode(".png", bgr)
    if ok:
        try:
            return tk.PhotoImage(master=master, data=base64.b64encode(encoded.tobytes()))
        except tk.TclError as exc:
            last_error = exc
    raise RuntimeError(f"Could not prepare the preview image: {last_error}")


class LegoApp(tk.Tk if tk is not None else object):
    """Ready, scan, sequence, run, celebrate, or error."""

    def __init__(self, source, motion, dry_run: bool, camera_ready: bool, startup_message: str = ""):
        super().__init__()
        self.title("Disco Moo")
        self.configure(bg=BG)
        self.source = source
        self.motion = motion
        self.session = Session()
        self._marks: tuple[str, ...] = ()
        self._hide_names = False
        self.dry_run = dry_run
        self.camera_ready = camera_ready
        self.state = AppState.ERROR if startup_message and not camera_ready else AppState.READY
        self._queue: queue.Queue = queue.Queue()
        self._worker_running = False
        self._closed = False
        self._animation_done = threading.Event()
        self._photo = None
        self.state_log: list[AppState] = [self.state]

        self._build(startup_message)
        self._apply_chrome()
        first = source.latest()
        if first is not None:
            self._show_bgr(first)
        self.after(40, self._poll)
        self.after(90, self._preview_tick)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Key>", self._on_key)

    def _build(self, startup_message: str) -> None:
        header = tk.Frame(self, bg=BG)
        header.pack(fill="x", padx=16, pady=(14, 4))
        tk.Label(
            header, text="Disco Moo", bg=BG, fg=INK, font=("Helvetica", 22, "bold"),
        ).pack(side="left")
        self.mode_label = tk.Label(header, bg=BG, fg=MUTED, font=("Helvetica", 13))
        self.mode_label.pack(side="right")

        self.status_label = tk.Label(self, bg=BG, fg=INK, font=("Helvetica", 13, "bold"), anchor="w")
        self.status_label.pack(fill="x", padx=16)

        self.message_var = tk.StringVar(value=startup_message or self.session.screen())
        self.message_label = tk.Label(
            self, textvariable=self.message_var, bg=BG, fg=INK,
            font=("Helvetica", 14), anchor="w", justify="left", wraplength=720,
        )
        self.message_label.pack(fill="x", padx=16, pady=(4, 8))

        self.image_frame = tk.Frame(self, width=720, height=420, bg="#171717")
        self.image_frame.pack(padx=16)
        self.image_frame.pack_propagate(False)
        self.image_label = tk.Label(
            self.image_frame,
            bg="#171717",
            fg="#f3f1ec",
            text="Camera preview will appear here.\nMarker detection runs only when you press Scan.",
            font=("Helvetica", 13),
        )
        self.image_label.pack(expand=True, fill="both")

        tk.Label(
            self,
            text="Green outlines are detected ArUco markers, not the whole LEGO block.",
            bg=BG, fg=MUTED, font=("Helvetica", 11), anchor="w",
        ).pack(fill="x", padx=16, pady=(6, 4))

        tk.Label(self, text="Sequence", bg=BG, fg=INK, font=("Helvetica", 13, "bold"), anchor="w").pack(
            fill="x", padx=16,
        )
        self.program = tk.Text(
            self, height=10, width=72, bg=PANEL, fg=INK, relief="flat",
            font=("Menlo", 13), padx=10, pady=8, wrap="word",
        )
        self.program.pack(fill="x", padx=16, pady=(2, 6))
        self.program.tag_configure("current", background="#f3dfb0")
        self.program.configure(state="disabled")
        self._write_program(())

        self.recorded_var = tk.StringVar(value="Dry run records action keys here." if self.dry_run else "")
        tk.Label(
            self, textvariable=self.recorded_var, bg=BG, fg=MUTED,
            font=("Helvetica", 12), anchor="w", justify="left", wraplength=720,
        ).pack(fill="x", padx=16)

        self.scan_button = tk.Button(
            self, text="Scan", command=self._on_scan,
            font=("Avenir Next", 16, "bold"), padx=36, pady=10,
            bg="#241c16", fg="#f6efe4",
            activebackground="#3a2e24", activeforeground="#f6efe4",
            relief="flat", borderwidth=0, highlightthickness=0,
        )
        self.scan_button.pack(pady=(8, 16))

    def _close(self) -> None:
        self._closed = True
        self._animation_done.set()
        try:
            self.source.stop()
        except Exception:
            pass
        self.destroy()

    def _set_state(self, state: AppState) -> None:
        self.state = state
        self.state_log.append(state)
        self._apply_chrome()

    def _apply_chrome(self) -> None:
        color = STATE_COLOR[self.state]
        self.status_label.configure(text=self.state.value, fg=color)
        if not self.camera_ready:
            mode = "Camera unavailable"
        elif self.dry_run:
            mode = "Dry run · " + self.session.summary()
        else:
            mode = self.session.summary()
        self.mode_label.configure(text=mode)
        allowed = scan_allowed(self.state, self.camera_ready) and not self._worker_running
        self.scan_button.configure(state="normal" if allowed else "disabled")

    def _set_message(self, text: str, state: AppState | None = None) -> None:
        self.message_var.set(text)
        if "complete!" in text or text.startswith("You did it"):
            self.message_label.configure(font=("Helvetica", 22, "bold"), fg=STATE_COLOR[AppState.CELEBRATING])
        elif state == AppState.ERROR:
            self.message_label.configure(font=("Helvetica", 14), fg=STATE_COLOR[AppState.ERROR])
        else:
            self.message_label.configure(font=("Helvetica", 14), fg=INK)

    def _show_bgr(self, frame) -> None:
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        shown = fit_frame(frame)
        self._photo = bgr_photo(self, shown)
        self.image_label.configure(image=self._photo, text="")
        self.image_label.image = self._photo

    def _write_program(
        self,
        steps: tuple[BlockAction, ...] | list[BlockAction],
        current: int | None = None,
        marks: tuple[str, ...] = (),
        hide_names: bool = False,
    ) -> None:
        self.program.configure(state="normal")
        self.program.delete("1.0", "end")
        if not steps:
            self.program.insert("end", "The scanned sequence will appear here, top block first.")
        for index, step in enumerate(steps):
            start = self.program.index("end-1c")
            if hide_names:
                self.program.insert("end", f"Step {index + 1}\n\n")
            else:
                mark = _mark_word(marks, index)
                suffix = f"    {mark}" if mark else ""
                self.program.insert("end", f"{index + 1}. {step.label}{suffix}\n    {step.syntax}\n\n")
            if current == index:
                self.program.tag_add("current", start, self.program.index("end-1c"))
        self.program.configure(state="disabled")

    def _recorded_text(self, performed: tuple[str, ...], celebrated: bool) -> str:
        if not performed and not celebrated:
            return "Dry run records action keys here." if self.dry_run else ""
        text = "Action keys: " + ", ".join(performed)
        if celebrated:
            text += ". Celebration recorded (not a block)."
        elif self.dry_run:
            text += "."
        return text

    def _preview_tick(self) -> None:
        if self._closed:
            return
        if (
            self.state == AppState.READY
            and not self._worker_running
            and getattr(self.source, "live", False)
        ):
            frame = self.source.latest()
            if frame is not None:
                self._show_bgr(frame)
            elif self.source.error():
                self._set_message(self.source.error(), AppState.ERROR)
        from reachy_lego.audio import tick_music

        tick_music()
        self.after(90, self._preview_tick)

    def _on_scan(self) -> None:
        if not scan_allowed(self.state, self.camera_ready) or self._worker_running:
            return
        self._worker_running = True
        self._animation_done = threading.Event()
        self._set_state(AppState.SCANNING)
        self._set_message("Scanning the stack.")
        self._write_program(())
        self.recorded_var.set("Dry run records action keys here." if self.dry_run else "")
        threading.Thread(target=self._scan_worker, name="lego-scan", daemon=True).start()

    def _scan_worker(self) -> None:
        try:
            frame = self.source.capture(timeout=8)
            if frame is None:
                self._queue.put(
                    RunUpdate(
                        AppState.ERROR,
                        "The camera did not return a frame. Scan again when a picture is visible.",
                    )
                )
                return
            self._queue.put(FrozenFrame(fit_frame(frame)))
            self._animation_done.wait(timeout=4)
            if self._closed:
                return
            run_frame(frame, self.motion, on_update=self._queue.put, session=self.session)
        except Exception as exc:
            self._queue.put(RunUpdate(AppState.ERROR, f"Scan failed: {exc}"))
        finally:
            self._queue.put(WorkerFinished())

    def _on_key(self, event) -> None:
        symbols = {"bracketright": "]", "bracketleft": "[", "space": " ", "Escape": ""}
        if event.keysym == "Escape" or event.char in ("q", "Q"):
            self._close()
            return
        key = symbols.get(event.keysym, event.char or "")
        dispatch_key(self, key)

    def _say(self, text: str) -> None:
        self._set_message(text)

    def toggle_preview(self) -> None:
        player = getattr(self, "preview", None)
        if player is None:
            self.preview = PreviewPlayer()
        self.preview.toggle()
        self._say(self.preview.note or f"Preview: {self.preview.action.label}")

    def step_preview(self, delta: int) -> None:
        player = getattr(self, "preview", None)
        if player is None:
            self.preview = PreviewPlayer()
        player.step(delta)
        self._say(f"Preview: {player.action.label}. {player.note}")

    def toggle_move_ids(self) -> None:
        self.show_move_ids = not getattr(self, "show_move_ids", False)
        player = getattr(self, "preview", None)
        if player is None:
            self._say("Move IDs are on." if self.show_move_ids else "Move IDs are hidden.")
            return
        ids = ", ".join(str(marker_id) for marker_id in marker_ids_for(player.action.action_key))
        if self.show_move_ids:
            self._say(f"Move ID {player.action.action_key}. Markers {ids}.")
        else:
            self._say("Move IDs are hidden.")

    def _clear_program(self) -> None:
        self._marks = ()
        self._hide_names = False
        snippet = self.session.part.snippet
        self._write_program(())
        if snippet:
            self.program.configure(state="normal")
            self.program.delete("1.0", "end")
            self.program.insert("end", snippet)
            self.program.configure(state="disabled")

    def _launch(self, work) -> None:
        self._worker_running = True
        self._animation_done = threading.Event()
        self._apply_chrome()

        def runner() -> None:
            try:
                work(self._queue.put)
            except Exception as exc:
                self._queue.put(RunUpdate(AppState.ERROR, str(exc)))
            finally:
                self._queue.put(WorkerFinished())

        threading.Thread(target=runner, name="disco-moo", daemon=True).start()

    def _animate(self, frame, step: int, steps: int) -> None:
        if self._closed:
            self._animation_done.set()
            return
        shown = frame.copy()
        y = int((shown.shape[0] - 1) * step / max(steps - 1, 1))
        cv2.line(shown, (0, y), (shown.shape[1] - 1, y), (40, 170, 255), 2)
        self._show_bgr(shown)
        if step + 1 < steps:
            self.after(28, lambda: self._animate(frame, step + 1, steps))
        else:
            self._animation_done.set()

    def _apply_update(self, update: RunUpdate) -> None:
        self._set_state(update.state)
        if update.annotated is not None and update.state != AppState.SCANNING:
            self._show_bgr(update.annotated)
        self._marks = update.marks
        self._hide_names = update.hide_names
        self._write_program(update.steps, update.current_index, update.marks, update.hide_names)
        if update.hide_names and update.current_index is not None:
            self._set_message(f"Step {update.current_index + 1}")
        elif update.state == AppState.RUNNING and update.current_index is not None and not update.hide_names:
            step = update.steps[update.current_index]
            self._set_message(f"Running: {step.label}    {step.syntax}")
        elif update.message:
            self._set_message(update.message, update.state)
        self.recorded_var.set(self._recorded_text(update.performed, update.celebrated))

    def _poll(self) -> None:
        if self._closed:
            return
        try:
            while True:
                item = self._queue.get_nowait()
                if isinstance(item, FrozenFrame):
                    self._animate(item.frame, 0, 24)
                elif isinstance(item, WorkerFinished):
                    self._worker_running = False
                    self._apply_chrome()
                elif isinstance(item, RunUpdate):
                    self._apply_update(item)
        except queue.Empty:
            pass
        self.after(30, self._poll)


def needs_drawn_window() -> bool:
    """Use the designed Disco Moo window unless DISCO_MOO_TK=1 asks for the plain Tk one.

    The drawn window holds the whole student-facing design, including the Move
    Library. The Tk window is a plain fallback and cannot paint on Apple's Tk 8.5.
    """
    import os

    if tk is None or tk.TkVersion < 8.6:
        return True
    return os.environ.get("DISCO_MOO_TK", "").strip() != "1"


VIEW_W = 1280
VIEW_H = 960
PREVIEW_W = 880
PREVIEW_H = 360

# Warm paper, cocoa ink, and a disco-gold accent. RGB, drawn with Pillow.
_CREAM = (246, 239, 228)
_INK = (36, 28, 22)
_MUTED = (122, 106, 90)
_CARD = (255, 252, 247)
_GOLD = (214, 146, 42)
_GOLD_SOFT = (255, 236, 198)
_WALNUT = (28, 22, 18)
_SAGE = (46, 122, 84)
_CORAL = (176, 78, 58)
_LILAC = (124, 78, 158)
_SHADOW = (226, 214, 196)
_FONT_PATH = "/System/Library/Fonts/Avenir Next.ttc"
_MONO_PATH = "/System/Library/Fonts/Menlo.ttc"
_FONT_INDEX = {"heavy": 8, "bold": 0, "demi": 2, "medium": 5, "regular": 7, "semibold": 2}
_INTER = {
    "heavy": "Inter-Bold.ttf",
    "bold": "Inter-Bold.ttf",
    "demi": "Inter-SemiBold.ttf",
    "semibold": "Inter-SemiBold.ttf",
    "medium": "Inter-Medium.ttf",
    "regular": "Inter-Regular.ttf",
}
_FONTS: dict[tuple[int, str], object] = {}

_STATE_WORD = {
    AppState.READY: "Ready",
    AppState.SCANNING: "Scanning",
    AppState.SHOWING_SEQUENCE: "Reading",
    AppState.RUNNING: "Dancing",
    AppState.CELEBRATING: "Reward",
    AppState.ERROR: "Try again",
}
_STATE_COLOR = {
    AppState.READY: _SAGE,
    AppState.SCANNING: _GOLD,
    AppState.SHOWING_SEQUENCE: _GOLD,
    AppState.RUNNING: (184, 112, 32),
    AppState.CELEBRATING: _LILAC,
    AppState.ERROR: _CORAL,
}
_PART_WORD = {
    "intro": "Intro",
    "dance1": "Dance 1",
    "dance2": "Dance 2",
    "memory": "Memory",
    "emotion": "Feelings",
}


def compose_view(
    state: AppState,
    message: str,
    mode: str,
    frame,
    steps: tuple[BlockAction, ...] | list[BlockAction],
    current: int | None,
    recorded: str,
    scan_enabled: bool,
    marks: tuple[str, ...] = (),
    hide_names: bool = False,
    preview_frame=None,
    preview_label: str = "",
    preview_note: str = "",
    preview_index: int | None = None,
    executing_key: str = "",
    snippet: str = "",
    preview_description: str = "",
    preview_code: str = "",
    preview_note_sample: str = "",
    show_move_ids: bool = False,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Draw Disco Moo as one picture: title, camera, program, and Scan."""
    try:
        from PIL import Image, ImageDraw
    except ModuleNotFoundError:
        return _compose_basic(
            state, message, mode, frame, steps, current, recorded, scan_enabled, marks, hide_names
        )
    key = _view_key(state, message, mode, steps, current, scan_enabled, marks, hide_names)
    cached = _VIEW_CACHE.get(key)
    if cached is None:
        image, button = _compose_stage(
            Image,
            ImageDraw,
            state,
            message,
            mode,
            None,
            steps,
            current,
            recorded,
            scan_enabled,
            marks,
            hide_names,
            preview_frame,
            preview_label,
            preview_note,
            preview_index,
            executing_key,
            snippet,
            preview_description,
            preview_code,
            preview_note_sample,
            show_move_ids,
        )
        _VIEW_CACHE.clear()
        _VIEW_CACHE[key] = (image, button)
        cached = _VIEW_CACHE[key]
    image = cached[0].copy()
    if frame is not None:
        _blit_camera(image, frame)
        _stamp_ready(image, state)
    _blit_videos(image, mode)
    _restamp_tab(image, cached[0])
    return image, cached[1]


def _restamp_tab(image, drawn) -> None:
    """Keep the closed Move Library tab on top of the move videos."""
    if _LIBRARY_OPEN or _LIBRARY_TAB is None:
        return
    x0, y0, x1, y1 = _LIBRARY_TAB
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    radius = (y1 - y0) // 2
    cv2.rectangle(mask, (radius, 0), (x1 - x0, y1 - y0), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    region = image[y0:y1, x0:x1]
    region[mask > 0] = drawn[y0:y1, x0:x1][mask > 0]


def _compose_stage(
    Image,
    ImageDraw,
    state,
    message,
    mode,
    frame,
    steps,
    current,
    recorded,
    scan_enabled,
    marks,
    hide_names,
    preview_frame=None,
    preview_label="",
    preview_note="",
    preview_index=None,
    executing_key="",
    snippet="",
    preview_description="",
    preview_code="",
    preview_note_sample="",
    show_move_ids=False,
):
    return _compose_mockup(
        Image,
        ImageDraw,
        state,
        message,
        mode,
        frame,
        steps,
        current,
        scan_enabled,
        hide_names,
        marks,
    )


_VIEW_CACHE: dict = {}
_CAMERA_MASKS: dict = {}
_READY_STAMPS: dict = {}


def _view_key(state, message, mode, steps, current, scan_enabled, marks, hide_names):
    """Identity of everything on screen except the live camera pixels."""
    from reachy_lego.audio import playback

    play = playback()
    return (
        getattr(state, "value", str(state)),
        message,
        mode,
        bool(scan_enabled),
        tuple(getattr(step, "marker_id", index) for index, step in enumerate(steps)),
        current,
        tuple(marks),
        bool(hide_names),
        play.part_key,
        bool(play.muted),
        bool(play.paused),
        bool(play.active),
        play.note,
        int(play.elapsed * 4),
        VIEW_W,
        VIEW_H,
        _SCROLL_NUDGE,
        _LESSON_NUDGE,
        _LIBRARY_OPEN,
    )


_VIDEO_SLOTS: list[tuple[str, tuple[int, int, int, int]]] = []
_SEQUENCE_BOX: tuple[int, int, int, int] | None = None
_LIBRARY_OPEN = False
_LIBRARY_BUTTON: tuple[int, int, int, int] | None = None
_LIBRARY_TAB: tuple[int, int, int, int] | None = None
_LIBRARY_CLOSE: tuple[int, int, int, int] | None = None
_LIBRARY_PANEL: tuple[int, int, int, int] | None = None


def library_open() -> bool:
    return _LIBRARY_OPEN


def toggle_library(value: bool | None = None) -> bool:
    """Open or close the Move Library sidebar. Returns the new state."""
    global _LIBRARY_OPEN
    _LIBRARY_OPEN = (not _LIBRARY_OPEN) if value is None else bool(value)
    return _LIBRARY_OPEN


def library_click(x: int, y: int) -> bool:
    """Handle a click for the library. True when the library used the click."""
    def inside(box):
        return box is not None and box[0] <= x < box[2] and box[1] <= y < box[3]

    if _LIBRARY_OPEN:
        if inside(_LIBRARY_CLOSE) or not inside(_LIBRARY_PANEL):
            toggle_library(False)
        return True
    if inside(_LIBRARY_BUTTON) or inside(_LIBRARY_TAB):
        toggle_library(True)
        return True
    return False


def library_boxes() -> list[tuple[str, tuple[int, int, int, int]]]:
    """Click targets: the Move Library button, and the close button while open."""
    boxes = []
    if _LIBRARY_TAB is not None and not _LIBRARY_OPEN:
        boxes.append(("open", _LIBRARY_TAB))
    if _LIBRARY_BUTTON is not None:
        boxes.append(("hint", _LIBRARY_BUTTON))
    if _LIBRARY_OPEN and _LIBRARY_CLOSE is not None:
        boxes.append(("close", _LIBRARY_CLOSE))
    return boxes


_PROGRAM_VIEW: tuple[int, int, int, int] | None = None
_CAMERA_BOX: tuple[int, int, int, int] | None = None
_CAMERA_INNER: tuple[int, int, int, int] | None = None
_SCROLL_NUDGE = 0
_LESSON_VIEW: tuple[int, int, int, int] | None = None
_LESSON_NUDGE = 0
_POINTER = (0, 0)
_BARS: list[dict] = []
_NATIVE_WHEEL = False
_WHEEL_LEFT = {"lesson": 0.0, "program": 0.0}


def program_view() -> tuple[int, int, int, int] | None:
    """The scrolling area of Moo's Program, in window pixels."""
    return _PROGRAM_VIEW


def reset_program_scroll() -> None:
    """Follow the step Reachy is running."""
    global _SCROLL_NUDGE
    _SCROLL_NUDGE = 0


def lesson_view() -> tuple[int, int, int, int] | None:
    """The task description area, in window pixels."""
    return _LESSON_VIEW


def note_pointer(x: int, y: int) -> None:
    """Remember the cursor in image pixels. A Mac scroll event does not carry it."""
    global _POINTER
    _POINTER = (int(x), int(y))


def wheel_delta(dx: float, dy: float) -> float:
    """Points to move a list. Positive shows later lines, including a sideways swipe."""
    dominant = dy if abs(dy) >= abs(dx) else dx
    return -float(dominant)


def scrollbars() -> list[dict]:
    """Scrollbar tracks drawn in the latest frame."""
    return list(_BARS)


def _bar_for(kind: str) -> dict | None:
    for bar in _BARS:
        if bar["kind"] == kind:
            return bar
    return None


def scroll_pixels(kind: str, pixels: int) -> None:
    """Move one list by a number of pixels. Positive shows later content."""
    global _LESSON_NUDGE, _SCROLL_NUDGE
    if not pixels:
        return
    bar = _bar_for(kind)
    if kind == "lesson":
        if bar is None:
            _LESSON_NUDGE = max(0, _LESSON_NUDGE + int(pixels))
            return
        cap = max(0, bar["content"] - bar["viewport"])
        _LESSON_NUDGE = max(0, min(cap, _LESSON_NUDGE + int(pixels)))
        return
    if bar is None:
        _SCROLL_NUDGE += int(pixels)
        return
    base = program_scroll(bar["count"], bar["current"], bar["viewport"], bar["card_h"], bar["gap"], 0)
    cap = max(0, bar["content"] - bar["viewport"])
    shown = max(0, min(cap, base + _SCROLL_NUDGE + int(pixels)))
    _SCROLL_NUDGE = shown - base


def set_scroll_offset(kind: str, offset: int) -> None:
    """Place a list at an absolute pixel offset."""
    global _LESSON_NUDGE, _SCROLL_NUDGE
    bar = _bar_for(kind)
    offset = max(0, int(offset))
    if kind == "lesson":
        cap = offset if bar is None else max(0, bar["content"] - bar["viewport"])
        _LESSON_NUDGE = min(offset, cap)
        return
    if bar is None:
        _SCROLL_NUDGE = offset
        return
    base = program_scroll(bar["count"], bar["current"], bar["viewport"], bar["card_h"], bar["gap"], 0)
    cap = max(0, bar["content"] - bar["viewport"])
    _SCROLL_NUDGE = min(offset, cap) - base


def scroll_at_pointer(dx: float, dy: float) -> None:
    """Scroll whichever list is under the cursor."""
    delta = wheel_delta(dx, dy)
    if abs(delta) < 1e-4:
        return
    px, py = _POINTER
    lesson = lesson_view()
    kind = None
    if lesson is not None and lesson[0] <= px < lesson[2] and lesson[1] <= py < lesson[3]:
        kind = "lesson"
    else:
        view = program_view()
        if view is not None and view[0] <= px < view[2] and view[1] <= py < view[3]:
            kind = "program"
    if kind is None:
        return
    _WHEEL_LEFT[kind] += delta
    whole = int(_WHEEL_LEFT[kind])
    _WHEEL_LEFT[kind] -= whole
    scroll_pixels(kind, whole)


def scroll_lesson(direction: int) -> None:
    """Move the task description. Positive direction shows later lines."""
    scroll_pixels("lesson", int(direction) * max(20, _px(36)))


def scroll_program(direction: int) -> None:
    """Move the program list. Positive direction shows later steps."""
    scroll_pixels("program", int(direction) * max(24, _px(72)))


def install_wheel_monitor() -> bool:
    """Read the trackpad's real scroll distance. OpenCV's Mac window drops it."""
    global _NATIVE_WHEEL
    try:
        from AppKit import NSEvent, NSEventMaskScrollWheel
    except Exception:
        return False

    def handler(event):
        try:
            window = event.window()
            if window is None or str(window.title()) != "Disco Moo":
                return event
            scroll_at_pointer(float(event.scrollingDeltaX()), float(event.scrollingDeltaY()))
        except Exception:
            pass
        return event

    NSEvent.addLocalMonitorForEventsMatchingMask_handler_(NSEventMaskScrollWheel, handler)
    _NATIVE_WHEEL = True
    return True


def program_scroll(count: int, current, viewport: int, card_h: int, gap: int, nudge: int = 0) -> int:
    """Pixel offset that keeps the running step on screen."""
    if count <= 0 or viewport <= 0 or card_h <= 0:
        return 0
    stride = card_h + gap
    content = count * card_h + max(0, count - 1) * gap
    max_offset = max(0, content - viewport)
    if current is None:
        base = 0
    else:
        index = max(0, min(int(current), count - 1))
        card_top = index * stride
        card_bottom = card_top + card_h
        base = max(0, card_top - gap)
        if card_bottom - base > viewport:
            base = card_bottom - viewport
        if card_top < base:
            base = card_top
    return max(0, min(int(base + nudge), max_offset))


def screen_size() -> tuple[int, int]:
    """Visible size of the main display, so the window can fill a monitor."""
    try:
        from AppKit import NSScreen

        visible = NSScreen.mainScreen().visibleFrame()
        width = int(visible.size.width)
        height = int(visible.size.height)
        if width >= 640 and height >= 480:
            return width, height
    except Exception:
        pass
    return 1280, 800


def set_view_size(width: int, height: int) -> None:
    """Redraw the scanner at a new window size."""
    global VIEW_W, VIEW_H
    width = max(960, int(width))
    height = max(640, int(height))
    if abs(width - VIEW_W) < 8 and abs(height - VIEW_H) < 8:
        return
    VIEW_W = width
    VIEW_H = height
    _VIEW_CACHE.clear()
    _CAMERA_MASKS.clear()
    _READY_STAMPS.clear()


def _camera_inner() -> tuple[int, int, int, int]:
    if _CAMERA_INNER is not None:
        return _CAMERA_INNER
    cam = _CAMERA_BOX or (_px(34), _px(67), _px(822), min(VIEW_H - _px(24), _px(960)))
    return (cam[0] + _px(12), cam[1] + _px(12), cam[2] - _px(12), cam[3] - _px(86))


def _round_mask(width: int, height: int, radius: int):
    key = (width, height, radius)
    cached = _CAMERA_MASKS.get(key)
    if cached is not None:
        return cached
    mask = np.zeros((height, width), np.uint8)
    radius = max(1, min(radius, width // 2, height // 2))
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    cv2.circle(mask, (width - radius - 1, radius), radius, 255, -1)
    cv2.circle(mask, (radius, height - radius - 1), radius, 255, -1)
    cv2.circle(mask, (width - radius - 1, height - radius - 1), radius, 255, -1)
    _CAMERA_MASKS[key] = mask
    return mask


def _blit_camera(image, frame) -> None:
    """Paste one camera frame into a window that was already drawn."""
    x0, y0, x1, y1 = _camera_inner()
    slot_w, slot_h = x1 - x0, y1 - y0
    if slot_w < 2 or slot_h < 2 or frame is None:
        return
    shown = fit_frame(frame, slot_w, slot_h, fast=True)
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    frame_h, frame_w = shown.shape[:2]
    frame_h, frame_w = min(frame_h, slot_h), min(frame_w, slot_w)
    shown = shown[:frame_h, :frame_w]
    left, top = x0, y0
    mask = _round_mask(frame_w, frame_h, _px(14))
    region = image[top : top + frame_h, left : left + frame_w]
    background = cv2.bitwise_and(region, region, mask=cv2.bitwise_not(mask))
    foreground = cv2.bitwise_and(shown, shown, mask=mask)
    region[:] = cv2.add(background, foreground)


def _paste_box(image, frame, box: tuple[int, int, int, int]) -> None:
    """Fit one video frame into a rectangle on the window."""
    x0, y0, x1, y1 = box
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image.shape[1], x1)
    y1 = min(image.shape[0], y1)
    slot_w, slot_h = x1 - x0, y1 - y0
    if slot_w < 2 or slot_h < 2 or frame is None:
        return
    shown = fit_frame(frame, slot_w, slot_h, fast=True)
    if shown.ndim == 2:
        shown = cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    frame_h, frame_w = shown.shape[:2]
    frame_h, frame_w = min(frame_h, slot_h), min(frame_w, slot_w)
    shown = shown[:frame_h, :frame_w]
    left = x0 + max(0, (slot_w - frame_w) // 2)
    top = y0 + max(0, (slot_h - frame_h) // 2)
    if top + frame_h > image.shape[0] or left + frame_w > image.shape[1]:
        return
    mask = _round_mask(frame_w, frame_h, max(4, _px(10)))
    region = image[top : top + frame_h, left : left + frame_w]
    background = cv2.bitwise_and(region, region, mask=cv2.bitwise_not(mask))
    foreground = cv2.bitwise_and(shown, shown, mask=mask)
    region[:] = cv2.add(background, foreground)


def _blit_videos(image, mode: str) -> None:
    """Draw the move videos on the cards, and the Task 1 dance with the music."""
    from reachy_lego.audio import playback
    from reachy_lego.films import move_film
    from reachy_lego.game import TASK1_TARGET

    frames = {}
    for key, box in _VIDEO_SLOTS:
        if key not in frames:
            frames[key] = move_film.loop_frame(key)
        _paste_box(image, frames[key], box)
    if _task_index(mode) != 1 or _SEQUENCE_BOX is None:
        return
    play = playback()
    elapsed = play.elapsed if play.part_key == "task1" else 0.0
    playing = play.part_key == "task1" and play.active and not play.paused
    _paste_box(image, move_film.sequence_frame(TASK1_TARGET, elapsed, playing), _SEQUENCE_BOX)


def _stamp_ready(image, state) -> None:
    """Put the status pill back on top of the live picture."""
    word = _STATE_WORD.get(state, "Ready")
    cam = _CAMERA_BOX or (_px(34), _px(67), _px(822), min(VIEW_H - _px(24), _px(960)))
    x, y, bgr, mask = _ready_stamp(word, cam)
    height, width = bgr.shape[:2]
    region = image[y : y + height, x : x + width]
    if region.shape[:2] != (height, width):
        return
    background = cv2.bitwise_and(region, region, mask=cv2.bitwise_not(mask))
    foreground = cv2.bitwise_and(bgr, bgr, mask=mask)
    region[:] = cv2.add(background, foreground)


def _ready_stamp(word: str, cam: tuple[int, int, int, int]):
    key = (word, cam, VIEW_W, VIEW_H)
    cached = _READY_STAMPS.get(key)
    if cached is not None:
        return cached
    from PIL import Image, ImageDraw

    ready_w = int(_font(_px(24), "bold").getlength(word)) + _px(40)
    ready_h = _px(49)
    x = cam[2] - ready_w - _px(26)
    y = cam[1] + _px(18)
    pill = Image.new("RGBA", (ready_w, ready_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pill)
    draw.rounded_rectangle((0, 0, ready_w - 1, ready_h - 1), radius=_px(25), fill=(217, 217, 217, 255))
    _centered(draw, word, (0, 0, ready_w, ready_h), _px(24), "bold", (0, 0, 0))
    pixels = np.array(pill)
    bgr = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2BGR)
    _READY_STAMPS[key] = (x, y, bgr, pixels[:, :, 3])
    return _READY_STAMPS[key]


def _px(value: float) -> int:
    """Scale a 1920×1080 mockup coordinate onto the scanner window."""
    return int(round(value * VIEW_W / 1920))


_STEP_BOXES: list[tuple[int, tuple[int, int, int, int]]] = []


def step_boxes() -> list[tuple[int, tuple[int, int, int, int]]]:
    """Click targets for Task 0, Task 1, and Task 2, in that order."""
    return list(_STEP_BOXES)


def _task_index(mode: str) -> int:
    import re

    found = re.search(r"Task\s+(\d+)", mode or "")
    if not found:
        return 0
    return max(0, min(int(found.group(1)), 2))


def _compose_mockup(
    Image,
    ImageDraw,
    state,
    message,
    mode,
    frame,
    steps,
    current,
    scan_enabled,
    hide_names,
    marks=(),
):
    """Draw the Figma mockup: camera and task stacked on the left, program on the right."""
    page = (247, 247, 247)
    ink = (0, 0, 0)
    muted = (131, 129, 129)
    line = (229, 229, 229)
    card = (255, 255, 255)
    pill = (217, 217, 217)
    active_card = (202, 238, 247)
    code = (65, 85, 201)
    hint = (65, 128, 201)
    shadow = (232, 232, 232)

    canvas = Image.new("RGB", (VIEW_W, VIEW_H), page)
    draw = ImageDraw.Draw(canvas)
    task_index = _task_index(mode)
    global _CAMERA_BOX, _CAMERA_INNER, _VIDEO_SLOTS, _SEQUENCE_BOX, _PROGRAM_VIEW, _LESSON_VIEW, _BARS
    _VIDEO_SLOTS = []
    _SEQUENCE_BOX = None
    _PROGRAM_VIEW = None
    _LESSON_VIEW = None
    _BARS = []
    global _LIBRARY_BUTTON, _LIBRARY_CLOSE, _LIBRARY_PANEL, _LIBRARY_TAB
    _LIBRARY_BUTTON = None
    _LIBRARY_TAB = None
    _LIBRARY_CLOSE = None
    _LIBRARY_PANEL = None

    margin = _px(34)
    bottom = VIEW_H - _px(16)
    left = margin
    left_w = min(_px(788), max(_px(360), int(VIEW_W * 0.42)))
    top = _px(48)
    cam_bottom = top + _px(421)
    if cam_bottom > bottom - _px(180):
        cam_bottom = top + max(_px(220), (bottom - top) // 2)
    cam = (left, top, left + left_w, cam_bottom)
    _CAMERA_BOX = cam
    _shadow_card(draw, cam, _px(19), shadow)
    draw.rounded_rectangle(cam, radius=_px(19), outline=line, width=max(2, _px(2)))
    inner = (cam[0] + _px(12), cam[1] + _px(12), cam[2] - _px(12), cam[3] - _px(86))
    _CAMERA_INNER = inner
    if frame is not None:
        shown_frame = fit_frame(frame, inner[2] - inner[0], inner[3] - inner[1])
        if shown_frame.ndim == 2:
            shown_frame = cv2.cvtColor(shown_frame, cv2.COLOR_GRAY2BGR)
        photo = Image.fromarray(cv2.cvtColor(shown_frame, cv2.COLOR_BGR2RGB))
        mask = Image.new("L", photo.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.width - 1, photo.height - 1), radius=_px(14), fill=255)
        canvas.paste(photo, (inner[0], inner[1]), mask)

    ready = _STATE_WORD.get(state, "Ready")
    ready_w = int(_font(_px(24), "bold").getlength(ready)) + _px(40)
    ready_box = (cam[2] - ready_w - _px(26), cam[1] + _px(18), cam[2] - _px(26), cam[1] + _px(18) + _px(49))
    draw.rounded_rectangle(ready_box, radius=_px(25), fill=pill)
    _centered(draw, ready, ready_box, _px(24), "bold", ink)

    button = (cam[0] + _px(16), cam[3] - _px(64), cam[2] - _px(16), cam[3] - _px(14))
    draw.rounded_rectangle(button, radius=_px(25), fill=pill)
    _centered(draw, "Scan" if scan_enabled else "Please wait", button, _px(24), "bold", ink if scan_enabled else muted)

    title = "DISCO MOOOOOOOOOO"
    title_size = _px(64)
    while title_size > _px(18) and _font(title_size, "bold").getlength(title) > left_w:
        title_size -= 2
    title_h = title_size + _px(6)
    task_top = cam[3] + _px(24)
    task_bottom = bottom - title_h - _px(6)
    if task_bottom < task_top + _px(140):
        task_bottom = bottom
        title_h = 0
    if title_h:
        _draw(draw, title, (left, task_bottom + _px(6)), title_size, "bold", ink)

    _task_panel(
        Image,
        draw,
        canvas,
        left,
        task_top,
        left_w,
        task_index,
        ink,
        muted,
        line,
        card,
        shadow,
        code,
        hint,
        task_bottom,
    )
    panel_x = cam[2] + _px(28)
    panel_w = max(_px(280), VIEW_W - panel_x - margin)
    _stepper(draw, panel_x, top, panel_w, task_index, ink, muted, line)
    _program_panel(
        Image,
        draw,
        canvas,
        panel_x,
        top + _px(52),
        panel_w,
        bottom,
        steps,
        current,
        message,
        hide_names,
        ink,
        muted,
        line,
        card,
        shadow,
        active_card,
        code,
        marks,
    )
    if _LIBRARY_OPEN:
        _library_sidebar(Image, ImageDraw, canvas, ink, muted, line, card, code)
    else:
        _LIBRARY_TAB = _library_tab(draw)
    bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return bgr, button


def _menu_icon(draw, x: int, y: int, size: int, fill) -> None:
    """Figma's 24px Menu icon: three bars."""
    bar = max(1, round(size / 12))
    for row in (0.3, 0.5, 0.7):
        cy = y + round(size * row)
        draw.rectangle((x + round(size * 0.15), cy - bar // 2, x + round(size * 0.85), cy - bar // 2 + bar), fill=fill)


def _library_tab(draw) -> tuple[int, int, int, int]:
    """Closed Move Library from the Figma: a black tab on the right edge at y=222."""
    tab = (VIEW_W - _px(319), _px(222), VIEW_W + _px(30), _px(271))
    draw.rounded_rectangle(tab, radius=(tab[3] - tab[1]) // 2, fill=(0, 0, 0))
    _menu_icon(draw, tab[0] + _px(20), tab[1] + _px(12), _px(24), (255, 255, 255))
    _draw_v(draw, "Reachy Move Library", (tab[0] + _px(54), (tab[1] + tab[3]) // 2), _px(24), "semibold", (255, 255, 255))
    return (tab[0], tab[1], VIEW_W, tab[3])


def _draw_v(draw, text: str, left_middle: tuple[int, int], size: int, weight: str, fill) -> None:
    """Text whose left edge and vertical middle sit on a point."""
    draw.text(left_middle, text, font=_font(size, weight), fill=fill, anchor="lm")


def _library_sidebar(Image, ImageDraw, canvas, ink, muted, line, card, code) -> None:
    """Reachy Move Library, as drawn in the Figma: black header, gray panel, a video card per move."""
    global _LIBRARY_CLOSE, _LIBRARY_PANEL, _VIDEO_SLOTS, _SEQUENCE_BOX, _PROGRAM_VIEW, _LESSON_VIEW, _BARS
    # Only the library's clips play, and the page underneath stops scrolling.
    _VIDEO_SLOTS = []
    _SEQUENCE_BOX = None
    _PROGRAM_VIEW = None
    _LESSON_VIEW = None
    _BARS = []
    draw = ImageDraw.Draw(canvas)
    width = min(VIEW_W, _px(552))
    x0 = VIEW_W - width
    header_h = _px(106)
    draw.rectangle((x0, 0, VIEW_W, VIEW_H), fill=(229, 229, 229))
    draw.rectangle((x0, 0, VIEW_W, header_h), fill=(0, 0, 0))
    _LIBRARY_PANEL = (x0, 0, VIEW_W, VIEW_H)

    # Menu icon, then the title (Figma 46:482). The icon closes the library.
    icon = (x0 + _px(20), _px(72))
    _menu_icon(draw, icon[0], icon[1], _px(24), (255, 255, 255))
    _draw_v(draw, "Reachy Move Library", (x0 + _px(54), _px(84)), _px(24), "semibold", (255, 255, 255))
    _LIBRARY_CLOSE = (icon[0] - _px(12), icon[1] - _px(12), icon[0] + _px(36), icon[1] + _px(36))

    cols = 2
    pad = _px(38)
    gap_x = _px(40)
    gap_y = _px(40)
    top_y = header_h + _px(24)
    rows = (len(MOVES) + cols - 1) // cols
    card_w = (width - pad * 2 - gap_x * (cols - 1)) // cols
    card_h = max(_px(140), min(_px(264), (VIEW_H - top_y - _px(24) - gap_y * (rows - 1)) // rows))
    name_h = _px(56)
    for index, action in enumerate(MOVES):
        r, c = divmod(index, cols)
        cx = x0 + pad + c * (card_w + gap_x)
        cy = top_y + r * (card_h + gap_y)
        box = (cx, cy, cx + card_w, cy + card_h)
        draw.rounded_rectangle((box[0], box[1] + _px(4), box[2], box[3] + _px(4)), radius=_px(14), fill=(212, 212, 212))
        draw.rounded_rectangle(box, radius=_px(14), fill=(255, 255, 255))
        well = (cx + _px(18), cy + _px(18), cx + card_w - _px(18), cy + card_h - name_h)
        if well[3] - well[1] > 16:
            _VIDEO_SLOTS.append((action.action_key, well))
        name_size = _px(19)
        while name_size > _px(12) and _font(name_size, "semibold").getlength(action.label) > card_w - _px(16):
            name_size -= 1
        draw.text((cx + card_w // 2, cy + card_h - name_h // 2 - _px(4)), action.label, font=_font(name_size, "semibold"), fill=(0, 0, 0), anchor="mm")

def _shadow_card(draw, box, radius, shadow) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle((x0, y0 + 3, x1, y1 + 3), radius=radius, fill=shadow)


def _stepper(draw, x, y, width, task_index, ink, muted, line) -> None:
    """Figma stepper: words joined by thin lines. The current task is black, the rest gray.

    Task 0, Task 1 and Bonus are buttons. Finish stays a label.
    """
    global _STEP_BOXES
    labels = ("Task 0", "Task 1", "Bonus", "Finish")
    size = _px(24)
    font = _font(size, "semibold")
    widths = [int(font.getlength(label)) for label in labels]
    gaps = 3
    line_w = max(12, (width - sum(widths)) // gaps)
    mid = y + _px(20)
    cursor = x
    boxes: list[tuple[int, tuple[int, int, int, int]]] = []
    for index, label in enumerate(labels):
        color = ink if index == task_index else muted
        _draw_v(draw, label, (cursor, mid), size, "semibold", color)
        if index < 3:
            boxes.append((index, (cursor - _px(10), mid - _px(22), cursor + widths[index] + _px(10), mid + _px(22))))
        cursor += widths[index]
        if index < gaps:
            draw.line((cursor + _px(28), mid, cursor + line_w - _px(28), mid), fill=ink, width=max(1, _px(1)))
            cursor += line_w
    _STEP_BOXES = boxes

def _scrollbar(
    draw,
    track,
    offset: int,
    viewport: int,
    content: int,
    muted,
    line,
    kind: str = "lesson",
    current=None,
    count: int = 1,
    card_h: int = 0,
    gap: int = 0,
) -> None:
    """A track on the right of a scrolling area. The thumb moves when the content is taller."""
    draw.rounded_rectangle(track, radius=_px(4), fill=line)
    if viewport <= 0 or content <= 0:
        return
    thumb_h = track[3] - track[1] if content <= viewport else max(_px(24), int(viewport * viewport / content))
    span = max(1, viewport - thumb_h)
    thumb_y = track[1] if content <= viewport else track[1] + int(span * offset / max(1, content - viewport))
    thumb = (track[0], thumb_y, track[2], min(track[3], thumb_y + thumb_h))
    draw.rounded_rectangle(thumb, radius=_px(4), fill=muted)
    pad = _px(18)
    _BARS.append(
        {
            "kind": kind,
            "track": track,
            "thumb": thumb,
            "hit": (track[0] - pad, track[1], track[2] + _px(8), track[3]),
            "offset": int(offset),
            "viewport": int(viewport),
            "content": int(content),
            "current": current,
            "count": int(count),
            "card_h": int(card_h or content),
            "gap": int(gap),
        }
    )


def _task_panel(Image, draw, canvas, x, y, width, task_index, ink, muted, line, card, shadow, code, hint, max_bottom: int) -> int:
    """Task card under the camera. The description scrolls, and the player stays at the bottom."""
    global _SEQUENCE_BOX, _LESSON_VIEW, _LIBRARY_BUTTON
    lines = {
        0: (
            "Make up your own dance!",
            "Pick any blocks and put them in any order.",
            "Scan your program, then watch Reachy dance",
        ),
        1: (
            "Watch the dance, then build the same sequence with your blocks.",
            "Scan it to see if the order is right.",
        ),
        2: (
            "Read the program, then build the same sequence with your blocks.",
            "Scan it to see if the order is right.",
            "Check the order before you run it!",
        ),
    }[task_index]
    bottom = max(max_bottom, y + _px(160))
    box = (x, y, x + width, bottom)
    _shadow_card(draw, box, _px(20), shadow)
    draw.rounded_rectangle(box, radius=_px(20), fill=card, outline=line, width=1)
    _draw(draw, "Your Task", (x + _px(21), y + _px(16)), _px(22), "bold", muted)

    content_w = max(1, width - _px(52))
    body = _font(_px(22), "regular")
    wrapped: list[str] = []
    for line_text in lines:
        wrapped.extend(_wrap_px(line_text, body, content_w))
    lesson = _lesson_lines() if task_index == 2 else []
    line_h = max(1, _px(18))
    text_h = _px(4) + len(wrapped) * _px(28) + _px(8)
    music_h = _px(148)
    hint_h = _px(40)
    view_top = y + _px(52)
    floor = bottom - _px(14)
    music_y = max(view_top, floor - music_h)
    view_bottom = music_y - _px(10) - hint_h
    if view_bottom - view_top < _px(36):
        view_bottom = min(floor, view_top + _px(36))
        music_y = view_bottom + _px(8)
    view_h = max(1, view_bottom - view_top)
    if task_index == 1:
        room = max(_px(96), view_h - text_h - _px(12))
        video_h = min(_px(227), room)
        video_w = min(content_w, _px(198), max(_px(84), int(video_h * 198 / 227)))
    else:
        video_h = 0
        video_w = 0
    content_h = text_h
    if task_index == 1:
        content_h += video_h + _px(12)
    if lesson:
        content_h += len(lesson) * line_h + _px(8)
    content_h = max(1, content_h)
    offset = program_scroll(1, None, view_h, content_h, 0, _LESSON_NUDGE)
    _LESSON_VIEW = (x, y, x + width, view_bottom)

    from PIL import ImageDraw as PilDraw

    tile = Image.new("RGB", (content_w, content_h), card)
    tile_draw = PilDraw.Draw(tile)
    cursor = _px(4)
    for row in wrapped:
        _draw(tile_draw, row, (0, cursor), _px(22), "regular", ink)
        cursor += _px(28)
    cursor += _px(8)
    local_well = None
    if task_index == 1:
        vx = max(0, (content_w - video_w) // 2)
        local_well = (vx, cursor, vx + video_w, cursor + video_h)
        tile_draw.rounded_rectangle(local_well, radius=_px(12), fill=(255, 255, 255), outline=line, width=1)
        cursor += video_h + _px(12)
    for row in lesson:
        _draw_mono(tile_draw, row or " ", (0, cursor), _px(14), code)
        cursor += line_h
    piece = tile.crop((0, offset, content_w, min(content_h, offset + view_h)))
    canvas.paste(piece, (x + _px(18), view_top))
    if local_well is not None:
        window = (
            x + _px(18) + local_well[0],
            view_top + local_well[1] - offset,
            x + _px(18) + local_well[2],
            view_top + local_well[3] - offset,
        )
        clip_top = max(window[1], view_top)
        clip_bot = min(window[3], view_bottom)
        if clip_bot - clip_top > 8:
            _SEQUENCE_BOX = (window[0], clip_top, window[2], clip_bot)
    _scrollbar(
        draw,
        (x + width - _px(16), view_top, x + width - _px(8), view_bottom),
        offset,
        view_h,
        content_h,
        muted,
        line,
    )
    # Figma: "Need a hint? / Take a look at Reachy move library" opens the sidebar.
    hint_y = view_bottom + _px(4)
    hint_x = x + _px(18)
    _draw(draw, "Need a hint?", (hint_x, hint_y), _px(14), "semibold", hint)
    link = "Take a look at Reachy move library"
    _draw(draw, link, (hint_x, hint_y + _px(17)), _px(14), "regular", hint)
    link_w = int(_font(_px(14), "regular").getlength(link))
    _LIBRARY_BUTTON = (hint_x - _px(4), hint_y - _px(4), hint_x + link_w + _px(4), hint_y + _px(36))
    _music_bar(draw, x + _px(18), music_y, width - _px(36), task_index)
    return bottom


def _clock(seconds: float) -> str:
    whole = max(0, int(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _music_bar(draw, x, y, width, task_index: int) -> None:
    """Black player: title, artist, waveform, and a bar that fills across this task's section."""
    from reachy_lego.audio import TASK_TRACKS, playback, track_label

    state = playback()
    part_key = f"task{task_index}"
    title, artist = track_label(part_key)
    duration = float(TASK_TRACKS.get(part_key, ("", 30.0))[1])
    elapsed = 0.0
    subtitle = artist
    if state.part_key == part_key:
        title = state.title or title
        duration = state.duration or duration
        elapsed = state.elapsed
        subtitle = state.note or state.artist or artist
    fraction = 0.0 if duration <= 0 else max(0.0, min(1.0, elapsed / duration))
    box = (x, y, x + width, y + _px(140))
    draw.rounded_rectangle(box, radius=_px(10), fill=(0, 0, 0))
    _draw(draw, title or "Music", (x + _px(16), y + _px(10)), _px(16), "bold", (255, 255, 255))
    clock = f"{_clock(elapsed)} / {_clock(duration)}"
    clock_w = int(_font(_px(14), "bold").getlength(clock))
    _draw(draw, clock, (x + width - clock_w - _px(16), y + _px(12)), _px(14), "bold", (255, 255, 255))
    _draw(draw, subtitle, (x + _px(16), y + _px(32)), _px(13), "regular", (220, 220, 220))
    wave_left = x + _px(16)
    wave_right = x + width - _px(16)
    mid = y + _px(64)
    gap = max(3, _px(4))
    played_until = wave_left + int((wave_right - wave_left) * fraction)
    index = 0
    bar_x = wave_left
    while bar_x < wave_right:
        bar_h = _px(6 + ((index * 17) % 18))
        color = (255, 255, 255) if bar_x <= played_until else (90, 90, 90)
        draw.line((bar_x, mid - bar_h // 2, bar_x, mid + bar_h // 2), fill=color, width=max(1, _px(2)))
        bar_x += gap
        index += 1
    track = (wave_left, y + _px(84), wave_right, y + _px(90))
    draw.rounded_rectangle(track, radius=_px(3), fill=(70, 70, 70))
    if fraction > 0:
        fill_x = track[0] + max(_px(8), int((track[2] - track[0]) * fraction))
        draw.rounded_rectangle((track[0], track[1], min(track[2], fill_x), track[3]), radius=_px(3), fill=(255, 255, 255))
        knob = min(track[2], fill_x)
        knob_y = (track[1] + track[3]) // 2
        radius = _px(5)
        draw.ellipse((knob - radius, knob_y - radius, knob + radius, knob_y + radius), fill=(255, 255, 255))
    _player_buttons(draw, x + _px(16), y + _px(108), width - _px(32), task_index, state)


_PLAYER_BOXES: list[tuple[str, tuple[int, int, int, int]]] = []


def player_boxes() -> list[tuple[str, tuple[int, int, int, int]]]:
    """Click targets for Mute, Play, and Replay on the visible track."""
    return list(_PLAYER_BOXES)


def _player_buttons(draw, x, y, width, task_index: int, state) -> None:
    global _PLAYER_BOXES
    mine = state.part_key == f"task{task_index}"
    specs = (
        ("mute", "Muted" if mine and state.muted else "Mute"),
        ("play", "Pause" if mine and state.active else "Play"),
        ("replay", "Replay"),
    )
    gap = _px(8)
    button_w = max(_px(70), (width - gap * 2) // 3)
    button_h = _px(28)
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for index, (action, label) in enumerate(specs):
        left = x + index * (button_w + gap)
        box = (left, y, left + button_w, y + button_h)
        filled = action == "mute" and mine and state.muted
        draw.rounded_rectangle(
            box,
            radius=button_h // 2,
            fill=(255, 255, 255) if filled else (45, 45, 45),
            outline=(190, 190, 190),
            width=1,
        )
        _centered(draw, label, box, _px(13), "bold", (0, 0, 0) if filled else (255, 255, 255))
        boxes.append((action, box))
    _PLAYER_BOXES = boxes


def _program_panel(
    Image,
    draw,
    canvas,
    x,
    y,
    width,
    bottom,
    steps,
    current,
    message,
    hide_names,
    ink,
    muted,
    line,
    card,
    shadow,
    active_card,
    code,
    marks=(),
) -> None:
    global _PROGRAM_VIEW, _VIDEO_SLOTS
    bottom = max(bottom, y + _px(120))
    notice = _program_notice(message)
    notice_rows = _wrap_px(notice, _font(_px(16), "bold"), width - _px(42)) if notice else []
    box = (x, y, x + width, bottom)
    _shadow_card(draw, box, _px(20), shadow)
    draw.rounded_rectangle(box, radius=_px(20), fill=card, outline=line, width=1)
    _draw(draw, "Moo’s Program", (x + _px(21), y + _px(16)), _px(22), "bold", muted)
    cursor = y + _px(56)
    if notice_rows:
        color = _notice_color(notice, ink)
        for row in notice_rows[:3]:
            _draw(draw, row, (x + _px(21), cursor), _px(16), "bold", color)
            cursor += _px(22)
        cursor += _px(8)
    view_top = cursor
    view_bottom = bottom - _px(14)
    _PROGRAM_VIEW = (x, y, x + width, bottom)
    if view_bottom - view_top < _px(40):
        return
    if not steps:
        _draw(draw, "Nothing yet, start assembling", (x + _px(21), cursor), _px(22), "regular", ink)
        _scrollbar(
            draw,
            (x + width - _px(16), view_top, x + width - _px(8), view_bottom),
            0,
            view_bottom - view_top,
            1,
            muted,
            line,
            kind="program",
        )
        return
    card_h = _px(156)
    gap = _px(12)
    viewport = view_bottom - view_top
    scroll = program_scroll(len(steps), current, viewport, card_h, gap, _SCROLL_NUDGE)
    card_w = width - _px(42)
    video_w = min(_px(92), max(_px(64), card_w // 4))
    text_w = card_w - video_w - _px(36)
    from PIL import ImageDraw as PilDraw

    for index, step in enumerate(steps):
        row_y = view_top + index * (card_h + gap) - scroll
        if row_y + card_h <= view_top or row_y >= view_bottom:
            continue
        mark = marks[index] if index < len(marks) else ""
        if mark == "match":
            fill = (214, 240, 220)
        elif mark in {"wrong", "extra"}:
            fill = (255, 220, 220)
        elif current == index:
            fill = active_card
        else:
            fill = card
        tile = Image.new("RGB", (card_w, card_h), fill)
        tile_draw = PilDraw.Draw(tile)
        tile_draw.rounded_rectangle((0, 0, card_w - 1, card_h - 1), radius=_px(16), fill=fill, outline=line, width=1)
        title = f"Step {index + 1}" if hide_names else step.label
        tile_draw_text = title
        _draw(tile_draw, tile_draw_text, (_px(16), _px(12)), _px(15), "semibold", ink)
        tag = "Right" if mark == "match" else "Not this one" if mark in {"wrong", "extra"} else ""
        if tag:
            tag_color = (18, 122, 58) if mark == "match" else (176, 42, 42)
            tag_w = int(_font(_px(14), "bold").getlength(tag))
            _draw(tile_draw, tag, (text_w - tag_w, _px(14)), _px(14), "bold", tag_color)
        if not hide_names:
            detail = _wrap_px(step.description, _font(_px(14), "regular"), text_w)[:1]
            if detail:
                _draw(tile_draw, detail[0], (_px(16), _px(38)), _px(14), "regular", ink)
            code_y = _px(62)
            for row in _move_lines(step)[:3]:
                _draw_mono(tile_draw, _fit_mono(row, text_w, _px(13)), (_px(16), code_y), _px(13), code)
                code_y += _px(18)
        well = (card_w - video_w - _px(10), _px(12), card_w - _px(10), card_h - _px(12))
        tile_draw.rounded_rectangle(well, radius=_px(10), fill=(255, 255, 255))
        src_top = max(0, view_top - row_y)
        src_bot = min(card_h, view_bottom - row_y)
        piece = tile.crop((0, src_top, card_w, src_bot))
        canvas.paste(piece, (x + _px(21), row_y + src_top))
        slot_top = max(row_y + well[1], view_top)
        slot_bot = min(row_y + well[3], view_bottom)
        if slot_bot - slot_top > 8:
            _VIDEO_SLOTS.append(
                (
                    step.action_key,
                    (x + _px(21) + well[0], slot_top, x + _px(21) + well[2], slot_bot),
                )
            )
    content = len(steps) * card_h + max(0, len(steps) - 1) * gap
    _scrollbar(
        draw,
        (x + width - _px(16), view_top, x + width - _px(8), view_bottom),
        scroll,
        viewport,
        content,
        muted,
        line,
        kind="program",
        current=current,
        count=len(steps),
        card_h=card_h,
        gap=gap,
    )


def _notice_color(text: str, ink) -> tuple[int, int, int]:
    if "right order" in text and "not the right order" not in text.lower():
        return (18, 122, 58)
    lowered = text.lower()
    if "not the right order" in lowered or "does not match" in lowered or "is different" in lowered:
        return (176, 42, 42)
    return ink


def _program_notice(message: str) -> str:
    text = (message or "").strip()
    if not text:
        return ""
    if text.startswith("Make up your own dance") or text.startswith("Watch Reachy perform"):
        return ""
    if text.startswith("Task ") and "Replays left" in text:
        return ""
    return text


def _lesson_lines() -> list[str]:
    """Every step of Task 2, including the whole motion sample."""
    lines: list[str] = []
    for index, key in enumerate(TASK2_TARGET, start=1):
        action = BY_KEY[key]
        lines.append(f"# Block {index} — {action.label}")
        lines.extend(action.motion_code.splitlines())
        lines.append("")
    return lines


def _move_lines(action: BlockAction) -> list[str]:
    return [row for row in action.motion_code.splitlines() if not row.startswith("body.move")]


def _paste_robot(Image, canvas, x, y, width, filename: str) -> None:
    path = Path(__file__).resolve().parent / "assets" / filename
    if not path.is_file():
        return
    photo = Image.open(path).convert("RGBA")
    height = max(1, int(photo.height * width / photo.width))
    photo = photo.resize((width, height))
    canvas.paste(photo, (x, y), photo)



def _spots(draw, height: int) -> None:
    """A few cow spots, kept in the margins so the cards stay clear."""
    spots = (
        (VIEW_W - 70, -36, 110, (232, 220, 204)),
        (VIEW_W - 28, 58, 28, (214, 196, 172)),
        (-36, height - 20, 70, (232, 220, 204)),
    )
    for cx, cy, radius, color in spots:
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=color)


def _logo(draw, x: int, y: int) -> None:
    draw.ellipse((x, y, x + 46, y + 46), fill=_INK)
    draw.ellipse((x + 8, y + 8, x + 22, y + 22), fill=_CREAM)
    draw.ellipse((x + 24, y + 22, x + 38, y + 36), fill=_CREAM)
    draw.ellipse((x + 30, y + 6, x + 40, y + 16), fill=_GOLD)


def _card(draw, x0, y0, x1, y1, radius, fill) -> None:
    draw.rounded_rectangle((x0, y0 + 3, x1, y1 + 3), radius=radius, fill=_SHADOW)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=fill)


def _pill(draw, x, y, w, h, fill, label, ink, size: int = 15) -> None:
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=fill)
    _centered(draw, label, (x, y, x + w, y + h), size, "bold", ink)


def _program_rows(draw, steps, current, marks, x, y, width) -> None:
    visible = list(enumerate(steps[:5]))
    row_h = 32
    for index, step in visible:
        row_y = y + index * row_h
        if current == index:
            draw.rounded_rectangle((x, row_y - 4, x + width, row_y + 24), radius=8, fill=_GOLD_SOFT)
        draw.ellipse((x + 2, row_y, x + 24, row_y + 22), fill=_INK)
        _centered(draw, str(index + 1), (x + 2, row_y, x + 24, row_y + 22), 12, "bold", _CREAM)
        _draw(draw, step.label, (x + 34, row_y + 1), 16, "demi", _INK)
        syntax_x = x + 34 + int(_font(16, "demi").getlength(step.label)) + 12
        _draw_mono(draw, step.syntax, (syntax_x, row_y + 3), 13, _MUTED)
        note = _mark_word(marks, index)
        if note:
            colors = {"ok": (_SAGE, "Matches"), "different": (_CORAL, "Different"), "extra": (_INK, "Extra")}
            fill, word = colors.get(note, (_MUTED, note))
            pill_w = int(_font(12, "bold").getlength(word)) + 18
            _pill(draw, x + width - pill_w, row_y - 2, pill_w, 24, fill, word, (255, 250, 242), 12)
    extra = len(steps) - len(visible)
    if extra > 0:
        _draw(draw, f"+ {extra} more", (x + 34, y + len(visible) * row_h), 13, "medium", _MUTED)


def _step_chips(draw, steps, current, x, y, width) -> None:
    count = min(len(steps), 6)
    size = 64
    gap = 16
    row_w = count * size + (count - 1) * gap
    origin = x + max(0, (width - row_w) // 2)
    for index in range(count):
        left = origin + index * (size + gap)
        done = current is not None and index < current
        active = current == index
        fill = _GOLD if active else _INK if done else _CARD
        ink = _INK if active else _CREAM if done else _INK
        outline = _GOLD if active else _INK
        draw.rounded_rectangle((left, y, left + size, y + size), radius=18, fill=fill, outline=outline, width=2)
        _centered(draw, str(index + 1), (left, y + 6, left + size, y + 40), 22, "heavy", ink)
        _centered(draw, "Step", (left, y + 36, left + size, y + size - 4), 11, "bold", ink)


def _library_chips(draw, x, y, width, selected: int | None, executing_key: str) -> None:
    """Every block, with the preview and the move now running marked."""
    gap = 8
    chip_h = 24
    cursor_x = x
    cursor_y = y
    for index, action in enumerate(MOVES):
        word = action.label
        chip_w = int(_font(12, "bold").getlength(word)) + 16
        if cursor_x + chip_w > x + width:
            cursor_x = x
            cursor_y += chip_h + 4
        executing = action.action_key == executing_key
        chosen = index == selected
        fill = _GOLD if executing else _CARD
        outline = _INK if chosen or executing else (214, 204, 190)
        ink = _INK
        draw.rounded_rectangle(
            (cursor_x, cursor_y, cursor_x + chip_w, cursor_y + chip_h),
            radius=12,
            fill=fill,
            outline=outline,
            width=2,
        )
        _centered(draw, word, (cursor_x, cursor_y, cursor_x + chip_w, cursor_y + chip_h), 12, "bold", ink)
        cursor_x += chip_w + gap


def _pretty_mode(mode: str) -> str:
    dry = mode.startswith("Dry run")
    pieces = []
    for piece in (item.strip() for item in mode.split("·")):
        piece = piece.removeprefix("Dry run").strip(" ·")
        if piece:
            pieces.append(piece)
    text = "   ·   ".join(pieces)
    return f"Dry run   ·   {text}" if dry else text


def _font(size: int, weight: str):
    key = (size, weight)
    cached = _FONTS.get(key)
    if cached is not None:
        return cached
    from PIL import ImageFont

    name = _INTER.get(weight, "Inter-Regular.ttf")
    # Inter is the Figma's font. It ships in reachy_lego/fonts (SIL OFL 1.1).
    inter = Path(__file__).resolve().parent / "fonts" / name
    if not inter.is_file():
        inter = Path.home() / "Library" / "Fonts" / name
    try:
        if inter.is_file():
            font = ImageFont.truetype(str(inter), size)
        else:
            font = ImageFont.truetype(_FONT_PATH, size, index=_FONT_INDEX.get(weight, 7))
    except (OSError, ImportError, ValueError):
        font = ImageFont.load_default()
    _FONTS[key] = font
    return font


def _draw(draw, text: str, origin: tuple[int, int], size: int, weight: str, fill) -> None:
    draw.text(origin, text, font=_font(size, weight), fill=fill)


def _draw_mono(draw, text: str, origin: tuple[int, int], size: int, fill) -> None:
    draw.text(origin, text, font=_mono_font(size), fill=fill)


def _mono_font(size: int):
    key = (size, "mono")
    font = _FONTS.get(key)
    if font is None:
        from PIL import ImageFont

        mono = Path.home() / "Library" / "Fonts" / "SuisseIntlMono-Regular.otf"
        try:
            font = ImageFont.truetype(str(mono) if mono.is_file() else _MONO_PATH, size)
        except (OSError, ImportError, ValueError):
            font = _font(size, "regular")
        _FONTS[key] = font
    return font


def _fit_mono(text: str, width: int, size: int) -> str:
    """Shorten a code row with an ellipsis so it never runs past its box."""
    font = _mono_font(size)
    if font.getlength(text) <= width:
        return text
    while text and font.getlength(text + "…") > width:
        text = text[:-1]
    return text.rstrip(", ") + "…"


def _centered(draw, text: str, box, size: int, weight: str, fill) -> None:
    font = _font(size, weight)
    left, top, right, bottom = font.getbbox(text)
    x0, y0, x1, y1 = box
    x = x0 + (x1 - x0 - (right - left)) // 2 - left
    y = y0 + (y1 - y0 - (bottom - top)) // 2 - top
    draw.text((x, y), text, font=font, fill=fill)


def _wrap_px(text: str, font, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if font.getlength(trial) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _compose_basic(
    state, message, mode, frame, steps, current, recorded, scan_enabled, marks, hide_names
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Plain drawing used only when Pillow is not installed."""
    height = 860
    image = np.full((height, VIEW_W, 3), (228, 239, 246), dtype=np.uint8)
    shown = message or "Stack the blocks, then press Scan."
    _hershey(image, "Disco Moo", (24, 48), 1.1, (22, 28, 36), 2)
    _hershey(image, shown[:80], (24, 90), 0.6, (22, 28, 36), 1)
    preview_top = 120
    image[preview_top:preview_top + 360, 20:VIEW_W - 20] = (23, 23, 23)
    if frame is not None:
        shown_frame = fit_frame(frame, PREVIEW_W, 340)
        y0 = preview_top + 10
        x0 = (VIEW_W - shown_frame.shape[1]) // 2
        image[y0:y0 + shown_frame.shape[0], x0:x0 + shown_frame.shape[1]] = shown_frame
    y = 520
    if not steps:
        _hershey(image, "The stack will show up here.", (24, y), 0.55, (40, 40, 40), 1)
    for index, step in enumerate(list(steps)[:6]):
        line = f"Step {index + 1}" if hide_names else f"{index + 1}. {step.label}  {step.syntax}"
        note = _mark_word(marks, index)
        if note and not hide_names:
            line += f"  {note}"
        _hershey(image, line, (24, y + index * 24), 0.55, (22, 28, 36), 1)
    if recorded:
        _hershey(image, recorded[:90], (24, 760), 0.45, (80, 80, 80), 1)
    label = "Scanning" if state == AppState.SCANNING else "Scan" if scan_enabled else "Please wait"
    button_w, button_px = 280, 48
    x0 = (VIEW_W - button_w) // 2
    y0 = 790
    x1, y1 = x0 + button_w, y0 + button_px
    image[y0:y1, x0:x1] = (255, 255, 255) if scan_enabled else (190, 190, 190)
    _hershey(image, label, (x0 + 90, y0 + 32), 0.8, (22, 28, 36), 2)
    return image, (x0, y0, x1, y1)


def _hershey(image, text: str, origin: tuple[int, int], scale: float, color: tuple[int, int, int], thickness: int) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        if len(trial) <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _mark_word(marks: tuple[str, ...] | list[str], index: int) -> str:
    if index >= len(marks):
        return ""
    return {"match": "ok", "wrong": "different", "extra": "extra"}.get(marks[index], "")


def dispatch_key(window, key: str) -> None:
    """Facilitator keys shared by both windows. Scan stays the S key."""
    if not key:
        return
    if key == "v":
        window.toggle_preview()
        return
    if key == ",":
        window.step_preview(-1)
        return
    if key == ".":
        window.step_preview(1)
        return
    if key == "d":
        window.toggle_move_ids()
        return
    if key in ("l", "L"):
        toggle_library()
        return
    if window._worker_running:
        return
    previous = window.session.part.key
    action = window.session.press(key)
    if action == "scan":
        window._on_scan()
        return
    if action == "refresh":
        window._clear_program()
        window._say(window.session.screen())
        if window.session.part.key != previous or key in {"0", "1", "2"}:
            from reachy_lego.audio import play_task_music

            play_task_music(window.session.part.key)
        return
    if action == "demo":
        reason = window.session.begin_demo()
        if reason:
            window._say(reason)
            return
        steps = window.session.part.actions
        window.session.record_show("demo", window.session.part.screen)
        part_key = window.session.part.key
        window._launch(lambda on_update: run_demo(window.motion, steps, on_update, part_key=part_key))
        return
    if action == "partial":
        start = window.session.last_wrong
        if start is None:
            window._say("Scan first, then Moo can replay the stuck part.")
            return
        reason = window.session.begin_demo()
        if reason:
            window._say(reason)
            return
        target = window.session.part.target or ()
        if start >= len(target):
            start = 0
        steps = window.session.part.actions
        window.session.record_show("demo", f"from step {start + 1}")
        part_key = window.session.part.key
        window._launch(lambda on_update: run_demo(window.motion, steps, on_update, start, part_key))
        return
    if action == "intro":
        window.session.record_show("intro", "opening")
        window._launch(lambda on_update: run_intro(window.motion, on_update))
        return
    if action == "finale":
        window.session.record_show("final", "facilitator")
        window._launch(lambda on_update: run_finale(window.motion, on_update))


class DrawnWindow:
    """Camera, status, sequence, and Scan control drawn into one picture."""

    def __init__(self, source, motion, dry_run: bool, camera_ready: bool, startup_message: str = ""):
        self.source = source
        self.motion = motion
        self.session = Session()
        self._marks: tuple[str, ...] = ()
        self._hide_names = False
        self.dry_run = dry_run
        self.camera_ready = camera_ready
        self.state = AppState.ERROR if startup_message and not camera_ready else AppState.READY
        self._message = startup_message or self.session.screen()
        self._steps: tuple[BlockAction, ...] = ()
        self._current: int | None = None
        self._recorded = "Dry run records action keys here." if dry_run else ""
        self._still = None
        self._queue: queue.Queue = queue.Queue()
        self._worker_running = False
        self._closed = False
        self._animation_done = threading.Event()
        self._anim_frame = None
        self._anim_step = 0
        self._button = (0, 0, 0, 0)
        self._step_boxes: list[tuple[int, tuple[int, int, int, int]]] = []
        self._player_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
        self._program_view = None
        self._scroll_step = None
        self._bar_drag: tuple[dict, int] | None = None
        self._scan_click = False
        self._task_click: int | None = None
        self._player_click: str | None = None
        self.preview = PreviewPlayer()
        self.show_move_ids = False
        self.state_log: list[AppState] = [self.state]

    def toggle_preview(self) -> None:
        self.preview.toggle()

    def step_preview(self, delta: int) -> None:
        self.preview.step(delta)

    def toggle_move_ids(self) -> None:
        self.show_move_ids = not self.show_move_ids

    def _mode(self) -> str:
        if not self.camera_ready:
            return "Camera unavailable"
        if self.dry_run:
            return "Dry run · " + self.session.summary()
        return self.session.summary()

    def _say(self, text: str) -> None:
        self._message = text

    def _clear_program(self) -> None:
        self._marks = ()
        self._hide_names = False
        self._steps = ()
        self._current = None

    def _launch(self, work) -> None:
        self._worker_running = True
        self._animation_done = threading.Event()

        def runner() -> None:
            try:
                work(self._queue.put)
            except Exception as exc:
                self._queue.put(RunUpdate(AppState.ERROR, str(exc)))
            finally:
                self._queue.put(WorkerFinished())

        threading.Thread(target=runner, name="disco-moo", daemon=True).start()

    def _place_thumb(self, bar: dict, thumb_top: int) -> None:
        track = bar["track"]
        thumb_h = max(1, bar["thumb"][3] - bar["thumb"][1])
        span = max(1, (track[3] - track[1]) - thumb_h)
        top = max(track[1], min(track[3] - thumb_h, int(thumb_top)))
        limit = max(0, bar["content"] - bar["viewport"])
        set_scroll_offset(bar["kind"], int((top - track[1]) / span * limit))

    def _grab_bar(self, x: int, y: int) -> bool:
        for bar in scrollbars():
            hit = bar["hit"]
            if not (hit[0] <= x < hit[2] and hit[1] <= y < hit[3]):
                continue
            if bar["content"] <= bar["viewport"]:
                return True
            thumb = bar["thumb"]
            if thumb[1] <= y < thumb[3]:
                grab = y - thumb[1]
            else:
                grab = max(0, (thumb[3] - thumb[1]) // 2)
                self._place_thumb(bar, y - grab)
            self._bar_drag = (bar, grab)
            return True
        return False

    def _on_mouse(self, event, x, y, flags, _param) -> None:
        if event in (cv2.EVENT_MOUSEWHEEL, cv2.EVENT_MOUSEHWHEEL):
            if not _NATIVE_WHEEL:
                scroll_at_pointer(float(x), float(y))
            return
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_LBUTTONUP):
            note_pointer(x, y)
        if event == cv2.EVENT_MOUSEMOVE and self._bar_drag is not None:
            bar, grab = self._bar_drag
            self._place_thumb(bar, y - grab)
            return
        if event == cv2.EVENT_LBUTTONUP:
            self._bar_drag = None
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if library_click(x, y):
            return
        if self._grab_bar(x, y):
            return
        for action, (x0, y0, x1, y1) in self._player_boxes:
            if x0 <= x < x1 and y0 <= y < y1:
                self._player_click = action
                return
        for index, (x0, y0, x1, y1) in self._step_boxes:
            if x0 <= x < x1 and y0 <= y < y1:
                self._task_click = index
                return
        x0, y0, x1, y1 = self._button
        if x0 <= x < x1 and y0 <= y < y1:
            self._scan_click = True

    def _on_scan(self) -> None:
        if not scan_allowed(self.state, self.camera_ready) or self._worker_running:
            return
        self._worker_running = True
        self._animation_done = threading.Event()
        self._set_state(AppState.SCANNING)
        self._message = "Scanning the stack."
        self._steps = ()
        self._current = None
        self._recorded = "Dry run records action keys here." if self.dry_run else ""
        self._still = None
        print("SCANNING", flush=True)
        threading.Thread(target=self._scan_worker, name="lego-scan", daemon=True).start()

    def _scan_worker(self) -> None:
        try:
            frame = self.source.capture(timeout=8)
            if frame is None:
                self._queue.put(
                    RunUpdate(
                        AppState.ERROR,
                        "The camera did not return a frame. Scan again when a picture is visible.",
                    )
                )
                return
            self._queue.put(FrozenFrame(fit_frame(frame, PREVIEW_W, PREVIEW_H - 16)))
            self._animation_done.wait(timeout=4)
            if self._closed:
                return
            run_frame(frame, self.motion, on_update=self._queue.put, session=self.session)
        except Exception as exc:
            self._queue.put(RunUpdate(AppState.ERROR, f"Scan failed: {exc}"))
        finally:
            self._queue.put(WorkerFinished())

    def _set_state(self, state: AppState) -> None:
        self.state = state
        self.state_log.append(state)

    def _apply_update(self, update: RunUpdate) -> None:
        self._set_state(update.state)
        if update.annotated is not None and update.state != AppState.SCANNING:
            self._still = update.annotated
        if update.state == AppState.READY:
            self._still = None
        self._steps = tuple(update.steps)
        self._current = update.current_index
        self._marks = update.marks
        self._hide_names = update.hide_names
        if update.hide_names and update.current_index is not None:
            self._message = f"Step {update.current_index + 1}"
        elif update.state == AppState.RUNNING and update.current_index is not None and not update.hide_names:
            step = update.steps[update.current_index]
            self._message = f"Running: {step.label}    {step.syntax}"
        elif update.message:
            self._message = update.message
        elif update.state == AppState.SHOWING_SEQUENCE:
            count = len(update.steps)
            self._message = f"Found {count} action{'s' if count != 1 else ''}. Reachy plays them from top to bottom."
        performed = update.performed
        if performed or update.celebrated:
            text = "Action keys: " + ", ".join(performed)
            if update.celebrated:
                text += ". Celebration recorded (not a block)."
            self._recorded = text
        print(f"{update.state.value}: {self._message}", flush=True)

    def _drain(self) -> None:
        try:
            while True:
                item = self._queue.get_nowait()
                if isinstance(item, FrozenFrame):
                    self._anim_frame = item.frame
                    self._anim_step = 0
                elif isinstance(item, WorkerFinished):
                    self._worker_running = False
                elif isinstance(item, RunUpdate):
                    self._apply_update(item)
        except queue.Empty:
            pass

    def _preview(self):
        if self._anim_frame is not None:
            shown = self._anim_frame.copy()
            steps = 24
            y = int((shown.shape[0] - 1) * self._anim_step / max(steps - 1, 1))
            cv2.line(shown, (0, y), (shown.shape[1] - 1, y), (40, 170, 255), 2)
            self._anim_step += 1
            if self._anim_step >= steps:
                self._anim_frame = None
                self._animation_done.set()
            return shown
        if self.state == AppState.READY and not self._worker_running and getattr(self.source, "live", False):
            return self.source.latest()
        if self._still is not None:
            return self._still
        return self.source.latest()

    def run(self) -> None:
        title = "Disco Moo"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        width, height = screen_size()
        cv2.resizeWindow(title, width, height)
        set_view_size(width, height)
        cv2.setMouseCallback(title, self._on_mouse)
        self._wheel_monitor = install_wheel_monitor()
        print(
            "Disco Moo is open. Click Task 0, Task 1, or Bonus, or press 0, 1, or 2. "
            "S scans. L opens the Move Library. Esc closes.",
            flush=True,
        )
        from reachy_lego.audio import bind_speaker_from_motion, play_task_music, stop_task_music, tick_music

        bind_speaker_from_motion(self.motion)
        play_task_music(self.session.part.key)
        seen = False
        try:
            while not self._closed:
                self._drain()
                if self._scroll_step != self._current:
                    self._scroll_step = self._current
                    reset_program_scroll()
                tick_music()
                if self._player_click is not None:
                    action = self._player_click
                    self._player_click = None
                    from reachy_lego.audio import control_player

                    control_player(action)
                if self._task_click is not None:
                    choice = self._task_click
                    self._task_click = None
                    dispatch_key(self, str(choice))
                if self._scan_click:
                    self._scan_click = False
                    self._on_scan()
                frame = self._preview()
                if frame is None and self.source.error() and self.state != AppState.SCANNING:
                    self._message = self.source.error()
                executing = ""
                if self._current is not None and self._steps:
                    executing = self._steps[self._current].action_key
                    self.preview.follow(executing)
                preview_frame = self.preview.read()
                image, self._button = compose_view(
                    self.state,
                    self._message,
                    self._mode(),
                    frame,
                    self._steps,
                    self._current,
                    self._recorded,
                    scan_allowed(self.state, self.camera_ready) and not self._worker_running,
                    self._marks,
                    self._hide_names,
                    preview_frame,
                    self.preview.action.label,
                    self.preview.note,
                    self.preview.index,
                    executing,
                    self.session.part.snippet,
                    self.preview.action.description,
                    self.preview.action.motion_code,
                    self.preview.action.sample_note,
                    self.show_move_ids,
                )
                self._step_boxes = step_boxes()
                self._player_boxes = player_boxes()
                self._program_view = program_view()
                cv2.imshow(title, image)
                key = cv2.waitKey(1)
                try:
                    _origin_x, _origin_y, window_w, window_h = cv2.getWindowImageRect(title)
                except cv2.error:
                    window_w = window_h = 0
                if window_w >= 640 and window_h >= 480:
                    set_view_size(window_w, window_h)
                if key != -1 and (key & 0xFF) in (27, ord("q")):
                    break
                if key != -1 and (key & 0xFF) not in (255,):
                    dispatch_key(self, chr(key & 0xFF))
                try:
                    visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    break
                if visible >= 1:
                    seen = True
                elif seen:
                    break
        finally:
            self._closed = True
            self._animation_done.set()
            try:
                self.source.stop()
            except Exception:
                pass
            cv2.destroyAllWindows()
            self.preview.close()
            from reachy_lego.films import move_film

            move_film.close()
            stop_task_music()


def launch_gui(source, motion, dry_run: bool, camera_ready: bool, startup_message: str = "") -> None:
    from reachy_lego.audio import bind_speaker_from_motion

    bind_speaker_from_motion(motion)
    if needs_drawn_window():
        DrawnWindow(source, motion, dry_run, camera_ready, startup_message).run()
        return
    from reachy_lego.audio import play_task_music, stop_task_music

    app = LegoApp(source, motion, dry_run, camera_ready, startup_message)
    play_task_music(app.session.part.key)
    try:
        app.mainloop()
    finally:
        stop_task_music()
