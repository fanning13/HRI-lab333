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

from reachy_lego import farm_art as art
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

    The drawn window holds the whole student-facing design (blocks, Moo,
    Move Library). The Tk window is a plain facilitator fallback, and it
    cannot paint on Apple's Tk 8.5 at all.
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
    "heavy": "Inter-Bold.otf",
    "bold": "Inter-Bold.otf",
    "demi": "Inter-SemiBold.otf",
    "semibold": "Inter-SemiBold.otf",
    "medium": "Inter-Medium.otf",
    "regular": "Inter-Regular.otf",
}
_FONTS: dict[tuple[int, str], object] = {}

_STATE_WORD = {
    AppState.READY: "Ready",
    AppState.SCANNING: "Scanning",
    AppState.SHOWING_SEQUENCE: "Reading",
    AppState.RUNNING: "Dancing",
    AppState.CELEBRATING: "Party!",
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
    return image, cached[1]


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
        int(play.elapsed * 2),
        VIEW_W,
        VIEW_H,
        _SCROLL_NUDGE,
        _LESSON_NUDGE,
        _LIBRARY_OPEN,
    )


_VIDEO_SLOTS: list[tuple[str, tuple[int, int, int, int]]] = []
_SEQUENCE_BOX: tuple[int, int, int, int] | None = None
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


_RENDER_SCALE: float | None = None


def render_scale(points_wide: int = 1280) -> float:
    """Pixels to draw per window point, so the picture is sharp on Retina screens.

    macOS sizes windows in points, and a Retina display has two pixels per
    point. Drawing only one pixel per point gets stretched and looks blurry.
    On a 1x screen such as a TV the window is still drawn at up to twice its
    size, so the display shrinks it and every edge comes out smooth.
    DISCO_MOO_SCALE overrides the detected value.
    """
    global _RENDER_SCALE
    import os
    import sys

    override = os.environ.get("DISCO_MOO_SCALE", "").strip()
    if override:
        try:
            return max(1.0, min(4.0, float(override)))
        except ValueError:
            pass
    if _RENDER_SCALE is None:
        try:
            from AppKit import NSScreen

            _RENDER_SCALE = float(NSScreen.mainScreen().backingScaleFactor())
        except Exception:
            # Without AppKit the window size and pointer cannot be read, so draw
            # one pixel per point and let OpenCV's click coordinates stand.
            _RENDER_SCALE = 0.0
    if _RENDER_SCALE <= 0:
        return 1.0
    smooth = min(2.0, 3840 / max(1, points_wide))
    return max(1.0, _RENDER_SCALE, smooth)


def window_points(title: str = "Disco Moo") -> tuple[int, int] | None:
    """The window's drawing area in points, read from macOS.

    OpenCV's getWindowImageRect reports the picture's own size on a Mac,
    not the window's, so it cannot tell when the window was resized.
    """
    try:
        from AppKit import NSApplication

        for window in NSApplication.sharedApplication().windows():
            if str(window.title()) == title:
                size = window.contentView().frame().size
                return int(size.width), int(size.height)
    except Exception:
        pass
    return None


def picture_point(pointer, frame, content, view=None) -> tuple[int, int] | None:
    """Turn a screen pointer (points, bottom-left origin) into picture pixels.

    frame is the window's (x, y) on screen, content its (width, height) in
    points, and view the picture size. Returns None outside the window.
    """
    view_w, view_h = view or (VIEW_W, VIEW_H)
    local_x = pointer[0] - frame[0]
    local_y = content[1] - (pointer[1] - frame[1])
    if not (0 <= local_x < content[0] and 0 <= local_y < content[1]):
        return None
    return int(local_x * view_w / content[0]), int(local_y * view_h / content[1])


def pointer_in_picture(title: str = "Disco Moo") -> tuple[int, int] | None:
    """Where the mouse is on the drawn picture, read from macOS."""
    try:
        from AppKit import NSApplication, NSEvent

        for window in NSApplication.sharedApplication().windows():
            if str(window.title()) == title:
                where = NSEvent.mouseLocation()
                origin = window.frame().origin
                size = window.contentView().frame().size
                return picture_point((where.x, where.y), (origin.x, origin.y), (size.width, size.height))
    except Exception:
        pass
    return None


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

    ready_w, ready_h = _pill_size(word)
    x = cam[2] - ready_w - _px(26)
    y = cam[1] + _px(24)
    pill = Image.new("RGBA", (ready_w, ready_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pill)
    _paint_pill(draw, word, (0, 0, ready_w - 1, ready_h - 1))
    pixels = np.array(pill)
    bgr = cv2.cvtColor(pixels[:, :, :3], cv2.COLOR_RGB2BGR)
    _READY_STAMPS[key] = (x, y, bgr, pixels[:, :, 3])
    return _READY_STAMPS[key]


_PILL_DOT = {
    "Ready": art.SAGE,
    "Scanning": art.SAGE_DARK,
    "Reading": art.SAGE_DARK,
    "Dancing": art.PINK,
    "Party!": art.PINK,
    "Try again": art.TERRA,
}


def _pill_size(word: str) -> tuple[int, int]:
    return int(_font(_px(24), "bold").getlength(word)) + _px(70), _px(50)


def _paint_pill(draw, word: str, box) -> None:
    """Status chip: white with an ink outline and a dot colored by what Moo is doing."""
    dot_color = _PILL_DOT.get(word, art.SAGE)
    art.sketch_rect(draw, box, (box[3] - box[1]) // 2, art.WHITE, art.INK, max(2, _px(3)), _px(1), 12)
    h = box[3] - box[1]
    dot = max(5, h // 5)
    cx, cy = box[0] + _px(26), box[1] + h // 2
    draw.ellipse((cx - dot, cy - dot, cx + dot, cy + dot), fill=dot_color, outline=art.INK, width=max(1, _px(2)))
    _centered(draw, word, (box[0] + _px(36), box[1], box[2] - _px(8), box[3]), _px(24), "bold", art.INK)


def _draw_status_pill(draw, state, cam) -> None:
    word = _STATE_WORD.get(state, "Ready")
    w, h = _pill_size(word)
    x = cam[2] - w - _px(26)
    y = cam[1] + _px(24)
    _paint_pill(draw, word, (x, y, x + w - 1, y + h - 1))


def _px(value: float) -> int:
    """Scale a 1920×1080 mockup coordinate onto the scanner window."""
    return int(round(value * VIEW_W / 1920))


_STEP_BOXES: list[tuple[int, tuple[int, int, int, int]]] = []


def step_boxes() -> list[tuple[int, tuple[int, int, int, int]]]:
    """Click targets for Task 0, Task 1, and Task 2, in that order."""
    return list(_STEP_BOXES)


# Disco Moo theme for a K-12 audience: warm cream "milk" page, cow-spot ink,
# the costume's pink ears, gold bell and red collar, plus one color per move
# so kids can match a card, the library, and the printed block at a glance.
# Farm sketchbook theme: oat paper, sage green and warm ink, with cow pink
# only on Moo and a muted terracotta only for "try again".
THEME = {
    "page": art.PAPER,
    "ink": art.INK,
    "muted": art.INK_SOFT,
    "line": art.PAPER_DARK,
    "card": art.WHITE,
    "shadow": art.PAPER_DARK,
    "spot": art.INK,
    "pink": art.PINK,
    "gold": art.SAGE,
    "gold_soft": art.SAGE_LIGHT,
    "collar": art.TERRA,
    "good": art.SAGE_DARK,
    "good_soft": art.SAGE_LIGHT,
    "bad": art.TERRA,
    "bad_soft": art.TERRA_LIGHT,
    "head": art.SAGE_DARK,
    "antennas": art.TERRA,
    "body": art.INK_SOFT,
}

# Every move block is sage, like one Scratch category. A doodle tells them apart.
MOVE_COLOR = {
    "grid_snap": art.SAGE,
    "head_tilt_roll": art.SAGE,
    "pendulum_swing": art.SAGE,
    "jackson_square": art.SAGE,
    "side_peekaboo": art.SAGE,
}

STEP_LABELS = ("Warm-up", "Challenge", "Bonus", "Finish")

_LIBRARY_OPEN = False
_LIBRARY_BUTTON: tuple[int, int, int, int] | None = None
_LIBRARY_CLOSE: tuple[int, int, int, int] | None = None
_DISPLAY_FONT = "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf"


def move_color(action_key: str) -> tuple[int, int, int]:
    return MOVE_COLOR.get(action_key, THEME["ink"])


def _tint(color, amount: float = 0.86) -> tuple[int, int, int]:
    """Mix a color toward white. 0 keeps it, 1 is white."""
    return tuple(int(c + (255 - c) * amount) for c in color)


def library_open() -> bool:
    return _LIBRARY_OPEN


def toggle_library(value: bool | None = None) -> bool:
    """Open or close the Move Library sidebar. Returns the new state."""
    global _LIBRARY_OPEN
    _LIBRARY_OPEN = (not _LIBRARY_OPEN) if value is None else bool(value)
    _VIEW_CACHE.clear()
    return _LIBRARY_OPEN


def library_boxes() -> list[tuple[str, tuple[int, int, int, int]]]:
    """Click targets for the library toggle and, when open, its close button."""
    boxes = []
    if _LIBRARY_BUTTON is not None:
        boxes.append(("toggle", _LIBRARY_BUTTON))
    if _LIBRARY_OPEN and _LIBRARY_CLOSE is not None:
        boxes.append(("close", _LIBRARY_CLOSE))
    return boxes


def _display(size: int):
    """Rounded, friendly headline face. Falls back to the bold body face."""
    key = (size, "display")
    cached = _FONTS.get(key)
    if cached is not None:
        return cached
    from PIL import ImageFont

    try:
        font = ImageFont.truetype(_DISPLAY_FONT, size)
    except (OSError, ImportError, ValueError):
        font = _font(size, "bold")
    _FONTS[key] = font
    return font


def _draw_display(draw, text, origin, size, fill) -> None:
    draw.text(origin, text, font=_display(size), fill=fill)


def _mono(size: int):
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


def _draw_code(draw, row: str, origin, size: int, ink) -> int:
    """One line of display code. The body part is colored; the numbers stay ink.

    Returns the drawn width.
    """
    font = _mono(size)
    x, y = origin
    part, dot, rest = row.partition(".")
    color = THEME.get(part, THEME["head"]) if dot else ink
    if not dot:
        draw.text((x, y), row, font=font, fill=ink)
        return int(font.getlength(row))
    draw.text((x, y), part, font=font, fill=color)
    x += int(font.getlength(part))
    tail = dot + rest
    draw.text((x, y), tail, font=font, fill=ink)
    return int(font.getlength(part + tail))


def _check(draw, box, color, width: int) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    draw.line(
        [(x0 + w * 0.18, y0 + h * 0.55), (x0 + w * 0.42, y0 + h * 0.78), (x0 + w * 0.84, y0 + h * 0.26)],
        fill=color,
        width=width,
        joint="curve",
    )


def _sparkle(draw, cx: int, cy: int, r: int, color) -> None:
    """A four-point disco sparkle."""
    t = max(1, r // 4)
    draw.polygon([(cx, cy - r), (cx + t, cy - t), (cx + r, cy), (cx + t, cy + t),
                  (cx, cy + r), (cx - t, cy + t), (cx - r, cy), (cx - t, cy - t)], fill=color)


def _page_decor(draw) -> None:
    """A few grass tufts in the margins so the page feels like a field."""
    for gx, gy, size in ((_px(850), _px(30), _px(16)), (_px(1250), _px(26), _px(12)), (VIEW_W - _px(70), _px(34), _px(16))):
        art.grass(draw, gx, gy, size, art.SAGE, max(2, _px(3)))


def _moo_logo(draw, x: int, y: int, size: int) -> None:
    """A cow-spotted disco ball: the Disco Moo mark."""
    r = size // 2
    cx, cy = x + r, y + r
    draw.ellipse((x, y, x + size, y + size), fill=(255, 255, 255), outline=THEME["ink"], width=max(2, size // 18))
    for dx, dy, sr in ((-0.32, -0.25, 0.26), (0.30, 0.18, 0.30), (-0.12, 0.42, 0.16), (0.36, -0.40, 0.13)):
        sx, sy, rr = cx + int(dx * size), cy + int(dy * size), int(sr * r * 1.3)
        draw.ellipse((sx - rr, sy - rr, sx + rr, sy + rr), fill=THEME["spot"])
    draw.ellipse((x, y, x + size, y + size), outline=THEME["ink"], width=max(2, size // 18))
    _sparkle(draw, x + size, y + size // 8, max(4, size // 5), THEME["gold"])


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
    page = THEME["page"]
    ink = THEME["ink"]
    muted = THEME["muted"]
    line = THEME["line"]
    card = THEME["card"]
    active_card = THEME["gold_soft"]
    code = THEME["head"]
    hint = THEME["collar"]
    shadow = THEME["shadow"]

    canvas = art.paper(VIEW_W, VIEW_H)
    draw = ImageDraw.Draw(canvas)
    _page_decor(draw)
    task_index = _task_index(mode)
    global _CAMERA_BOX, _CAMERA_INNER, _VIDEO_SLOTS, _SEQUENCE_BOX, _PROGRAM_VIEW, _LESSON_VIEW, _BARS
    global _LIBRARY_BUTTON, _LIBRARY_CLOSE
    _VIDEO_SLOTS = []
    _SEQUENCE_BOX = None
    _PROGRAM_VIEW = None
    _LESSON_VIEW = None
    _LIBRARY_BUTTON = None
    _LIBRARY_CLOSE = None
    _BARS = []
    pen = max(2, _px(3))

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
    art.sketch_rect(draw, (cam[0] + _px(4), cam[1] + _px(6), cam[2] + _px(4), cam[3] + _px(6)), _px(24), art.PAPER_DARK, None, 0, _px(1), 4)
    art.sketch_rect(draw, cam, _px(24), card, ink, pen, _px(1.5), 5)
    inner = (cam[0] + _px(14), cam[1] + _px(14), cam[2] - _px(14), cam[3] - _px(88))
    draw.rounded_rectangle(inner, radius=_px(16), fill=(70, 64, 58))
    _CAMERA_INNER = inner
    if frame is not None:
        shown_frame = fit_frame(frame, inner[2] - inner[0], inner[3] - inner[1])
        if shown_frame.ndim == 2:
            shown_frame = cv2.cvtColor(shown_frame, cv2.COLOR_GRAY2BGR)
        photo = Image.fromarray(cv2.cvtColor(shown_frame, cv2.COLOR_BGR2RGB))
        mask = Image.new("L", photo.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.width - 1, photo.height - 1), radius=_px(14), fill=255)
        canvas.paste(photo, (inner[0], inner[1]), mask)

    _draw_status_pill(draw, state, cam)

    button = (cam[0] + _px(16), cam[3] - _px(68), cam[2] - _px(16), cam[3] - _px(16))
    if scan_enabled:
        art.sketch_rect(draw, (button[0], button[1] + _px(6), button[2], button[3] + _px(6)), _px(26), art.SAGE_DARK, None, 0, _px(1), 6)
        art.sketch_rect(draw, button, _px(26), art.SAGE, ink, pen, _px(1.2), 7)
        _centered(draw, "Scan my blocks!", button, _px(30), "display", ink)
    else:
        art.sketch_rect(draw, button, _px(26), art.PAPER_DARK, art.INK_SOFT, pen, _px(1.2), 7)
        busy = "Moo is dancing..." if state in (AppState.RUNNING, AppState.CELEBRATING) else "Hold on..."
        _centered(draw, busy, button, _px(26), "display", art.INK_SOFT)

    title = "Disco Moo"
    title_size = _px(54)
    cow_size = _px(150)
    title_h = _px(118)
    task_top = cam[3] + _px(24)
    task_bottom = bottom - title_h - _px(6)
    if task_bottom < task_top + _px(140):
        task_bottom = bottom
        title_h = 0
    if title_h:
        row_top = task_bottom + _px(8)
        art.hills(draw, (0, row_top + _px(30), VIEW_W, VIEW_H), seed=3, tufts=False)
        for gx in (left + left_w - _px(150), left + left_w - _px(60)):
            art.grass(draw, gx, VIEW_H - _px(22), _px(18), art.SAGE_DARK, max(2, _px(3)))
        pose = {
            AppState.RUNNING: "dance",
            AppState.SHOWING_SEQUENCE: "dance",
            AppState.CELEBRATING: "party",
            AppState.ERROR: "oops",
        }.get(state, "idle")
        if pose == "idle" and any(mark in {"wrong", "extra"} for mark in marks):
            pose = "oops"
        elif pose == "idle" and marks and all(mark == "match" for mark in marks):
            pose = "party"
        mascot = art.cow(cow_size, pose)
        canvas.paste(mascot, (left + _px(6), VIEW_H - cow_size - _px(4)), mascot)
        tx = left + cow_size + _px(18)
        _draw_display(draw, title, (tx, row_top + _px(14)), title_size, ink)
        _draw(draw, "Code a dance for Moo!", (tx + _px(4), row_top + _px(74)), _px(22), "demi", ink)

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
        _library_sidebar(Image, draw, canvas)
    bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return bgr, button


def _library_sidebar(Image, draw, canvas) -> None:
    """Reachy Move Library: every block's video, name, color and code, side by side."""
    global _LIBRARY_CLOSE, _LIBRARY_BUTTON, _VIDEO_SLOTS, _SEQUENCE_BOX
    width = min(VIEW_W // 2, max(_px(560), int(VIEW_W * 0.32)))
    x0 = VIEW_W - width
    # Only the library's own clips play while it is open.
    _VIDEO_SLOTS = []
    _SEQUENCE_BOX = None
    scrim = Image.new("RGBA", (x0, VIEW_H), (38, 30, 26, 70))
    canvas.paste(scrim, (0, 0), scrim)
    canvas.paste(art.paper(width, VIEW_H), (x0, 0))
    draw.line((x0, 0, x0, VIEW_H), fill=THEME["spot"], width=max(3, _px(4)))
    header_h = _px(104)
    draw.rectangle((x0, 0, VIEW_W, header_h), fill=THEME["spot"])
    _draw_display(draw, "Moo's Move Library", (x0 + _px(28), _px(24)), _px(34), (255, 255, 255))
    _draw(draw, "Match each card to a block", (x0 + _px(30), _px(66)), _px(18), "medium", THEME["pink"])
    close = (VIEW_W - _px(84), _px(26), VIEW_W - _px(26), _px(84))
    draw.ellipse(close, fill=art.SAGE, outline=art.WHITE, width=max(2, _px(2)))
    m = _px(18)
    draw.line((close[0] + m, close[1] + m, close[2] - m, close[3] - m), fill=THEME["ink"], width=max(3, _px(5)))
    draw.line((close[2] - m, close[1] + m, close[0] + m, close[3] - m), fill=THEME["ink"], width=max(3, _px(5)))
    _LIBRARY_CLOSE = close
    _LIBRARY_BUTTON = close

    pad = _px(22)
    gap = _px(16)
    cols = 2
    top = header_h + pad
    rows = (len(MOVES) + cols - 1) // cols
    card_w = (width - pad * 2 - gap * (cols - 1)) // cols
    card_h = min(_px(300), (VIEW_H - top - pad - gap * (rows - 1)) // rows)
    for index, action in enumerate(MOVES):
        r, c = divmod(index, cols)
        cx = x0 + pad + c * (card_w + gap)
        cy = top + r * (card_h + gap)
        color = move_color(action.action_key)
        box = (cx, cy, cx + card_w, cy + card_h)
        art.sketch_rect(draw, (box[0] + _px(4), box[1] + _px(6), box[2] + _px(4), box[3] + _px(6)), _px(18), art.PAPER_DARK, None, 0, _px(1), 70 + index)
        art.sketch_rect(draw, box, _px(18), art.WHITE, art.INK, max(2, _px(3)), _px(1.2), 80 + index)
        name_y = cy + card_h - _px(84)
        well = (cx + _px(14), cy + _px(24), cx + card_w - _px(14), name_y - _px(6))
        draw.rounded_rectangle(well, radius=_px(12), fill=art.SAGE_LIGHT)
        if well[3] - well[1] > 16:
            _VIDEO_SLOTS.append((action.action_key, well))
        icon = _px(28)
        art.move_icon(draw, action.action_key, (cx + _px(16), name_y, cx + _px(16) + icon, name_y + icon), art.INK, max(2, _px(3)))
        _draw_display(draw, action.label, (cx + _px(16) + icon + _px(8), name_y), _px(24), art.INK)
        code_y = name_y + _px(32)
        for row in _move_lines(action)[:2]:
            _draw_code(draw, _short_code(row, card_w - _px(30), _px(14)), (cx + _px(16), code_y), _px(14), THEME["muted"])
            code_y += _px(20)


def _short_code(row: str, width: int, size: int) -> str:
    font = _mono(size)
    if font.getlength(row) <= width:
        return row
    while row and font.getlength(row + "…") > width:
        row = row[:-1]
    return row + "…"


def _sketch_card(draw, box, seed: int) -> None:
    """White paper card with a soft offset shadow and a shaky ink outline."""
    x0, y0, x1, y1 = box
    art.sketch_rect(draw, (x0 + _px(5), y0 + _px(7), x1 + _px(5), y1 + _px(7)), _px(24), art.PAPER_DARK, None, 0, _px(1), seed + 1)
    art.sketch_rect(draw, box, _px(24), art.WHITE, art.INK, max(2, _px(3)), _px(1.4), seed)


def _shadow_card(draw, box, radius, shadow) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle((x0, y0 + 3, x1, y1 + 3), radius=radius, fill=shadow)


def _stepper(draw, x, y, width, task_index, ink, muted, line) -> None:
    """Task names are buttons. Finish stays a label."""
    global _STEP_BOXES
    labels = STEP_LABELS
    font = _font(_px(21), "bold")
    pad_x = _px(18)
    pill_h = _px(42)
    badge = pill_h - _px(12)
    widths = [int(font.getlength(label)) + pad_x * 2 + badge + _px(8) for label in labels]
    gaps = 3
    line_w = max(12, (width - sum(widths)) // gaps)
    cursor = x
    boxes: list[tuple[int, tuple[int, int, int, int]]] = []
    for index, label in enumerate(labels):
        box = (cursor, y, cursor + widths[index], y + pill_h)
        active = index == task_index
        done = index < task_index
        pen = max(2, _px(3))
        if index < 3:
            fill = art.SAGE if active else art.WHITE
            art.sketch_rect(draw, box, pill_h // 2, fill, ink if active else art.INK_SOFT, pen if active else max(2, _px(2)), _px(1), 20 + index)
            text_color = ink
            boxes.append((index, box))
        else:
            art.sketch_rect(draw, box, pill_h // 2, THEME["page"], art.INK_SOFT, max(2, _px(2)), _px(1), 24)
            text_color = muted
        bx = box[0] + _px(6)
        by = box[1] + _px(6)
        bbox = (bx, by, bx + badge, by + badge)
        if done:
            draw.ellipse(bbox, fill=art.SAGE_DARK)
            _check(draw, bbox, art.WHITE, max(2, _px(3)))
        elif index == 3:
            draw.ellipse(bbox, fill=art.PAPER_DARK, outline=art.INK_SOFT, width=max(1, _px(2)))
            _sparkle(draw, (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2, badge // 3, art.INK_SOFT)
        else:
            draw.ellipse(bbox, fill=art.WHITE if active else art.PAPER_DARK, outline=ink if active else None, width=max(1, _px(2)))
            _centered(draw, str(index), bbox, _px(16), "bold", ink)
        _centered(draw, label, (bbox[2] + _px(4), box[1], box[2] - _px(10), box[3]), _px(21), "bold", text_color)
        cursor += widths[index]
        if index < gaps:
            mid = y + pill_h // 2
            if index < task_index:
                draw.line((cursor + _px(8), mid, cursor + line_w - _px(8), mid), fill=art.SAGE_DARK, width=pen)
            else:
                dash = _px(10)
                dx = cursor + _px(8)
                while dx < cursor + line_w - _px(8):
                    draw.line((dx, mid, min(dx + dash, cursor + line_w - _px(8)), mid), fill=art.INK_SOFT, width=max(2, _px(2)))
                    dx += dash * 2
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
    global _SEQUENCE_BOX, _LESSON_VIEW
    lines = {
        0: (
            "Make up your own dance! Stack any blocks in any order.",
            "Press Scan and watch Moo dance. The top block goes first.",
        ),
        1: (
            "Watch Moo's dance, then stack your blocks in the same order.",
            "Press Scan to check. Stuck? Open the Move Library.",
        ),
        2: (
            "Read Moo's program, then build it with your blocks.",
            "Press Scan to check your order.",
        ),
    }[task_index]
    bottom = max(max_bottom, y + _px(160))
    box = (x, y, x + width, bottom)
    _sketch_card(draw, box, 31)
    chip = ("Warm-up", "Challenge", "Bonus")[task_index]
    _draw_display(draw, "Your Mission", (x + _px(22), y + _px(14)), _px(26), ink)
    chip_w = int(_font(_px(16), "bold").getlength(chip)) + _px(28)
    chip_x = x + _px(22) + int(_display(_px(26)).getlength("Your Mission")) + _px(14)
    chip_box = (chip_x, y + _px(16), chip_x + chip_w, y + _px(46))
    art.sketch_rect(draw, chip_box, _px(15), art.SAGE_LIGHT, art.INK, max(2, _px(2)), _px(0.8), 33)
    _centered(draw, chip, chip_box, _px(16), "bold", ink)

    content_w = max(1, width - _px(52))
    body = _font(_px(24), "medium")
    wrapped: list[str] = []
    for line_text in lines:
        wrapped.extend(_wrap_px(line_text, body, content_w))
    lesson = _lesson_lines() if task_index == 2 else []
    line_h = max(1, _px(18))
    text_h = _px(4) + len(wrapped) * _px(33) + _px(8)
    music_h = _px(148)
    view_top = y + _px(52)
    floor = bottom - _px(14)
    music_y = max(view_top, floor - music_h)
    view_bottom = music_y - _px(10)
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
        _draw(tile_draw, row, (0, cursor), _px(24), "medium", ink)
        cursor += _px(33)
    cursor += _px(8)
    local_well = None
    if task_index == 1:
        vx = max(0, (content_w - video_w) // 2)
        local_well = (vx, cursor, vx + video_w, cursor + video_h)
        tile_draw.rounded_rectangle(local_well, radius=_px(16), fill=THEME["gold_soft"], outline=THEME["gold"], width=max(2, _px(3)))
        cursor += video_h + _px(12)
    for row in lesson:
        if row and row[0].isdigit():
            _draw(tile_draw, row, (0, cursor), _px(15), "bold", ink)
        elif row:
            _draw_code(tile_draw, row, (_px(16), cursor), _px(14), muted)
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
    art.sketch_rect(draw, box, _px(18), art.PAPER, art.INK, max(2, _px(2)), _px(1), 51)
    _draw(draw, (title or "Music"), (x + _px(16), y + _px(10)), _px(17), "bold", art.INK)
    clock = f"{_clock(elapsed)} / {_clock(duration)}"
    clock_w = int(_font(_px(14), "bold").getlength(clock))
    _draw(draw, clock, (x + width - clock_w - _px(16), y + _px(12)), _px(14), "bold", art.INK)
    _draw(draw, subtitle, (x + _px(16), y + _px(34)), _px(14), "medium", art.INK_SOFT)
    wave_left = x + _px(16)
    wave_right = x + width - _px(16)
    mid = y + _px(64)
    gap = max(3, _px(4))
    played_until = wave_left + int((wave_right - wave_left) * fraction)
    index = 0
    bar_x = wave_left
    while bar_x < wave_right:
        bar_h = _px(6 + ((index * 17) % 18))
        color = art.SAGE_DARK if bar_x <= played_until else art.SAGE_LIGHT
        draw.line((bar_x, mid - bar_h // 2, bar_x, mid + bar_h // 2), fill=color, width=max(1, _px(2)))
        bar_x += gap
        index += 1
    track = (wave_left, y + _px(84), wave_right, y + _px(90))
    draw.rounded_rectangle(track, radius=_px(3), fill=art.PAPER_DARK)
    if fraction > 0:
        fill_x = track[0] + max(_px(8), int((track[2] - track[0]) * fraction))
        draw.rounded_rectangle((track[0], track[1], min(track[2], fill_x), track[3]), radius=_px(3), fill=art.SAGE_DARK)
        knob = min(track[2], fill_x)
        knob_y = (track[1] + track[3]) // 2
        radius = _px(5)
        draw.ellipse((knob - radius, knob_y - radius, knob + radius, knob_y + radius), fill=art.INK)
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
            fill=art.SAGE if filled else art.WHITE,
            outline=art.INK,
            width=max(1, _px(2)),
        )
        _centered(draw, label, box, _px(14), "bold", art.INK)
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
    global _PROGRAM_VIEW, _VIDEO_SLOTS, _LIBRARY_BUTTON
    bottom = max(bottom, y + _px(120))
    notice = _program_notice(message)
    notice_rows = _wrap_px(notice, _font(_px(22), "bold"), width - _px(84)) if notice else []
    box = (x, y, x + width, bottom)
    _sketch_card(draw, box, 41)
    _draw_display(draw, "Moo’s Program", (x + _px(22), y + _px(16)), _px(28), ink)

    # Body-part legend: the same colors as the code on each card.
    lx = x + _px(22) + int(_display(_px(28)).getlength("Moo’s Program")) + _px(24)
    for part in ("head", "antennas"):
        dot = _px(8)
        cy = y + _px(32)
        draw.ellipse((lx, cy - dot, lx + dot * 2, cy + dot), fill=THEME[part])
        _draw(draw, part, (lx + dot * 2 + _px(8), cy - _px(13)), _px(19), "demi", THEME[part])
        lx += dot * 2 + _px(8) + int(_font(_px(19), "demi").getlength(part)) + _px(20)

    label = "Move Library"
    lib_w = int(_font(_px(20), "bold").getlength(label)) + _px(66)
    lib = (x + width - lib_w - _px(18), y + _px(12), x + width - _px(18), y + _px(56))
    art.sketch_rect(draw, lib, _px(22), art.SAGE_LIGHT, art.INK, max(2, _px(3)), _px(1), 43)
    bars_x = lib[0] + _px(18)
    for k in range(3):
        by = lib[1] + _px(14) + k * _px(8)
        draw.rounded_rectangle((bars_x, by, bars_x + _px(20), by + _px(3)), radius=_px(2), fill=art.INK)
    _centered(draw, label, (bars_x + _px(26), lib[1], lib[2] - _px(10), lib[3]), _px(20), "bold", art.INK)
    _LIBRARY_BUTTON = lib

    cursor = y + _px(70)
    if notice_rows:
        color = _notice_color(notice, ink)
        soft = THEME["good_soft"] if color == (18, 122, 58) else THEME["bad_soft"] if color == (176, 42, 42) else THEME["gold_soft"]
        color = THEME["good"] if color == (18, 122, 58) else THEME["bad"] if color == (176, 42, 42) else ink
        rows = notice_rows[:3]
        banner = (x + _px(21), cursor, x + width - _px(21), cursor + len(rows) * _px(30) + _px(20))
        art.sketch_rect(draw, banner, _px(16), soft, color, max(2, _px(2)), _px(1), 45)
        ty = cursor + _px(10)
        for row in rows:
            _draw(draw, row, (x + _px(40), ty), _px(22), "bold", color)
            ty += _px(30)
        cursor = banner[3] + _px(12)
    view_top = cursor
    view_bottom = bottom - _px(14)
    _PROGRAM_VIEW = (x, y, x + width, bottom)
    if view_bottom - view_top < _px(40):
        return
    if not steps:
        _empty_program(draw, (x + _px(21), cursor, x + width - _px(30), view_bottom), ink, muted)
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
    card_h = _px(164)
    gap = 0
    viewport = view_bottom - view_top
    scroll = program_scroll(len(steps), current, viewport, card_h, gap, _SCROLL_NUDGE)
    card_w = width - _px(42)
    video_w = min(_px(150), max(_px(84), card_w // 5))
    notch_h = _px(12)
    num_d = _px(56)
    text_x = _px(24) + num_d + _px(18)
    text_w = card_w - video_w - text_x - _px(28)
    pen = max(2, _px(3))
    from PIL import Image as PilImage, ImageDraw as PilDraw

    for index, step in enumerate(steps):
        row_y = view_top + index * (card_h + gap) - scroll
        if row_y + card_h + notch_h <= view_top or row_y >= view_bottom:
            continue
        mark = marks[index] if index < len(marks) else ""
        running = current == index
        if hide_names:
            fill, edge = art.PAPER_DARK, art.INK
        elif mark in {"wrong", "extra"}:
            fill, edge = art.TERRA_LIGHT, art.TERRA
        else:
            fill, edge = art.SAGE, art.INK
        tile = PilImage.new("RGBA", (card_w, card_h + notch_h + pen), (0, 0, 0, 0))
        tile_draw = PilDraw.Draw(tile)
        shape = art.block_points(
            (pen, pen, card_w - pen, card_h - pen // 2), _px(14), _px(40), _px(36), notch_h,
            bottom_bump=True, top_notch=index > 0,
        )
        art.sketch(tile_draw, shape, fill + (255,), edge + (255,), max(pen, _px(5)) if running or mark in {"wrong", "extra"} else pen,
                   _px(1.0), 60 + index)

        # Step number in a white oval, like a Scratch number input.
        nb = (_px(24), (card_h - num_d) // 2, _px(24) + num_d, (card_h + num_d) // 2)
        tile_draw.ellipse(nb, fill=art.WHITE, outline=art.INK, width=pen)
        _centered(tile_draw, str(index + 1), nb, _px(32), "display", art.INK)

        title = f"Step {index + 1}" if hide_names else step.label
        icon = _px(34)
        title_x = text_x
        if not hide_names:
            art.move_icon(tile_draw, step.action_key, (text_x, _px(14), text_x + icon, _px(14) + icon), art.INK, max(2, _px(3)))
            title_x += icon + _px(10)
        _draw_display(tile_draw, title, (title_x, _px(14)), _px(28), art.INK)
        tag = {"match": "Right!", "wrong": "Try another move", "extra": "Extra block"}.get(mark, "")
        if running and not tag:
            tag = "Dancing now"
        if tag:
            good = mark == "match"
            bad = mark in {"wrong", "extra"}
            tag_fill = art.TERRA if bad else art.WHITE
            tag_ink = art.WHITE if bad else art.INK
            tag_w = int(_font(_px(18), "bold").getlength(tag)) + _px(30) + (_px(26) if good else 0)
            tx1 = card_w - video_w - _px(26)
            tag_box = (tx1 - tag_w, _px(16), tx1, _px(52))
            tile_draw.rounded_rectangle(tag_box, radius=_px(18), fill=tag_fill, outline=art.INK, width=max(2, _px(2)))
            label_x0 = tag_box[0] + _px(8)
            if good:
                _check(tile_draw, (tag_box[0] + _px(10), tag_box[1] + _px(6), tag_box[0] + _px(34), tag_box[3] - _px(6)),
                       art.SAGE_DARK, max(2, _px(4)))
                label_x0 += _px(24)
            _centered(tile_draw, tag, (label_x0, tag_box[1], tag_box[2] - _px(8), tag_box[3]), _px(18), "bold", tag_ink)
        if hide_names:
            _draw(tile_draw, "Which move is this? Match it with a block.", (text_x, _px(70)), _px(21), "medium", art.INK)
        else:
            wrapped = _wrap_px(step.description, _font(_px(18), "medium"), text_w - _px(20))
            if wrapped:
                detail = wrapped[0] + ("…" if len(wrapped) > 1 else "")
                _draw(tile_draw, detail, (text_x, _px(56)), _px(18), "medium", art.INK)
            field = (text_x - _px(6), _px(84), text_x + text_w, card_h - _px(14))
            tile_draw.rounded_rectangle(field, radius=_px(12), fill=art.WHITE, outline=art.INK, width=max(1, _px(2)))
            code_y = field[1] + _px(7)
            for row in _move_lines(step)[:2]:
                _draw_code(tile_draw, _short_code(row, text_w - _px(16), _px(18)), (text_x + _px(6), code_y), _px(18), art.INK)
                code_y += _px(25)
        well = (card_w - video_w - _px(14), _px(14), card_w - _px(14), card_h - _px(14))
        tile_draw.rounded_rectangle(well, radius=_px(14), fill=art.WHITE, outline=art.INK, width=max(1, _px(2)))
        src_top = max(0, view_top - row_y)
        src_bot = min(tile.height, view_bottom - row_y)
        if src_bot > src_top:
            piece = tile.crop((0, src_top, card_w, src_bot))
            canvas.paste(piece, (x + _px(21), row_y + src_top), piece)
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


def _empty_program(draw, box, ink, muted) -> None:
    """Before the first scan: three faded blocks snapped together, and how to start."""
    x0, y0, x1, y1 = box
    brick_w, brick_h = _px(170), _px(56)
    notch = _px(9)
    bx = x0 + _px(30)
    by = y0 + _px(26)
    for index in range(3):
        top = by + index * brick_h
        shape = art.block_points((bx, top, bx + brick_w, top + brick_h), _px(10), _px(24), _px(22), notch,
                                 bottom_bump=True, top_notch=index > 0)
        art.sketch(draw, shape, art.SAGE_LIGHT, art.INK_SOFT, max(2, _px(2)), _px(0.8), 90 + index)
        _centered(draw, str(index + 1), (bx, top, bx + brick_w, top + brick_h), _px(26), "display", art.INK_SOFT)
    tx = bx + brick_w + _px(40)
    _draw_display(draw, "Nothing here yet!", (tx, by), _px(34), ink)
    for k, row in enumerate((
        "1.  Stack your blocks. The top block is step 1.",
        "2.  Turn the stack so Moo's camera sees every block.",
        "3.  Press the green Scan button.",
    )):
        _draw(draw, row, (tx, by + _px(56) + k * _px(36)), _px(22), "medium", muted)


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
    if text.startswith("Step ") and text[5:].strip().isdigit():
        return ""
    return text


def _lesson_lines() -> list[str]:
    """Every step of Task 2, including the whole motion sample."""
    lines: list[str] = []
    for index, key in enumerate(TASK2_TARGET, start=1):
        action = BY_KEY[key]
        lines.append(f"{index}. {action.label}")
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

    inter = Path.home() / "Library" / "Fonts" / _INTER.get(weight, "Inter-Regular.otf")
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
    draw.text(origin, text, font=font, fill=fill)


def _centered(draw, text: str, box, size: int, weight: str, fill) -> None:
    font = _display(size) if weight == "display" else _font(size, weight)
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
        if _RENDER_SCALE:
            # The picture is drawn larger than the window, so map the pointer ourselves.
            mapped = pointer_in_picture()
            if mapped is not None:
                x, y = mapped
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
        for _action, (x0, y0, x1, y1) in library_boxes():
            if x0 <= x < x1 and y0 <= y < y1:
                toggle_library()
                return
        if library_open():
            toggle_library(False)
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
        scale = render_scale(width)
        set_view_size(int(width * scale), int(height * scale))
        print(f"Drawing at {VIEW_W}x{VIEW_H} pixels ({scale:g}x the window) for a sharp picture.", flush=True)
        cv2.setMouseCallback(title, self._on_mouse)
        self._wheel_monitor = install_wheel_monitor()
        print(
            "Disco Moo is open. Click Warm-up, Challenge, or Bonus, or press 0, 1, or 2. "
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
                points = window_points(title)
                if points is not None and points[0] >= 640 and points[1] >= 480:
                    scale = render_scale(points[0])
                    set_view_size(int(points[0] * scale), int(points[1] * scale))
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
