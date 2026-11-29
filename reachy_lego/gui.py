"""Tkinter window for the LEGO action scanner."""

from __future__ import annotations

import base64
import queue
import threading

try:
    import tkinter as tk
except ModuleNotFoundError:
    tk = None

import cv2
import numpy as np

from reachy_lego.block_library import BlockAction
from reachy_lego.frames import fit_frame
from reachy_lego.game import Session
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
            self.program.insert("end", "The scanned sequence will appear here.")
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

    def _clear_program(self) -> None:
        self._marks = ()
        self._hide_names = False
        self._write_program(())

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
    """Use the OpenCV window when Tk is missing or too old to paint the layout.

    Apple's Tk 8.5 paints native buttons and leaves every other widget blank.
    """
    if tk is None:
        return True
    return tk.TkVersion < 8.6


VIEW_W = 960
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
_FONT_INDEX = {"heavy": 8, "bold": 0, "demi": 2, "medium": 5, "regular": 7}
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
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Draw Disco Moo as one picture: title, camera, program, and Scan."""
    try:
        from PIL import Image, ImageDraw
    except ModuleNotFoundError:
        return _compose_basic(
            state, message, mode, frame, steps, current, recorded, scan_enabled, marks, hide_names
        )
    return _compose_stage(
        Image, ImageDraw, state, message, mode, frame, steps, current, recorded, scan_enabled, marks, hide_names
    )


def _compose_stage(
    Image, ImageDraw, state, message, mode, frame, steps, current, recorded, scan_enabled, marks, hide_names
):
    pad = 22
    header_h = 78
    message_h = 78
    camera_h = PREVIEW_H
    sequence_h = 214
    button_h = 78
    gap = 14
    height = pad + header_h + gap + message_h + gap + camera_h + gap + sequence_h + button_h + 16
    canvas = Image.new("RGB", (VIEW_W, height), _CREAM)
    draw = ImageDraw.Draw(canvas)
    _spots(draw, height)

    y = pad
    _logo(draw, 28, y + 8)
    _draw(draw, "Disco Moo", (84, y + 6), 34, "heavy", _INK)
    _draw(draw, _pretty_mode(mode), (86, y + 46), 15, "medium", _MUTED)
    word = _STATE_WORD[state]
    pill_w = int(_font(15, "bold").getlength(word)) + 28
    _pill(draw, VIEW_W - pad - pill_w, y + 22, pill_w, 32, _STATE_COLOR[state], word, (255, 250, 242))

    y += header_h + gap
    card = _STATE_COLOR[state] if state == AppState.ERROR else _CARD
    if state == AppState.CELEBRATING:
        card = (245, 236, 250)
    elif state in (AppState.RUNNING, AppState.SCANNING, AppState.SHOWING_SEQUENCE):
        card = _GOLD_SOFT
    _card(draw, pad, y, VIEW_W - pad, y + message_h, 18, card)
    draw.rounded_rectangle((pad, y + 14, pad + 6, y + message_h - 14), radius=3, fill=_STATE_COLOR[state])
    shown = message or "Stack the blocks, then press Scan."
    replay = ""
    if "Replays left:" in shown:
        shown, _, replay = shown.partition("Replays left:")
        shown = shown.strip(" .")
        count = replay.strip(" .")
        replay = f"{count} replay" if count == "1" else f"{count} replays"
    if shown in {"", "Disco Moo"}:
        shown = "Stack the blocks, then press Scan."
    replay_w = int(_font(13, "bold").getlength(replay)) + 22 if replay else 0
    lines = _wrap_px(shown, _font(20, "demi"), VIEW_W - pad * 2 - 48 - replay_w)[:2]
    text_h = len(lines) * 26
    text_y = y + (message_h - text_h) // 2 - 2
    for index, line in enumerate(lines):
        _draw(draw, line, (pad + 24, text_y + index * 26), 20, "demi", _INK)
    if replay:
        _pill(
            draw,
            VIEW_W - pad - 16 - replay_w,
            y + (message_h - 28) // 2,
            replay_w,
            28,
            _INK,
            replay,
            _CREAM,
            13,
        )

    y += message_h + gap
    _card(draw, pad, y, VIEW_W - pad, y + camera_h, 22, _WALNUT)
    inner = (pad + 10, y + 10, VIEW_W - pad - 10, y + camera_h - 10)
    if frame is not None:
        shown_frame = fit_frame(frame, inner[2] - inner[0], inner[3] - inner[1])
        if shown_frame.ndim == 2:
            shown_frame = cv2.cvtColor(shown_frame, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(shown_frame, cv2.COLOR_BGR2RGB)
        photo = Image.fromarray(rgb)
        px = inner[0] + (inner[2] - inner[0] - photo.width) // 2
        py = inner[1] + (inner[3] - inner[1] - photo.height) // 2
        mask = Image.new("L", photo.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, photo.width - 1, photo.height - 1), radius=16, fill=255)
        canvas.paste(photo, (px, py), mask)
    else:
        _centered(draw, "Waiting for Moo's camera", (inner[0], inner[1], inner[2], inner[3]), 22, "medium", (236, 226, 210))
    if state == AppState.SCANNING:
        _pill(draw, pad + 22, y + 22, 148, 32, _GOLD, "Reading stack", _INK)

    y += camera_h + gap
    _card(draw, pad, y, VIEW_W - pad, y + sequence_h, 18, _CARD)
    title = "Watch the steps" if hide_names else "Moo's program"
    _draw(draw, title, (pad + 18, y + 14), 13, "bold", _MUTED)
    if hide_names and steps:
        _step_chips(draw, steps, current, pad + 18, y + 48, VIEW_W - pad * 2 - 36)
    elif not steps:
        _centered(
            draw,
            "The stack will show up here, top block first.",
            (pad, y + 36, VIEW_W - pad, y + sequence_h - 8),
            18,
            "medium",
            _MUTED,
        )
    else:
        _program_rows(draw, steps, current, marks, pad + 16, y + 42, VIEW_W - pad * 2 - 32)
    y += sequence_h
    if state == AppState.SCANNING:
        label, fill, ink = "Scanning", _GOLD, _INK
    elif scan_enabled:
        label, fill, ink = "Scan", _INK, (246, 239, 228)
    else:
        label, fill, ink = "Please wait", (214, 204, 190), _MUTED
    button_w, button_px = 280, 52
    x0 = (VIEW_W - button_w) // 2
    y0 = y + (button_h - button_px) // 2
    x1, y1 = x0 + button_w, y0 + button_px
    draw.rounded_rectangle((x0, y0 + 3, x1, y1 + 3), radius=26, fill=_SHADOW)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=26, fill=fill)
    _centered(draw, label, (x0, y0, x1, y1), 22, "bold", ink)

    bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
    return bgr, (x0, y0, x1, y1)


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


def _pretty_mode(mode: str) -> str:
    dry = mode.startswith("Dry run")
    version = part = hint = ""
    for piece in (item.strip() for item in mode.split("·")):
        piece = piece.removeprefix("Dry run").strip(" ·")
        if not piece:
            continue
        if piece.startswith("V1"):
            version = "Version 1"
        elif piece.startswith("V2"):
            version = "Version 2"
        elif piece in _PART_WORD:
            part = _PART_WORD[piece]
        else:
            hint = piece
    text = "   ·   ".join(item for item in (version, part, hint) if item)
    return f"Dry run   ·   {text}" if dry else text


def _font(size: int, weight: str):
    key = (size, weight)
    cached = _FONTS.get(key)
    if cached is not None:
        return cached
    from PIL import ImageFont

    try:
        font = ImageFont.truetype(_FONT_PATH, size, index=_FONT_INDEX[weight])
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

        try:
            font = ImageFont.truetype(_MONO_PATH, size)
        except (OSError, ImportError, ValueError):
            font = _font(size, "regular")
        _FONTS[key] = font
    draw.text(origin, text, font=font, fill=fill)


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
    if window._worker_running or not key:
        return
    action = window.session.press(key)
    if action == "scan":
        window._on_scan()
        return
    if action == "refresh":
        window._clear_program()
        window._say(window.session.screen())
        return
    if action == "demo":
        reason = window.session.begin_demo()
        if reason:
            window._say(reason)
            return
        steps = window.session.part.actions
        window.session.record_show("demo", window.session.part.screen)
        window._launch(lambda on_update: run_demo(window.motion, steps, on_update))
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
        window._launch(lambda on_update: run_demo(window.motion, steps, on_update, start))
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
        self._scan_click = False
        self.state_log: list[AppState] = [self.state]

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

    def _on_mouse(self, event, x, y, _flags, _param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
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
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, self._on_mouse)
        print("Disco Moo is open. S scans. 1 or 2 picks the version. ] next part. R replays. Esc closes.", flush=True)
        seen = False
        try:
            while not self._closed:
                self._drain()
                if self._scan_click:
                    self._scan_click = False
                    self._on_scan()
                frame = self._preview()
                if frame is None and self.source.error() and self.state != AppState.SCANNING:
                    self._message = self.source.error()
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
                )
                cv2.imshow(title, image)
                key = cv2.waitKey(30)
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


def launch_gui(source, motion, dry_run: bool, camera_ready: bool, startup_message: str = "") -> None:
    if needs_drawn_window():
        DrawnWindow(source, motion, dry_run, camera_ready, startup_message).run()
        return
    app = LegoApp(source, motion, dry_run, camera_ready, startup_message)
    app.mainloop()
