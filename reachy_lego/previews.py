"""Muted, user-controlled previews for the five dance moves.

Clips stream from the official move-preview dataset. They are not copied
into this project: that dataset does not publish a reuse license.
"""

from __future__ import annotations

import cv2

from reachy_lego.block_library import MOVES, BlockAction


class PreviewPlayer:
    """Play one block's preview. Video only; the clip is never given a soundtrack."""

    def __init__(self) -> None:
        self.index = 0
        self.playing = False
        self.frame = None
        self.note = "Press V to play this preview. Sound stays off."
        self._url: str | None = None
        self._capture = None

    @property
    def action(self) -> BlockAction:
        return MOVES[self.index]

    def step(self, delta: int) -> None:
        self.index = (self.index + delta) % len(MOVES)
        self._close_capture()
        self.frame = None
        self.playing = False
        self.note = self._idle_note()

    def follow(self, action_key: str) -> None:
        """Move the preview to the block that is executing, when playback is on."""
        if not self.playing:
            return
        for index, action in enumerate(MOVES):
            if action.action_key == action_key and index != self.index:
                self.index = index
                self._close_capture()
                self.frame = None
                self._open()
                return

    def toggle(self) -> None:
        self.playing = not self.playing
        if not self.playing:
            self.note = "Preview paused. Press V to play. Sound stays off."
            return
        self._open()

    def read(self):
        """Return the latest preview frame, or None when there is nothing to show."""
        if not self.playing or self._capture is None:
            return self.frame
        ok, frame = self._capture.read()
        if not ok:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._capture.read()
        if ok:
            self.frame = frame
            self.note = ""
        else:
            self.note = f"Preview could not be loaded for {self.action.label}."
            self.playing = False
        return self.frame

    def close(self) -> None:
        self._close_capture()

    def _idle_note(self) -> str:
        if self.action.preview_url is None:
            return f"No official preview for {self.action.label}. The block still runs on Reachy."
        return "Press V to play this preview. Sound stays off."

    def _open(self) -> None:
        url = self.action.preview_url
        if not url:
            self.note = self._idle_note()
            self.playing = False
            return
        if self._capture is not None and self._url == url:
            self.note = ""
            return
        self._close_capture()
        capture = cv2.VideoCapture(url)
        if not capture.isOpened():
            self.note = f"Preview could not be loaded for {self.action.label}."
            self.playing = False
            return
        self._capture = capture
        self._url = url
        self.note = ""

    def _close_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._url = None
