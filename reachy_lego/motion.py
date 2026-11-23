"""Movement interface used by the scanner.

The real Reachy adapter and the dry-run recorder both implement
``perform`` and ``celebrate``. Student syntax is not an input.
"""

from __future__ import annotations

import time
from typing import Protocol


class Motion(Protocol):
    def perform(self, action_key: str) -> None:
        """Run one registry action key."""

    def celebrate(self) -> None:
        """Reward dance. Not a student block. Only after a match."""

    def oops(self) -> None:
        """Short droop after a dance that does not match."""

    def reward(self) -> None:
        """About eight seconds after a successful dance."""

    def finale(self) -> None:
        """About fifteen seconds at the end of the session."""

    def intro_dance(self) -> None:
        """About ten seconds when the group sits down."""

    def intro_voice(self) -> None:
        """Head and antenna movement under the intro voice clip."""


class RecordingMotion:
    """Dry-run recorder. Stores action keys and does not move hardware."""

    def __init__(self, pause_s: float = 0.0, fail_on: int | None = None):
        self.pause_s = pause_s
        self.fail_on = fail_on
        self.performed: list[str] = []
        self.celebrations = 0
        self.oopses = 0
        self.finales = 0
        self.intros = 0

    def perform(self, action_key: str) -> None:
        if self.fail_on is not None and len(self.performed) == self.fail_on:
            raise RuntimeError("movement failed")
        if self.pause_s:
            time.sleep(self.pause_s)
        self.performed.append(action_key)

    def celebrate(self) -> None:
        self.reward()

    def reward(self) -> None:
        if self.pause_s:
            time.sleep(self.pause_s)
        self.celebrations += 1

    def finale(self) -> None:
        if self.pause_s:
            time.sleep(self.pause_s)
        self.finales += 1

    def oops(self) -> None:
        if self.pause_s:
            time.sleep(self.pause_s)
        self.oopses += 1

    def intro_dance(self) -> None:
        if self.pause_s:
            time.sleep(self.pause_s)
        self.intros += 1

    def intro_voice(self) -> None:
        if self.pause_s:
            time.sleep(self.pause_s)
        self.intros += 1


class DisabledMotion:
    """Used when Reachy never connected. Any call is a connection error."""

    def perform(self, action_key: str) -> None:
        raise RuntimeError("Reachy is not connected")

    def celebrate(self) -> None:
        raise RuntimeError("Reachy is not connected")

    def reward(self) -> None:
        raise RuntimeError("Reachy is not connected")

    def finale(self) -> None:
        raise RuntimeError("Reachy is not connected")

    def oops(self) -> None:
        raise RuntimeError("Reachy is not connected")

    def intro_dance(self) -> None:
        raise RuntimeError("Reachy is not connected")

    def intro_voice(self) -> None:
        raise RuntimeError("Reachy is not connected")
