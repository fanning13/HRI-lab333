"""Stand-in for Reachy. The same action keys run, and the robot stays still.

Each call prints the move and waits about as long as the real pose sequence,
so the Disco Moo window can be rehearsed from the laptop camera.
"""

from __future__ import annotations

import time

from reachy_lego.block_library import BY_KEY


# Seconds, matching the scanner's pose timing: most moves ~1s, reward ~8s,
# opening dance ~10s, final dance ~15s.
_MOVE_SECONDS = 1.0
_OOPS_SECONDS = 1.0
_REWARD_SECONDS = 8.0
_FINALE_SECONDS = 15.0
_INTRO_SECONDS = 10.0
_VOICE_SECONDS = 4.0


class LaptopMotion:
    """Prints each Disco Moo command and holds long enough for the UI to show it."""

    def __init__(self, fast: bool = False):
        self.fast = fast
        self.performed: list[str] = []
        self.celebrations = 0
        self.oopses = 0
        self.finales = 0
        self.intros = 0

    def perform(self, action_key: str) -> None:
        action = BY_KEY.get(action_key)
        if action is None:
            label, syntax = action_key, ""
        else:
            label, syntax = action.label, action.syntax
        self._hold(_MOVE_SECONDS, f"Simulated  {label:<18}  {syntax}")
        self.performed.append(action_key)

    def celebrate(self) -> None:
        self.reward()

    def reward(self) -> None:
        self._hold(_REWARD_SECONDS, "Simulated  reward dance, about 8 seconds")
        self.celebrations += 1

    def finale(self) -> None:
        self._hold(_FINALE_SECONDS, "Simulated  final dance, about 15 seconds")
        self.finales += 1

    def oops(self) -> None:
        self._hold(_OOPS_SECONDS, "Simulated  oops, antennas droop")
        self.oopses += 1

    def intro_dance(self) -> None:
        self._hold(_INTRO_SECONDS, "Simulated  opening dance, about 10 seconds")
        self.intros += 1

    def intro_voice(self) -> None:
        self._hold(_VOICE_SECONDS, "Simulated  intro, head and antennas")
        self.intros += 1

    def _hold(self, seconds: float, line: str) -> None:
        print(line, flush=True)
        time.sleep(0.2 if self.fast else seconds)
