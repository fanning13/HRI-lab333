"""Disco Moo parts, comparison, hints, and the session log.

The scanner still reads a stack from top to bottom and plays those
action keys. This module decides which dance is on screen, whether the
stack matches it, and which sentence the laptop shows.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from reachy_lego.block_library import BY_KEY, BlockAction


LOG_PATH = Path(__file__).resolve().parent / "logs" / "disco_moo.csv"

# Spoken-style clues. They point at the kind of move without naming it.
_CLUE = {
    "look_left": "Moo looked somewhere{after}. Which way?",
    "look_right": "Moo looked somewhere{after}. Which way?",
    "look_up": "Moo tipped its head{after}. Up or down?",
    "look_down": "Moo tipped its head{after}. Up or down?",
    "nod": "Did Moo nod or shake its head?",
    "shake_head": "Did Moo nod or shake its head?",
    "tilt_left": "Moo tilted its head toward a shoulder. Which one?",
    "tilt_right": "Moo tilted its head toward a shoulder. Which one?",
    "wiggle_antennas": "Moo moved its antennas{after}.",
    "body_twist_left": "Moo turned its body{after}. Which way?",
    "body_twist_right": "Moo turned its body{after}. Which way?",
    "bounce": "Moo's head hopped{after}.",
}
_GERUND = {
    "look_left": "looking left",
    "look_right": "looking right",
    "look_up": "looking up",
    "look_down": "looking down",
    "nod": "nodding",
    "shake_head": "shaking its head",
    "tilt_left": "tilting left",
    "tilt_right": "tilting right",
    "wiggle_antennas": "wiggling its antennas",
    "body_twist_left": "twisting left",
    "body_twist_right": "twisting right",
    "bounce": "bouncing",
}

DEMO_LIMIT = 3
EMOTION_LIMIT = 4


@dataclass(frozen=True)
class Part:
    """One screen in a version."""

    key: str
    screen: str
    target: tuple[str, ...] | None
    compares: bool
    max_blocks: int | None
    final_reward: bool

    @property
    def actions(self) -> tuple[BlockAction, ...]:
        if self.target is None:
            return ()
        return tuple(BY_KEY[key] for key in self.target)


VERSIONS: dict[str, tuple[Part, ...]] = {
    "1": (
        Part("intro", "Disco Moo", None, False, None, False),
        Part(
            "dance1",
            "Dance 1: Copy Moo's dance!",
            ("nod", "look_left", "wiggle_antennas"),
            True,
            None,
            False,
        ),
        Part(
            "dance2",
            "Dance 2: Moo's big dance!",
            ("look_up", "body_twist_right", "tilt_left", "shake_head", "bounce"),
            True,
            None,
            True,
        ),
    ),
    "2": (
        Part("intro", "Disco Moo", None, False, None, False),
        Part(
            "memory",
            "Memory dance: Copy Moo's dance!",
            ("look_left", "nod", "body_twist_right", "wiggle_antennas"),
            True,
            None,
            False,
        ),
        Part("emotion", "Show Moo's feelings!", None, False, EMOTION_LIMIT, False),
    ),
}


@dataclass(frozen=True)
class Plan:
    """What to do after a stack has been read."""

    ending: str
    message: str
    marks: tuple[str, ...]
    matched: bool | None
    event: str
    first_wrong: int | None
    blocked: bool = False


def _clue(action_key: str, previous: str | None) -> str:
    after = f" after {_GERUND[previous]}" if previous else ""
    template = _CLUE.get(action_key, "That step is a different move.")
    return template.format(after=after)


def encouraging_hint(target: tuple[str, ...], first: int | None, scanned_len: int) -> str:
    """Name the first wrong step and give a clue, not the block name."""
    if first is None:
        return ""
    if first >= len(target):
        return "So close! That dance has fewer moves. Take off the extra blocks."
    if first >= scanned_len:
        return f"So close! The dance still has step {first + 1}."
    perfect = first
    if perfect >= 2:
        lead = f"Steps 1 to {perfect} are perfect! "
    else:
        lead = "So close! "
    previous = target[first - 1] if first else None
    return f"{lead}Step {first + 1} is different. {_clue(target[first], previous)}"


def neutral_notice(first: int | None) -> str:
    if first is None:
        return "The sequence does not match the dance."
    return f"Step {first + 1} does not match the dance."


def judge(part: Part, steps: tuple[BlockAction, ...], hint_style: str, emotion_successes: int) -> Plan:
    """Compare a stack with the current part. Does not move the robot."""
    keys = tuple(step.action_key for step in steps)
    if part.max_blocks is not None and len(steps) > part.max_blocks:
        return Plan(
            "none",
            f"Use up to {part.max_blocks} blocks. Take one off and scan again. Moo will stay still.",
            (),
            None,
            "rule",
            None,
            True,
        )
    if not part.compares or part.target is None:
        ending = "final" if part.key == "emotion" and emotion_successes >= 1 else "reward"
        if part.key != "emotion":
            ending = "none"
        message = "Moo showed that feeling!" if part.key == "emotion" else "Moo danced that stack."
        event = "match" if part.key == "emotion" else "played"
        matched = True if part.key == "emotion" else None
        return Plan(ending, message, tuple("" for _ in steps), matched, event, None)

    marks: list[str] = []
    first: int | None = None
    for index, key in enumerate(keys):
        if index >= len(part.target):
            marks.append("extra")
            if first is None:
                first = index
        elif key == part.target[index]:
            marks.append("match")
        else:
            marks.append("wrong")
            if first is None:
                first = index
    if len(keys) < len(part.target) and first is None:
        first = len(keys)
    matched = keys == part.target
    if matched:
        ending = "final" if part.final_reward else "reward"
        title = part.screen.split(":")[0]
        return Plan(ending, f"{title} complete!", tuple(marks), True, "match", None)
    hint = encouraging_hint(part.target, first, len(keys)) if hint_style == "encouraging" else neutral_notice(first)
    return Plan("oops", hint, tuple(marks), False, "mismatch", first)


class Session:
    """Version, part, hint style, replay count, and the CSV log."""

    def __init__(self) -> None:
        self.version = "1"
        self.part_index = 0
        self.hint_style = "encouraging"
        self.replays = 0
        self.last_wrong: int | None = None
        self.emotion_successes = 0

    @property
    def parts(self) -> tuple[Part, ...]:
        return VERSIONS[self.version]

    @property
    def part(self) -> Part:
        return self.parts[self.part_index]

    def summary(self) -> str:
        hint = "Encouraging" if self.hint_style == "encouraging" else "Neutral"
        name = {"1": "Memory", "2": "Memory + emotion"}[self.version]
        return f"V{self.version} {name} · {self.part.key} · {hint}"

    def screen(self) -> str:
        extra = ""
        if self.part.target is not None:
            shown = self.replays
            extra = f"  Replays left: {max(0, DEMO_LIMIT - shown)}."
        return self.part.screen + extra

    def _enter(self, index: int) -> None:
        self.part_index = index
        self.replays = 0
        self.last_wrong = None
        self.emotion_successes = 0

    def press(self, key: str) -> str:
        """Apply one facilitator key. Return the action the window should run."""
        key = key.lower()
        if key == "1":
            self.version = "1"
            self._enter(0)
            return "refresh"
        if key == "2":
            self.version = "2"
            self._enter(0)
            return "refresh"
        if key in ("]", "n"):
            self._enter(min(self.part_index + 1, len(self.parts) - 1))
            return "refresh"
        if key in ("[", "b"):
            self._enter(max(self.part_index - 1, 0))
            return "refresh"
        if key == "h":
            self.hint_style = "neutral" if self.hint_style == "encouraging" else "encouraging"
            return "refresh"
        if key == "r":
            return "demo"
        if key == "p":
            return "partial"
        if key == "i":
            return "intro"
        if key == "f":
            return "finale"
        if key in ("s", " "):
            return "scan"
        return "none"

    def begin_demo(self) -> str | None:
        """Reserve one replay. Return an error sentence, or None when it may start."""
        if self.part.target is None:
            return "This part has no dance to copy."
        if self.replays >= DEMO_LIMIT:
            return "Moo already showed this dance 3 times."
        self.replays += 1
        return None

    def plan(self, steps: tuple[BlockAction, ...]) -> Plan:
        return judge(self.part, steps, self.hint_style, self.emotion_successes)

    def record(self, plan: Plan, steps: tuple[BlockAction, ...], completed: bool) -> None:
        """Write one row. Scan failures are a different event from a mismatch."""
        if completed and plan.ending in {"reward", "final"} and self.part.key == "emotion":
            self.emotion_successes += 1
        self.last_wrong = plan.first_wrong
        self._write(
            plan.event if completed or plan.blocked else "motion_fail",
            ",".join(step.action_key for step in steps),
            "" if self.part.target is None else ",".join(self.part.target),
            "" if plan.matched is None else str(plan.matched).lower(),
            plan.message,
        )

    def record_failure(self, message: str) -> None:
        self._write("scan_fail", "", "" if self.part.target is None else ",".join(self.part.target), "", message)

    def record_show(self, event: str, detail: str) -> None:
        target = "" if self.part.target is None else ",".join(self.part.target)
        self._write(event, "", target, "", detail)

    def _write(self, event: str, sequence: str, target: str, matched: str, detail: str) -> None:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        new = not LOG_PATH.exists()
        with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(
                    ["time", "version", "part", "hint_style", "event", "sequence", "target", "matched", "detail"]
                )
            writer.writerow(
                [
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    self.version,
                    self.part.key,
                    self.hint_style,
                    event,
                    sequence,
                    target,
                    matched,
                    detail,
                ]
            )
