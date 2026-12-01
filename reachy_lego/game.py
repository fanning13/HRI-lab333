"""Learning tasks, comparison, hints, and the session log.

The scanner reads a stack from top to bottom and plays those action
keys. This module decides which task is on screen, whether the stack
matches it, and which sentence the laptop shows.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from reachy_lego.block_library import BY_KEY, BlockAction


LOG_PATH = Path(__file__).resolve().parent / "logs" / "disco_moo.csv"

# Spoken-style clues. They point at the kind of move without naming the block.
_CLUE = {
    "head_tilt_roll": "Moo rolled its head toward a shoulder{after}.",
    "grid_snap": "Moo snapped from one pose to the next{after}.",
    "jackson_square": "Moo traced a rectangle and twitched at a corner{after}.",
    "pendulum_swing": "Moo swung its head like a pendulum{after}.",
    "side_peekaboo": "Moo hid and then peeked to the side{after}.",
}
_GERUND = {
    "head_tilt_roll": "rolling its head",
    "grid_snap": "snapping poses",
    "jackson_square": "tracing a rectangle",
    "pendulum_swing": "swinging like a pendulum",
    "side_peekaboo": "playing peekaboo",
}

# The top block in the stack is step 1. Either marker of a pair counts.
# Short moves are 1.88s. Rectangle and Peekaboo are 5.04s.
# Task 1 plays one clip at a time, with no name on the card. Peekaboo
# stops at 4.32s so the five clips last exactly 15s.
TASK1_TARGET = (
    "grid_snap",
    "head_tilt_roll",
    "pendulum_swing",
    "jackson_square",
    "side_peekaboo",
)
# Task 2 plays the five moves, then the same five again. The joined timing
# cuts the last 1.44s of Peekaboo so the dance lasts exactly 30s.
TASK2_TARGET = (
    "head_tilt_roll",
    "grid_snap",
    "jackson_square",
    "pendulum_swing",
    "side_peekaboo",
    "head_tilt_roll",
    "grid_snap",
    "jackson_square",
    "pendulum_swing",
    "side_peekaboo",
)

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

    @property
    def snippet(self) -> str:
        """Instructional syntax for Task 2. Display only; never evaluate it."""
        if self.key != "task2" or not self.target:
            return ""
        return "\n".join(BY_KEY[key].syntax for key in self.target)


TASKS: tuple[Part, ...] = (
    Part(
        "task0",
        "Make up your own dance! Pick any blocks and put them in any order. Scan your program, then watch Reachy dance",
        None,
        False,
        None,
        False,
    ),
    Part(
        "task1",
        "Watch Reachy perform some moves. Then build the same sequence with your blocks and scan it. Check the order before you run it!",
        TASK1_TARGET,
        True,
        None,
        False,
    ),
    Part(
        "task2",
        "Watch Reachy perform some moves. Then build the same sequence with your blocks and scan it. Check the order before you run it!",
        TASK2_TARGET,
        True,
        None,
        False,
    ),
)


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
        lead = ""
    previous = target[first - 1] if first else None
    return (
        f"That's not the right order. {lead}Step {first + 1} is different. "
        f"{_clue(target[first], previous)} Scan again to try."
    )


def neutral_notice(first: int | None) -> str:
    if first is None:
        return "That's not the right order. Scan again to try."
    return f"That's not the right order. Step {first + 1} does not match the dance. Scan again to try."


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
        return Plan(
            "none",
            "Played from the top block down.",
            tuple("" for _ in steps),
            None,
            "played",
            None,
        )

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
        title = "Task 1" if part.key == "task1" else "Task 2"
        return Plan("none", f"{title} complete! That is the right order.", tuple(marks), True, "match", None)
    hint = encouraging_hint(part.target, first, len(keys)) if hint_style == "encouraging" else neutral_notice(first)
    return Plan("oops", hint, tuple(marks), False, "mismatch", first)


class Session:
    """Task, hint style, replay count, and the CSV log."""

    def __init__(self) -> None:
        self.part_index = 0
        self.hint_style = "encouraging"
        self.replays = 0
        self.last_wrong: int | None = None
        self.emotion_successes = 0

    @property
    def parts(self) -> tuple[Part, ...]:
        return TASKS

    @property
    def part(self) -> Part:
        return self.parts[self.part_index]

    def summary(self) -> str:
        hint = "Encouraging" if self.hint_style == "encouraging" else "Neutral"
        names = {"task0": "Freestyle", "task1": "Reverse", "task2": "Program"}
        return f"Task {self.part_index} · {names[self.part.key]} · {hint}"

    def screen(self) -> str:
        from reachy_lego.audio import missing_music_message

        extra = ""
        if self.part.target is not None:
            extra = f"  Replays left: {max(0, DEMO_LIMIT - self.replays)}."
        missing = missing_music_message(self.part.key)
        if missing:
            extra += "  " + missing
        return self.part.screen + extra

    def _enter(self, index: int) -> None:
        self.part_index = index
        self.replays = 0
        self.last_wrong = None
        self.emotion_successes = 0

    def press(self, key: str) -> str:
        """Apply one facilitator key. Return the action the window should run."""
        key = key.lower()
        if key in {"0", "1", "2"}:
            self._enter(int(key))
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
                    str(self.part_index),
                    self.part.key,
                    self.hint_style,
                    event,
                    sequence,
                    target,
                    matched,
                    detail,
                ]
            )
