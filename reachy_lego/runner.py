"""Scan policy: validate the full sequence, then move. A reward follows a match."""

from __future__ import annotations

import enum
from dataclasses import dataclass

import time

from reachy_lego.audio import play_clip, play_task_music
from reachy_lego.block_library import BlockAction
from reachy_lego.detection import MarkerHit, detect_markers, highlight_markers
from reachy_lego.game import Plan, Session
from reachy_lego.motion import RecordingMotion
from reachy_lego.sequence import resolve_hits


class AppState(enum.Enum):
    READY = "READY"
    SCANNING = "SCANNING"
    SHOWING_SEQUENCE = "SHOWING_SEQUENCE"
    RUNNING = "RUNNING"
    CELEBRATING = "CELEBRATING"
    ERROR = "ERROR"


BUSY_STATES = {
    AppState.SCANNING,
    AppState.SHOWING_SEQUENCE,
    AppState.RUNNING,
    AppState.CELEBRATING,
}


def scan_allowed(state: AppState, camera_ready: bool) -> bool:
    """Scan is available on Ready and Error, and only with a frame source."""
    return camera_ready and state not in BUSY_STATES


@dataclass
class Analysis:
    ok: bool
    message: str
    steps: tuple[BlockAction, ...]
    hits: tuple[MarkerHit, ...]
    annotated: object


@dataclass
class RunUpdate:
    state: AppState
    message: str = ""
    steps: tuple[BlockAction, ...] = ()
    current_index: int | None = None
    annotated: object = None
    performed: tuple[str, ...] = ()
    celebrated: bool = False
    marks: tuple[str, ...] = ()
    hide_names: bool = False


def analyze_frame(frame) -> Analysis:
    """Detect and resolve one frame. Does not call a movement handler."""
    if frame is None:
        return Analysis(
            False,
            "The camera did not return a frame. Scan again when a picture is visible.",
            (),
            (),
            None,
        )
    hits = detect_markers(frame)
    annotated = highlight_markers(frame, hits)
    resolved = resolve_hits(hits)
    return Analysis(resolved.ok, resolved.message, resolved.steps, tuple(hits), annotated)


def _emit(on_update, update: RunUpdate) -> RunUpdate:
    if on_update is not None:
        on_update(update)
    return update


def _open_plan(steps: tuple[BlockAction, ...]) -> Plan:
    """Play the stack and stop. Used when no Disco Moo session is attached."""
    return Plan("none", "Moo danced that stack.", tuple("" for _ in steps), None, "played", None)


def _play_ending(motion, ending: str) -> None:
    if ending == "oops":
        motion.oops()
    elif ending == "reward":
        play_clip("reward")
        motion.reward()
    elif ending == "final":
        play_clip("final")
        motion.finale()


def perform_sequence(
    analysis: Analysis, motion, on_update=None, plan: Plan | None = None, part_key: str = ""
) -> RunUpdate:
    """Play a sequence that has already been accepted.

    A rejected analysis returns before any movement. A movement error
    stops the rest of the sequence and skips the ending.
    """
    if plan is None:
        plan = _open_plan(analysis.steps)
    if not analysis.ok or plan.blocked:
        return _emit(
            on_update,
            RunUpdate(AppState.ERROR, analysis.message or plan.message, annotated=analysis.annotated),
        )

    steps = analysis.steps
    if part_key and isinstance(motion, RecordingMotion):
        part_key = ""
    if part_key:
        note = play_task_music(part_key)
        if note:
            plan = Plan(plan.ending, f"{plan.message} {note}".strip(), plan.marks, plan.matched, plan.event, plan.first_wrong, plan.blocked)
    return _play_accepted(analysis, motion, on_update, plan, steps)


def _play_accepted(analysis: Analysis, motion, on_update, plan: Plan, steps) -> RunUpdate:
    _emit(
        on_update,
        RunUpdate(
            AppState.SHOWING_SEQUENCE,
            "",
            steps,
            None,
            analysis.annotated,
            (),
        ),
    )
    performed: list[str] = []
    for index, step in enumerate(steps):
        _emit(
            on_update,
            RunUpdate(
                AppState.RUNNING,
                "",
                steps,
                index,
                analysis.annotated,
                tuple(performed),
            ),
        )
        try:
            motion.perform(step.action_key)
        except Exception as exc:
            return _emit(
                on_update,
                RunUpdate(
                    AppState.ERROR,
                    f"Reachy stopped before the sequence finished: {exc}",
                    steps,
                    index,
                    analysis.annotated,
                    tuple(performed),
                    False,
                ),
            )
        performed.append(step.action_key)

    if plan.ending == "none":
        return _emit(
            on_update,
            RunUpdate(
                AppState.READY,
                plan.message,
                steps,
                None,
                analysis.annotated,
                tuple(performed),
                False,
                plan.marks,
            ),
        )
    _emit(
        on_update,
        RunUpdate(
            AppState.CELEBRATING,
            plan.message,
            steps,
            None,
            analysis.annotated,
            tuple(performed),
            False,
            plan.marks,
        ),
    )
    try:
        _play_ending(motion, plan.ending)
    except Exception as exc:
        return _emit(
            on_update,
            RunUpdate(
                AppState.ERROR,
                f"The ending did not finish: {exc}",
                steps,
                None,
                analysis.annotated,
                tuple(performed),
                False,
                plan.marks,
            ),
        )
    return _emit(
        on_update,
        RunUpdate(
            AppState.READY,
            plan.message,
            steps,
            None,
            analysis.annotated,
            tuple(performed),
            plan.ending in {"reward", "final"},
            plan.marks,
        ),
    )


def run_frame(frame, motion, on_update=None, session: Session | None = None) -> RunUpdate:
    """Analyze one frame and move only when every marker is a known action."""
    _emit(on_update, RunUpdate(AppState.SCANNING, "Scanning the stack."))
    try:
        analysis = analyze_frame(frame)
    except Exception as exc:
        if session is not None:
            session.record_failure(str(exc))
        return _emit(
            on_update,
            RunUpdate(AppState.ERROR, f"Could not read the markers: {exc}"),
        )
    if not analysis.ok:
        if session is not None:
            session.record_failure(analysis.message)
        return _emit(
            on_update,
            RunUpdate(AppState.ERROR, analysis.message, annotated=analysis.annotated),
        )
    plan = session.plan(analysis.steps) if session is not None else _open_plan(analysis.steps)
    if plan.blocked:
        if session is not None:
            session.record(plan, analysis.steps, False)
        return _emit(
            on_update,
            RunUpdate(AppState.ERROR, plan.message, analysis.steps, None, analysis.annotated, (), False, plan.marks),
        )
    part_key = session.part.key if session is not None else ""
    result = perform_sequence(analysis, motion, on_update, plan, part_key)
    if session is not None:
        session.record(plan, analysis.steps, result.state == AppState.READY)
    return result


def _step_line(count: int) -> str:
    return " ... ".join(f"Step {index}" for index in range(1, count + 1))


def run_demo(
    motion, steps: tuple[BlockAction, ...], on_update=None, start_index: int = 0, part_key: str = ""
) -> RunUpdate:
    """Play the target slowly. The screen shows step numbers, not move names."""
    if not steps:
        return _emit(on_update, RunUpdate(AppState.READY, "This part has no dance to copy."))
    if part_key and isinstance(motion, RecordingMotion):
        part_key = ""
    if part_key:
        play_task_music(part_key)
    message = _step_line(len(steps))
    _emit(
        on_update,
        RunUpdate(AppState.SHOWING_SEQUENCE, message, steps, None, None, (), False, (), True),
    )
    for index, step in enumerate(steps):
        if index < start_index:
            continue
        _emit(
            on_update,
            RunUpdate(AppState.RUNNING, message, steps, index, None, (), False, (), True),
        )
        try:
            motion.perform(step.action_key)
        except Exception as exc:
            return _emit(
                on_update,
                RunUpdate(AppState.ERROR, f"The demo stopped: {exc}", steps, index, None, (), False, (), True),
            )
        time.sleep(1.0)
    return _emit(
        on_update,
        RunUpdate(AppState.READY, message, steps, None, None, (), False, (), True),
    )


def run_intro(motion, on_update=None) -> RunUpdate:
    """Opening dance, then the intro movement under the voice clip."""
    _emit(on_update, RunUpdate(AppState.CELEBRATING, "Moo is dancing."))
    try:
        play_clip("opening")
        motion.intro_dance()
        play_clip("intro")
        _emit(on_update, RunUpdate(AppState.RUNNING, "Hi, I'm Moo. Can you be my programmers today?"))
        motion.intro_voice()
    except Exception as exc:
        return _emit(on_update, RunUpdate(AppState.ERROR, f"The intro stopped: {exc}"))
    return _emit(on_update, RunUpdate(AppState.READY, "Disco Moo. Stack the blocks, then press Scan."))


def run_finale(motion, on_update=None) -> RunUpdate:
    """The long ending dance, including when time runs out."""
    _emit(on_update, RunUpdate(AppState.CELEBRATING, "You did it! Give it up for Moo."))
    try:
        play_clip("final")
        motion.finale()
    except Exception as exc:
        return _emit(on_update, RunUpdate(AppState.ERROR, f"The final dance stopped: {exc}"))
    return _emit(on_update, RunUpdate(AppState.READY, "You did it! Give it up for Moo."))
