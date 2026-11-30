"""Action-block registry for the Reachy dance blocks.

This module is the only source of marker IDs, student-facing labels,
display syntax, and action keys. Detection, marker sheets, and the
Reachy adapter all read from here. The syntax strings are shown to
students; nothing in this project evaluates them.

Five official dances are each printed on two marker IDs. Both IDs play
the same move.
"""

from __future__ import annotations

from dataclasses import dataclass


# IDs 10–19 are entries in this dictionary, not a separate code.
ARUCO_DICTIONARY = "DICT_6X6_250"
DANCE_LIBRARY = "pollen-robotics/reachy-mini-dances-library"

# Official gallery previews, confirmed as files in
# tfrere/reachy-mini-move-previews under pollen-robotics--reachy-mini-dances-library.
# That dataset has no stated license, so these URLs are referenced and not copied into the repo.
PREVIEW_PREFIX = (
    "https://huggingface.co/datasets/tfrere/reachy-mini-move-previews/resolve/main/"
    "pollen-robotics--reachy-mini-dances-library/"
)


def dance_preview_url(move_id: str) -> str:
    """Return the verified preview clip for one dance-library move."""
    return f"{PREVIEW_PREFIX}{move_id}.mp4"


def _sample(head: str, antennas: str, yaw: str = "0") -> str:
    """Display-only sample of one recorded pose. Never evaluated."""
    return f"head.move({head})\nantennas.move({antennas})\nbody.move(yaw={yaw})"


@dataclass(frozen=True)
class BlockAction:
    """One printed action block."""

    marker_id: int
    label: str
    syntax: str
    action_key: str
    library_move: str | None = None
    preview_url: str | None = None
    description: str = ""
    motion_code: str = ""
    sample_note: str = ""


def _dance(
    marker_id: int,
    label: str,
    move_id: str,
    description: str,
    motion_code: str,
    sample_note: str,
) -> BlockAction:
    syntax = motion_code.splitlines()[0]
    return BlockAction(
        marker_id,
        label,
        syntax,
        move_id,
        move_id,
        dance_preview_url(move_id),
        description,
        motion_code,
        sample_note,
    )


# Pose numbers are rounded from pollen-robotics/reachy-mini-dances-library.
# Antenna order in that recording is [right, left]; the display names each side.
# Body yaw is 0 throughout these five recordings.
_EAR = _sample("roll=15", "left=0.785, right=-0.785")
_GRID = _sample("pitch=20, yaw=20", "left=-0.119, right=-0.119")
_RECT = _sample("roll=-6.9, y=0.035, z=0.015", "left=0.461, right=-0.461")
_SWING = _sample("roll=-25", "left=-0.785, right=0.785")
_PEEK = _sample("pitch=20, y=0.015, z=-0.020", "left=0.010, right=0.010")

_EAR_TEXT = "Reachy rolls its head from side to side, bringing one ear toward a shoulder and then the other."
_GRID_TEXT = "Reachy snaps from pose to pose in sharp steps, like landing on squares."
_RECT_TEXT = "Reachy traces a rectangle with its head. At each corner it gives a sharp twitch."
_SWING_TEXT = "Reachy swings its head in a smooth side-to-side arc, like a pendulum."
_PEEK_TEXT = "Reachy hides, then peeks out to one side, then hides and peeks to the other side."

BLOCK_ACTIONS: tuple[BlockAction, ...] = (
    _dance(10, "Ear to shoulder", "head_tilt_roll", _EAR_TEXT, _EAR, "Sample at 1.06 s, ear toward one shoulder."),
    _dance(11, "Ear to shoulder", "head_tilt_roll", _EAR_TEXT, _EAR, "Sample at 1.06 s, ear toward one shoulder."),
    _dance(12, "Grid snap", "grid_snap", _GRID_TEXT, _GRID, "Sample at 0.00 s, one snapped pose."),
    _dance(13, "Grid snap", "grid_snap", _GRID_TEXT, _GRID, "Sample at 0.00 s, one snapped pose."),
    _dance(14, "Rectangle", "jackson_square", _RECT_TEXT, _RECT, "Sample at 0.80 s, one corner of the rectangle."),
    _dance(15, "Rectangle", "jackson_square", _RECT_TEXT, _RECT, "Sample at 0.80 s, one corner of the rectangle."),
    _dance(16, "Pendulum", "pendulum_swing", _SWING_TEXT, _SWING, "Sample at 1.32 s, one side of the swing."),
    _dance(17, "Pendulum", "pendulum_swing", _SWING_TEXT, _SWING, "Sample at 1.32 s, one side of the swing."),
    _dance(18, "Peekaboo", "side_peekaboo", _PEEK_TEXT, _PEEK, "Sample at 0.80 s, one peek."),
    _dance(19, "Peekaboo", "side_peekaboo", _PEEK_TEXT, _PEEK, "Sample at 0.80 s, one peek."),
)


def _index(actions: tuple[BlockAction, ...]) -> tuple[dict[int, BlockAction], dict[str, BlockAction]]:
    by_id: dict[int, BlockAction] = {}
    by_key: dict[str, BlockAction] = {}
    for action in actions:
        if action.marker_id in by_id:
            raise ValueError(f"duplicate marker id {action.marker_id}")
        by_id[action.marker_id] = action
        # Two marker IDs share one move. The first ID is the representative.
        by_key.setdefault(action.action_key, action)
    return by_id, by_key


BY_ID, BY_KEY = _index(BLOCK_ACTIONS)
MOVES: tuple[BlockAction, ...] = tuple(BY_KEY[key] for key in dict.fromkeys(action.action_key for action in BLOCK_ACTIONS))


def marker_ids_for(action_key: str) -> tuple[int, ...]:
    """Every printed ID that plays this move."""
    return tuple(action.marker_id for action in BLOCK_ACTIONS if action.action_key == action_key)


def filename_for(action: BlockAction) -> str:
    """Printable PNG name, for example ``12_grid_snap.png``."""
    return f"{action.marker_id}_{action.action_key}.png"
