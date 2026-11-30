"""Map registry action keys to short, fixed Reachy Mini moves.

Direction signs are taken from the course helpers already used with this
SDK, not from a guess:

- ``move_head`` documents yaw+ as turn left and pitch+ as look down
  (lab3 ``common.py``).
- The lab 1 greeting uses that same positive-yaw-is-left sign for body yaw.
- ``goto_target`` antennas are ``[right_angle, left_angle]`` in radians.

Body yaw is commanded on its own. Automatic body yaw is turned off at
connect time so a head look does not drag the body, matching the lab 2
choreography note. Angles stay inside the lab 2 conservative caps
(head 18°, antennas 0.50 rad, body yaw 0.20 rad), which are well inside
the SDK limits of pitch/roll ±40°, relative yaw ±65°, and body yaw ±160°.

Each goto uses a duration of at least 0.5 s and blocks until the SDK
reports the move finished. The celebration is a fixed pose sequence,
not a student action key.
"""

from __future__ import annotations

# Commanded poses. Caps match the lab 2 conservative limits.
HEAD_YAW_DEG = 18.0
NOD_PITCH_DEG = 12.0
ANTENNA_RAD = 0.40
BODY_TWIST_RAD = 0.18
MOVE_SECONDS = 0.5

HEAD_YAW_CAP_DEG = 18.0
HEAD_PITCH_CAP_DEG = 18.0
HEAD_ROLL_CAP_DEG = 10.0
TILT_ROLL_DEG = 8.0
ANTENNA_CAP_RAD = 0.50
BODY_YAW_CAP_RAD = 0.20


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _head_pose(yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0):
    from reachy_mini.utils import create_head_pose

    return create_head_pose(
        yaw=_clamp(yaw, HEAD_YAW_CAP_DEG),
        pitch=_clamp(pitch, HEAD_PITCH_CAP_DEG),
        roll=_clamp(roll, HEAD_ROLL_CAP_DEG),
        degrees=True,
    )


class ReachyMotion:
    """Registry action keys to predefined moves.

    Each key plays one move from the official dances library with
    ``RecordedMoves`` and ``play_move``.
    """

    def __init__(self, mini):
        self._mini = mini
        self._library = None

    def perform(self, action_key: str) -> None:
        try:
            handler = ACTION_HANDLERS[action_key]
        except KeyError as exc:
            raise KeyError(f"unknown action key {action_key}") from exc
        handler(self)

    def play_library_move(self, move_id: str) -> None:
        """Play one dances-library move by its official id. Blocks until it finishes."""
        if self._library is None:
            from reachy_mini.motion.recorded_move import RecordedMoves

            from reachy_lego.block_library import DANCE_LIBRARY

            self._library = RecordedMoves(DANCE_LIBRARY)
        move = self._library.get(move_id)
        self._mini.play_move(move, initial_goto_duration=0.5, sound=False)

    def _goto(
        self,
        yaw: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        antennas: tuple[float, float] = (0.0, 0.0),
        body_yaw: float = 0.0,
        duration: float = MOVE_SECONDS,
    ) -> None:
        # goto_target waits until the move finishes (duration + 1 s timeout).
        self._mini.goto_target(
            head=_head_pose(yaw, pitch, roll),
            antennas=[
                _clamp(antennas[0], ANTENNA_CAP_RAD),
                _clamp(antennas[1], ANTENNA_CAP_RAD),
            ],
            body_yaw=_clamp(body_yaw, BODY_YAW_CAP_RAD),
            duration=max(0.5, float(duration)),
        )

    def look_left(self) -> None:
        self._goto(yaw=HEAD_YAW_DEG)
        self._goto(yaw=0.0)

    def look_right(self) -> None:
        self._goto(yaw=-HEAD_YAW_DEG)
        self._goto(yaw=0.0)

    def nod(self) -> None:
        """One nod: down, then back. A second nod is a second block."""
        self._goto(pitch=NOD_PITCH_DEG)
        self._goto(pitch=0.0)

    def look_up(self) -> None:
        # pitch+ looks down, so looking up is the negative pitch.
        self._goto(pitch=-NOD_PITCH_DEG)
        self._goto(pitch=0.0)

    def look_down(self) -> None:
        self._goto(pitch=NOD_PITCH_DEG)
        self._goto(pitch=0.0)

    def tilt_left(self) -> None:
        """Lean toward the robot's left shoulder, then back.

        roll+ is the left lean, in the same right-handed frame as yaw+ = left.
        """
        self._goto(roll=TILT_ROLL_DEG)
        self._goto(roll=0.0)

    def tilt_right(self) -> None:
        self._goto(roll=-TILT_ROLL_DEG)
        self._goto(roll=0.0)

    def bounce(self) -> None:
        """A small hop: up, down, then back to neutral."""
        self._goto(pitch=-NOD_PITCH_DEG)
        self._goto(pitch=NOD_PITCH_DEG)
        self._goto(pitch=0.0)

    def shake_head(self) -> None:
        self._goto(yaw=HEAD_YAW_DEG)
        self._goto(yaw=-HEAD_YAW_DEG)
        self._goto(yaw=HEAD_YAW_DEG)
        self._goto(yaw=0.0)

    def wiggle_antennas(self) -> None:
        # SDK order is [right, left].
        self._goto(antennas=(ANTENNA_RAD, -ANTENNA_RAD))
        self._goto(antennas=(-ANTENNA_RAD, ANTENNA_RAD))
        self._goto(antennas=(0.0, 0.0))

    def body_twist_left(self) -> None:
        self._goto(body_yaw=BODY_TWIST_RAD)
        self._goto(body_yaw=0.0)

    def body_twist_right(self) -> None:
        self._goto(body_yaw=-BODY_TWIST_RAD)
        self._goto(body_yaw=0.0)

    def celebrate(self) -> None:
        """Short reward. Not dispatched through an action key."""
        self.reward()

    def oops(self) -> None:
        """Antennas droop, then Moo returns to neutral."""
        self._goto(antennas=(-0.35, -0.35), pitch=4.0)
        self._goto()

    def reward(self) -> None:
        """About eight seconds. Plays only when a dance matches."""
        self._routine(3)

    def finale(self) -> None:
        """About fifteen seconds, for the last dance of the session."""
        self._routine(6)

    def intro_dance(self) -> None:
        """About ten seconds, when the group sits down."""
        self._routine(4)

    def intro_voice(self) -> None:
        """Head and antennas move while the intro clip plays."""
        self._goto(yaw=HEAD_YAW_DEG, antennas=(ANTENNA_RAD, -ANTENNA_RAD))
        self._goto(yaw=-HEAD_YAW_DEG, antennas=(-ANTENNA_RAD, ANTENNA_RAD))
        self._goto(pitch=NOD_PITCH_DEG)
        self._goto()

    def _routine(self, cycles: int) -> None:
        """Five poses per cycle, each at least 0.5 s, so a cycle is about 2.5 s."""
        motif = (
            {"yaw": HEAD_YAW_DEG, "antennas": (ANTENNA_RAD, -ANTENNA_RAD)},
            {"yaw": -HEAD_YAW_DEG, "antennas": (-ANTENNA_RAD, ANTENNA_RAD), "pitch": NOD_PITCH_DEG},
            {"body_yaw": BODY_TWIST_RAD},
            {"body_yaw": -BODY_TWIST_RAD, "pitch": -NOD_PITCH_DEG},
            {},
        )
        for _ in range(cycles):
            for pose in motif:
                self._goto(**pose)


def _library_handler(move_id: str):
    def play(motion: ReachyMotion) -> None:
        motion.play_library_move(move_id)

    return play


ACTION_HANDLERS = {
    "head_tilt_roll": _library_handler("head_tilt_roll"),
    "grid_snap": _library_handler("grid_snap"),
    "jackson_square": _library_handler("jackson_square"),
    "pendulum_swing": _library_handler("pendulum_swing"),
    "side_peekaboo": _library_handler("side_peekaboo"),
}
