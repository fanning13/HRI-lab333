"""Strandbeest leg: stop, clockwise, and counterclockwise.

One crank motor drives the leg. Clockwise walks it one way, counterclockwise
walks it the other way, and stop lets the crank rest. Reversing always stops
first so the motor does not slam from one direction into the other.

Wiring for an H-bridge such as an L298N or TB6612, Raspberry Pi BCM pins:

    IN1  GPIO 17   clockwise input
    IN2  GPIO 27   counterclockwise input
    EN   GPIO 22   enable, held high while turning

If the leg walks backward when you ask for clockwise, swap IN1 and IN2.

On a laptop the script simulates the motor and prints each command. On a Pi,
pass --hardware.

    python strandbeest_leg.py
    python strandbeest_leg.py clockwise --seconds 2
    python strandbeest_leg.py --hardware
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Protocol


STOP = "stop"
CLOCKWISE = "clockwise"
COUNTERCLOCKWISE = "counterclockwise"

# Pause between opposite directions so the crank can settle.
REVERSE_PAUSE_S = 0.08


class PinPair(Protocol):
    def drive(self, clockwise: bool) -> None:
        """Enable the bridge in one direction."""

    def release(self) -> None:
        """Disable the bridge."""


class SimulatedPins:
    """Prints the electrical state. Used when no H-bridge is attached."""

    def drive(self, clockwise: bool) -> None:
        direction = "clockwise" if clockwise else "counterclockwise"
        print(f"motor {direction}: enable on", flush=True)

    def release(self) -> None:
        print("motor stop: enable off", flush=True)


class GpioPins:
    """Two direction pins plus enable. Imported only when --hardware is set."""

    def __init__(self, in1: int, in2: int, enable: int):
        from gpiozero import DigitalOutputDevice

        self._in1 = DigitalOutputDevice(in1)
        self._in2 = DigitalOutputDevice(in2)
        self._enable = DigitalOutputDevice(enable)
        self.release()

    def drive(self, clockwise: bool) -> None:
        self._in1.value = 1 if clockwise else 0
        self._in2.value = 0 if clockwise else 1
        self._enable.on()

    def release(self) -> None:
        self._enable.off()
        self._in1.off()
        self._in2.off()

    def close(self) -> None:
        self.release()
        self._in1.close()
        self._in2.close()
        self._enable.close()


class StrandbeestLeg:
    """Decides when the crank stops and which way it turns."""

    def __init__(self, pins: PinPair):
        self._pins = pins
        self.state = STOP

    def stop(self) -> None:
        """Stop. Called when the leg should hold still."""
        if self.state == STOP:
            return
        self._pins.release()
        self.state = STOP
        print("leg stopped", flush=True)

    def clockwise(self) -> None:
        """Turn the crank clockwise."""
        self._turn(CLOCKWISE, clockwise=True)

    def counterclockwise(self) -> None:
        """Turn the crank counterclockwise."""
        self._turn(COUNTERCLOCKWISE, clockwise=False)

    def run(self, command: str, seconds: float | None = None) -> None:
        """Run one command, then stop after ``seconds`` when that is set."""
        if command == STOP:
            self.stop()
            return
        if command == CLOCKWISE:
            self.clockwise()
        elif command == COUNTERCLOCKWISE:
            self.counterclockwise()
        else:
            raise ValueError(f"unknown command {command}")
        if seconds is not None:
            time.sleep(seconds)
            self.stop()

    def _turn(self, name: str, clockwise: bool) -> None:
        if self.state == name:
            return
        if self.state != STOP:
            self._pins.release()
            self.state = STOP
            time.sleep(REVERSE_PAUSE_S)
        self._pins.drive(clockwise)
        self.state = name
        print(f"leg turning {name}", flush=True)

    def close(self) -> None:
        self.stop()
        closer = getattr(self._pins, "close", None)
        if closer is not None:
            closer()


def _read_key() -> str:
    """One keypress, without waiting for Enter."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def _interactive(leg: StrandbeestLeg) -> None:
    print("Strandbeest leg. Reachy is not used.", flush=True)
    print("c clockwise    x counterclockwise    s stop    q quit", flush=True)
    commands = {
        "c": CLOCKWISE,
        "x": COUNTERCLOCKWISE,
        "s": STOP,
        " ": STOP,
    }
    while True:
        key = _read_key().lower()
        if key in {"q", "\x03", "\x04"}:
            return
        command = commands.get(key)
        if command is None:
            print("use c, x, s, or q", flush=True)
            continue
        leg.run(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stop, clockwise, or counterclockwise for one Strandbeest leg.")
    parser.add_argument(
        "command",
        nargs="?",
        choices=(STOP, CLOCKWISE, COUNTERCLOCKWISE),
        help="Run one command and exit. Omit this to control the leg from the keyboard.",
    )
    parser.add_argument("--seconds", type=float, default=None, help="Turn for this long, then stop.")
    parser.add_argument("--hardware", action="store_true", help="Drive a Raspberry Pi H-bridge instead of printing.")
    parser.add_argument("--in1", type=int, default=17, help="BCM pin for clockwise. Default 17.")
    parser.add_argument("--in2", type=int, default=27, help="BCM pin for counterclockwise. Default 27.")
    parser.add_argument("--enable", type=int, default=22, help="BCM enable pin. Default 22.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seconds is not None and args.seconds < 0:
        raise SystemExit("--seconds must be zero or more.")
    pins: PinPair
    if args.hardware:
        pins = GpioPins(args.in1, args.in2, args.enable)
    else:
        pins = SimulatedPins()
    leg = StrandbeestLeg(pins)
    try:
        if args.command is None:
            _interactive(leg)
        else:
            leg.run(args.command, args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        leg.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
