"""Disco Moo on the laptop camera, with Reachy left disconnected.

From the repository root:

    python -m disco_moo_laptop
    python -m disco_moo_laptop --fast
    python -m disco_moo_laptop --image reachy_lego/markers/12_nod.png
"""

from __future__ import annotations

import argparse

from disco_moo_laptop.simulate import LaptopMotion
from reachy_lego.frames import StillFrames, UnavailableFrames, WebcamFrames, load_image
from reachy_lego.gui import launch_gui


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preview Disco Moo with the laptop camera. Reachy is not used.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Laptop camera index. Default 0.")
    parser.add_argument("--image", default="", help="Scan this still image instead of the laptop camera.")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Hold each simulated move for a fraction of a second.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print("Disco Moo laptop preview. Reachy stays disconnected.", flush=True)
    print("Click the window. S scans. 1 or 2 picks the version. ] next part. Esc closes.", flush=True)
    source = None
    startup_message = ""
    camera_ready = False
    try:
        if args.image:
            source = StillFrames(load_image(args.image))
            camera_ready = True
        else:
            source = WebcamFrames(args.camera)
            source.start()
            if source.error():
                startup_message = source.error() or "Could not open the laptop camera."
                camera_ready = False
            else:
                camera_ready = True
    except Exception as exc:
        startup_message = f"Could not open the laptop camera: {exc}"
        if source is not None:
            source.stop()
        source = UnavailableFrames(startup_message)
        camera_ready = False

    motion = LaptopMotion(fast=args.fast)
    try:
        launch_gui(source, motion, True, camera_ready, startup_message)
    finally:
        if source is not None:
            source.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
