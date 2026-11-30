"""Generate printable ArUco sheets from the action registry.

Run from the repository root:

    python tools/generate_markers.py
    python tools/generate_markers.py --output reachy_lego/markers

Each card is 7 cm wide and 3.5 cm tall. The marker square stays square
on the left. Words are left-aligned on the right, outside the black
border. Print at actual size. Do not crop the black border or the white
margin.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reachy_lego.block_library import ARUCO_DICTIONARY
from reachy_lego.marker_sheet import CARD_HEIGHT_CM, CARD_WIDTH_CM, PRINT_DPI, PRINT_INSTRUCTIONS, write_marker_pack


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate one ArUco PNG per LEGO action.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reachy_lego" / "markers",
        help="Directory for the PNG sheets and manifest.json.",
    )
    args = parser.parse_args(argv)
    manifest = write_marker_pack(args.output, PRINT_DPI)
    print(f"Card: {CARD_WIDTH_CM:g} cm x {CARD_HEIGHT_CM:g} cm at {PRINT_DPI} DPI")
    print(f"Dictionary: {ARUCO_DICTIONARY}")
    print(f"Wrote {manifest}")
    print(PRINT_INSTRUCTIONS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
