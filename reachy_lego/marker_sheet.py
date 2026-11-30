"""Printable marker cards. The square sits on the left; the words sit on the right.

Every card is 7 cm wide and 3.5 cm tall when printed at actual size.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from reachy_lego.block_library import ARUCO_DICTIONARY, BLOCK_ACTIONS, BlockAction, filename_for
from reachy_lego.detection import aruco_dictionary


CARD_WIDTH_CM = 7.0
CARD_HEIGHT_CM = 3.5
PRINT_DPI = 300

PRINT_INSTRUCTIONS = (
    "Each card is 7 cm wide and 3.5 cm tall. Print at actual size "
    "(100% scale, 300 DPI). Do not fit the page, crop the black border, "
    "or crop the white margin. The marker must stay square. Attach the "
    "printed card flat on the camera-facing side of the block. The camera "
    "must see every marker in the stack; a hidden marker cannot be decoded."
)


def card_pixels(dpi: int = PRINT_DPI) -> tuple[int, int]:
    """Pixel size of a 7 cm by 3.5 cm card at ``dpi``."""
    width = int(round(CARD_WIDTH_CM / 2.54 * dpi))
    height = int(round(CARD_HEIGHT_CM / 2.54 * dpi))
    return width, height


def card_layout(dpi: int = PRINT_DPI) -> tuple[int, int, int, int]:
    """Return width, height, quiet margin, and marker side in pixels.

    The quiet margin is one marker module, so the square keeps a white
    border inside the 3.5 cm card height.
    """
    width, height = card_pixels(dpi)
    side = (height * 8) // 10
    margin = (height - side) // 2
    return width, height, margin, side


def quiet_margin(side: int | None = None) -> int:
    """White paper around the square marker, in pixels."""
    if side is None:
        return card_layout()[2]
    return max(8, side // 8)


def _fit_line(text: str, font_scale: float, thickness: int, max_width: int) -> tuple[float, int, int, int, int]:
    """Shrink one line until it fits. Returns scale, thickness, width, height, baseline."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    if text_width > max_width and text_width > 0:
        fitted = font_scale * max_width / text_width
        thickness = max(1, int(round(thickness * max_width / text_width)))
        font_scale = fitted
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    return font_scale, thickness, text_width, text_height, baseline


def _wrap(text: str, font_scale: float, thickness: int, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        width, _height = cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
        if width <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _text_rows(action: BlockAction, max_width: int, card_height: int) -> list[tuple[str, float, int, int, int, int]]:
    """Left-aligned rows that fit the right-hand column."""
    label_scale = card_height / 220
    body_scale = card_height / 340
    note_scale = card_height / 430
    blocks = (
        (action.label, label_scale, 2, False),
        (action.syntax, body_scale, 2, False),
        ("Attach flat, facing the camera.", note_scale, 1, True),
        ("The camera must see every marker in the stack.", note_scale, 1, True),
        (f"{ARUCO_DICTIONARY}   id {action.marker_id}", note_scale, 1, False),
    )
    gap = max(3, card_height // 48)
    rows: list[tuple[str, float, int, int, int, int]] = []
    for _attempt in range(8):
        rows = []
        for text, scale, thickness, wrap in blocks:
            parts = _wrap(text, scale, thickness, max_width) if wrap else [text]
            for part in parts:
                fitted_scale, fitted_thickness, width, height, baseline = _fit_line(
                    part, scale, thickness, max_width
                )
                rows.append((part, fitted_scale, fitted_thickness, width, height, baseline))
        band = sum(height + baseline + gap for _text, _scale, _stroke, _width, height, baseline in rows)
        if band <= card_height - 2 * gap:
            return rows
        label_scale *= 0.88
        body_scale *= 0.88
        note_scale *= 0.88
        gap = max(2, int(gap * 0.88))
    return rows


def render_marker_sheet(action: BlockAction, dpi: int = PRINT_DPI) -> np.ndarray:
    """Return one grayscale 7 cm by 3.5 cm card.

    The marker is on the left. The label, sample, and print notes are
    left-aligned on the right, outside the white margin.
    """
    if dpi < 72 or dpi > 1200:
        raise ValueError("print DPI must be between 72 and 1200")
    width, height, margin, side = card_layout(dpi)
    marker = cv2.aruco.generateImageMarker(aruco_dictionary(), action.marker_id, side)
    if marker.ndim != 2 or marker.shape != (side, side):
        raise RuntimeError("ArUco generator returned a non-square marker")

    sheet = np.full((height, width), 255, dtype=np.uint8)
    sheet[margin : margin + side, margin : margin + side] = marker

    text_x = margin + side + margin
    max_width = width - margin - text_x
    rows = _text_rows(action, max_width, height)
    gap = max(3, height // 48)
    band = sum(row[4] + row[5] + gap for row in rows)
    y = max(gap, (height - band) // 2)
    for text, font_scale, thickness, _text_width, text_height, baseline in rows:
        y += text_height
        cv2.putText(
            sheet,
            text,
            (text_x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            0,
            thickness,
            cv2.LINE_AA,
        )
        y += baseline + gap
    return sheet


def _write_png(path: Path, sheet: np.ndarray, dpi: int) -> None:
    """Save the card with print DPI so actual-size printing is 7 cm by 3.5 cm."""
    try:
        from PIL import Image
    except ModuleNotFoundError:
        if not cv2.imwrite(str(path), sheet):
            raise RuntimeError(f"Could not write {path}")
        return
    Image.fromarray(sheet).save(path, format="PNG", dpi=(dpi, dpi))


def write_marker_pack(directory: Path, dpi: int = PRINT_DPI) -> Path:
    """Write one PNG per action plus ``manifest.json``. Returns the manifest path."""
    directory.mkdir(parents=True, exist_ok=True)
    width, height, margin, side = card_layout(dpi)
    records = []
    for action in BLOCK_ACTIONS:
        name = filename_for(action)
        sheet = render_marker_sheet(action, dpi)
        path = directory / name
        _write_png(path, sheet, dpi)
        records.append(
            {
                "marker_id": action.marker_id,
                "label": action.label,
                "syntax": action.syntax,
                "action_key": action.action_key,
                "file": name,
            }
        )
    manifest = {
        "dictionary": ARUCO_DICTIONARY,
        "width_cm": CARD_WIDTH_CM,
        "height_cm": CARD_HEIGHT_CM,
        "dpi": dpi,
        "width_px": width,
        "height_px": height,
        "side_px": side,
        "margin_px": margin,
        "print_instructions": PRINT_INSTRUCTIONS,
        "markers": records,
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path
