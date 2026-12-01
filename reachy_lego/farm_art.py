"""Hand-drawn farm art for the Disco Moo window, drawn with Pillow.

Three main colors (oat paper, sage, warm ink) plus one cow-pink accent.
Shapes wobble a little and the page has a paper grain, so the window
looks drawn by hand rather than by a computer. Everything here is
original artwork made from simple shapes.
"""

from __future__ import annotations

import math

import numpy as np

PAPER = (244, 238, 223)
PAPER_DARK = (232, 223, 202)
SAGE = (143, 175, 122)
SAGE_LIGHT = (208, 222, 192)
SAGE_DARK = (92, 124, 80)
INK = (43, 38, 34)
INK_SOFT = (112, 102, 92)
PINK = (242, 184, 168)
TERRA = (190, 98, 72)
TERRA_LIGHT = (243, 218, 205)
WHITE = (255, 253, 248)

_PAPER_CACHE: dict = {}

# How much outlines shake. Kept small so every card, block and button has a clean edge.
WOBBLE = 0.3


def paper(width: int, height: int):
    """Oat paper with a soft grain and a few fibres. Cached per size."""
    from PIL import Image

    key = (width, height)
    cached = _PAPER_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    rng = np.random.default_rng(7)
    small = rng.normal(0, 1, (max(2, height // 6), max(2, width // 6)))
    coarse = np.array(Image.fromarray(((small + 3) * 40).clip(0, 255).astype(np.uint8)).resize((width, height), Image.BICUBIC), float)
    coarse = (coarse - coarse.mean()) / 40.0
    fine = rng.normal(0, 1, (height, width))
    grain = coarse * 1.6 + fine * 0.9
    base = np.empty((height, width, 3), float)
    base[:] = PAPER
    base += grain[:, :, None]
    speck = rng.random((height, width)) > 0.99985
    base[speck] -= 16
    image = Image.fromarray(base.clip(0, 255).astype(np.uint8), "RGB")
    if len(_PAPER_CACHE) > 6:
        _PAPER_CACHE.clear()
    _PAPER_CACHE[key] = image
    return image.copy()


def _arc(cx, cy, r, a0, a1, n=8):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def _densify(points, step: float):
    """Add points along each edge so the wobble bends straight lines too."""
    out = []
    count = len(points)
    for i in range(count):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % count]
        length = math.hypot(x1 - x0, y1 - y0)
        pieces = max(1, int(length // step))
        for k in range(pieces):
            t = k / pieces
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


def _wobble(points, amount: float, seed: int):
    """Nudge each point by a smooth, repeatable noise so edges look hand drawn."""
    if amount <= 0:
        return points
    out = []
    a, b, c = 0.9 + (seed % 7) * 0.13, 2.3 + (seed % 5) * 0.21, seed * 0.77
    for i, (x, y) in enumerate(points):
        t = i * 0.35
        out.append((x + amount * math.sin(t * a + c) * 0.8 + amount * 0.4 * math.sin(t * b + c * 2),
                    y + amount * math.cos(t * a * 1.1 + c) * 0.8 + amount * 0.4 * math.cos(t * b * 0.9 + c)))
    return out


def round_rect_points(box, radius):
    x0, y0, x1, y1 = box
    r = max(1, min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    pts = []
    pts += _arc(x0 + r, y0 + r, r, 180, 270)
    pts += _arc(x1 - r, y0 + r, r, 270, 360)
    pts += _arc(x1 - r, y1 - r, r, 0, 90)
    pts += _arc(x0 + r, y1 - r, r, 90, 180)
    return pts


def block_points(box, radius, notch_x, notch_w, notch_h, bottom_bump=True, top_notch=True):
    """A Scratch-style command block: a dip in the top edge and a bump below."""
    x0, y0, x1, y1 = box
    r = max(1, min(radius, (x1 - x0) / 4, (y1 - y0) / 3))
    nx = x0 + notch_x
    slope = notch_h * 0.9
    pts = []
    pts += _arc(x0 + r, y0 + r, r, 180, 270)
    if top_notch:
        pts += [(nx, y0), (nx + slope, y0 + notch_h), (nx + slope + notch_w, y0 + notch_h), (nx + 2 * slope + notch_w, y0)]
    pts += _arc(x1 - r, y0 + r, r, 270, 360)
    pts += _arc(x1 - r, y1 - r, r, 0, 90)
    if bottom_bump:
        pts += [(nx + 2 * slope + notch_w, y1), (nx + slope + notch_w, y1 + notch_h), (nx + slope, y1 + notch_h), (nx, y1)]
    pts += _arc(x0 + r, y1 - r, r, 90, 180)
    return pts


def sketch(draw, points, fill=None, outline=INK, width=3, wobble=1.6, seed=1):
    """Fill a shape, then trace it with a slightly shaky pen line."""
    pts = _wobble(_densify(points, 18), wobble * WOBBLE, seed)
    if fill is not None:
        draw.polygon(pts, fill=fill)
    if outline is not None and width > 0:
        draw.line(pts + [pts[0], pts[1]], fill=outline, width=width, joint="curve")


def sketch_rect(draw, box, radius, fill=None, outline=INK, width=3, wobble=1.6, seed=1):
    sketch(draw, round_rect_points(box, radius), fill, outline, width, wobble, seed)


def sketch_ellipse(draw, box, fill=None, outline=INK, width=3, wobble=1.2, seed=3):
    x0, y0, x1, y1 = box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    pts = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)]
    sketch(draw, pts, fill, outline, width, wobble, seed)


def grass(draw, x, y, size, color=SAGE_DARK, width=2):
    """Three little blades, like the tufts in a field."""
    for dx, lean, tall in ((-0.35, -0.25, 0.7), (0.0, 0.05, 1.0), (0.35, 0.3, 0.75)):
        bx = x + dx * size
        draw.line([(bx, y), (bx + lean * size * 0.5, y - tall * size)], fill=color, width=width)


def hills(draw, box, seed=2, tufts=True):
    """Two soft rolling hills along the bottom of a box, the far one lighter."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    for layer, (color, top, amp, freq) in enumerate(((SAGE_LIGHT, 0.15, 0.18, 1.3), (SAGE, 0.5, 0.14, 1.9))):
        pts = [(x0, y1)]
        for i in range(41):
            t = i / 40
            yy = y0 + h * top + h * amp * math.sin(t * math.pi * freq + seed + layer * 1.7)
            pts.append((x0 + w * t, yy))
        pts.append((x1, y1))
        draw.polygon(pts, fill=color)
    for i in range(6 if tufts else 0):
        gx = x0 + w * (0.1 + 0.16 * i)
        grass(draw, gx, y1 - h * 0.18, max(6, h * 0.16), SAGE_DARK, max(2, int(h / 40)))


def move_icon(draw, key: str, box, color=INK, width=3):
    """A tiny doodle for each dance so kids can tell the blocks apart."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if key == "grid_snap":
        s = min(w, h) * 0.36
        for gx in (-1, 0):
            for gy in (-1, 0):
                draw.rounded_rectangle((cx + gx * s + 2, cy + gy * s + 2, cx + (gx + 1) * s - 2, cy + (gy + 1) * s - 2),
                                       radius=2, outline=color, width=width)
    elif key == "head_tilt_roll":
        r = min(w, h) * 0.24
        draw.ellipse((cx - r, cy - r * 0.9, cx + r, cy + r * 1.1), outline=color, width=width)
        draw.arc((x0 + w * 0.08, y0 + h * 0.05, x1 - w * 0.08, y1 - h * 0.15), 200, 340, fill=color, width=width)
    elif key == "pendulum_swing":
        px, py = cx, y0 + h * 0.12
        bx, by = cx + w * 0.18, y1 - h * 0.3
        draw.line([(px, py), (bx, by)], fill=color, width=width)
        r = min(w, h) * 0.12
        draw.ellipse((bx - r, by - r, bx + r, by + r), fill=color)
        draw.arc((x0 + w * 0.12, y0 + h * 0.1, x1 - w * 0.12, y1 - h * 0.02), 45, 135, fill=color, width=width)
    elif key == "jackson_square":
        m = min(w, h) * 0.22
        draw.rectangle((x0 + m, y0 + m, x1 - m, y1 - m), outline=color, width=width)
        r = max(3, width + 1)
        draw.ellipse((x1 - m - r, y0 + m - r, x1 - m + r, y0 + m + r), fill=color)
    elif key == "side_peekaboo":
        wall = y0 + h * 0.62
        draw.line([(x0 + w * 0.1, wall), (x1 - w * 0.1, wall)], fill=color, width=width)
        r = w * 0.2
        draw.chord((cx + w * 0.05 - r, wall - r, cx + w * 0.05 + r, wall + r), 180, 360, outline=color, width=width)
        for ex in (-0.08, 0.1):
            draw.ellipse((cx + w * ex - 2, wall - r * 0.5 - 2, cx + w * ex + 2, wall - r * 0.5 + 2), fill=color)


def cow(size: int, pose: str = "idle"):
    """Moo, an original cartoon cow: thick ink outline, white body, black spots, pink snout.

    pose is idle, dance, party, or oops. Returns an RGBA image size × size.
    """
    from PIL import Image, ImageDraw

    scale = 2
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lw = max(3, int(s * 0.035))
    white = WHITE + (255,)
    ink = INK + (255,)
    pink = PINK + (255,)

    def ell(box, fill, seed):
        sketch_ellipse(d, [v * s for v in box], fill, ink, lw, wobble=s * 0.004, seed=seed)

    # Legs and body.
    for lx in (0.36, 0.56):
        sketch_rect(d, (lx * s, 0.78 * s, (lx + 0.09) * s, 0.95 * s), s * 0.04, white, ink, lw, s * 0.003, seed=int(lx * 50))
    ell((0.27, 0.52, 0.73, 0.88), white, 11)
    d.ellipse((0.52 * s, 0.62 * s, 0.64 * s, 0.73 * s), fill=ink)
    d.ellipse((0.33 * s, 0.72 * s, 0.40 * s, 0.79 * s), fill=ink)

    # Arms change with the pose.
    arms = {
        "idle": (((0.30, 0.62), (0.20, 0.76)), ((0.70, 0.62), (0.80, 0.76))),
        "dance": (((0.30, 0.60), (0.14, 0.44)), ((0.70, 0.62), (0.84, 0.72))),
        "party": (((0.30, 0.60), (0.14, 0.40)), ((0.70, 0.60), (0.86, 0.40))),
        "oops": (((0.30, 0.62), (0.22, 0.80)), ((0.70, 0.60), (0.80, 0.48))),
    }[pose if pose in ("idle", "dance", "party", "oops") else "idle"]
    for (ax, ay), (bx, by) in arms:
        d.line([(ax * s, ay * s), (bx * s, by * s)], fill=ink, width=int(lw * 1.5))
        r = lw * 1.2
        d.ellipse((bx * s - r, by * s - r, bx * s + r, by * s + r), fill=ink)

    # Ears and horns sit behind the head.
    ell((0.13, 0.20, 0.33, 0.32), white, 21)
    ell((0.67, 0.20, 0.87, 0.32), white, 22)
    d.ellipse((0.18 * s, 0.235 * s, 0.27 * s, 0.285 * s), fill=pink)
    for hx, lean in ((0.30, -0.02), (0.60, 0.02)):
        horn = [(hx * s, 0.20 * s), ((hx + 0.05 + lean) * s, 0.055 * s), ((hx + 0.10) * s, 0.20 * s)]
        sketch(d, horn, (236, 226, 204, 255), ink, int(lw * 0.8), s * 0.002, seed=int(hx * 90))

    # Head, one spot, eyes, snout.
    ell((0.24, 0.12, 0.76, 0.58), white, 31)
    d.ellipse((0.53 * s, 0.17 * s, 0.66 * s, 0.265 * s), fill=ink)
    eye = s * 0.026
    for ex in (0.40, 0.60):
        d.ellipse((ex * s - eye, 0.31 * s - eye, ex * s + eye, 0.31 * s + eye), fill=ink)
    ell((0.31, 0.38, 0.69, 0.56), pink, 41)
    nost = s * 0.022
    for nx in (0.43, 0.57):
        d.ellipse((nx * s - nost, 0.465 * s - nost, nx * s + nost, 0.465 * s + nost), fill=ink)
    if pose == "party":
        d.arc((0.44 * s, 0.47 * s, 0.56 * s, 0.53 * s), 20, 160, fill=ink, width=lw)
    if pose == "oops":
        drop = [(0.80 * s, 0.14 * s), (0.84 * s, 0.22 * s), (0.80 * s, 0.25 * s), (0.76 * s, 0.22 * s)]
        d.polygon(drop, fill=(170, 200, 220, 255), outline=ink)

    if pose in ("dance", "party"):
        for mx, my in ((0.08, 0.12), (0.90, 0.20)):
            d.ellipse((mx * s - lw, my * s, mx * s + lw, my * s + lw * 1.6), fill=ink)
            d.line([((mx * s) + lw, my * s + lw), ((mx * s) + lw, (my - 0.07) * s)], fill=ink, width=max(2, lw // 2))

    img = img.resize((size, size), Image.LANCZOS)
    if pose == "dance":
        img = img.rotate(-7, resample=Image.BICUBIC, center=(size / 2, size * 0.9))
    elif pose == "party":
        img = img.rotate(5, resample=Image.BICUBIC, center=(size / 2, size * 0.9))
    return img
