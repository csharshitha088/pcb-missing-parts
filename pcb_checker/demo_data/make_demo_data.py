"""
make_demo_data.py - creates a small SYNTHETIC PCB data set for trying the app.

The app (app.py / detector.py) never imports this file. It only exists so you
can test the workflow without a real board, and so selftest.py can check the
detector automatically.

Run from the project folder:   python demo_data/make_demo_data.py
Output (in demo_data/output/):
    reference.png            good board  -> upload as the reference
    test_good_shifted.png    good board, shifted + rotated + darker
    test_missing_R3.png      R3 removed
    test_missing_U1_C2.png   U1 and C2 removed, shifted + brighter
    expected.json            where the parts are (used ONLY by selftest.py)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

SIZE = (1200, 800)  # width, height

# name, kind, x, y, w, h
PARTS = [
    ("R1", "resistor", 100, 120, 90, 30),
    ("R2", "resistor", 100, 200, 90, 30),
    ("R3", "resistor", 100, 280, 90, 30),
    ("R4", "resistor", 260, 100, 30, 90),
    ("R5", "resistor", 330, 100, 30, 90),
    ("R6", "resistor", 400, 100, 30, 90),
    ("C1", "capacitor", 560, 90, 64, 64),
    ("C2", "capacitor", 670, 90, 64, 64),
    ("C3", "capacitor", 780, 90, 64, 64),
    ("U1", "ic", 300, 320, 160, 110),
    ("U2", "ic", 560, 320, 160, 160),
    ("J1", "connector", 900, 100, 200, 60),
    ("Y1", "crystal", 900, 320, 80, 44),
]


def make_base_board(seed: int = 7) -> np.ndarray:
    """Bare board: green surface, traces, via dots, pads, silkscreen labels."""
    rng = np.random.default_rng(seed)
    w, h = SIZE
    img = np.full((h, w, 3), (46, 102, 36), np.float32)
    img += rng.normal(0, 2.5, (h, w, 1))
    img = np.clip(img, 0, 255).astype(np.uint8)

    for _ in range(170):  # random traces
        x, y = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        n = int(rng.integers(40, 220))
        end = (x + n, y) if rng.random() < 0.5 else (x, y + n)
        cv2.line(img, (x, y), end, (84, 158, 76), int(rng.integers(2, 5)), cv2.LINE_AA)
        cv2.circle(img, (x, y), 5, (70, 175, 205), -1, cv2.LINE_AA)

    for cx, cy in [(30, 30), (w - 30, 30), (30, h - 30), (w - 30, h - 30)]:
        cv2.circle(img, (cx, cy), 14, (200, 200, 200), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 8, (20, 20, 20), -1, cv2.LINE_AA)
    cv2.putText(img, "DEMO-PCB rev A", (w - 330, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (235, 235, 235), 2, cv2.LINE_AA)

    for name, kind, x, y, pw, ph in PARTS:  # pads + silkscreen label (always visible)
        gold = (70, 175, 205)
        if kind in ("resistor", "crystal", "connector"):
            horiz = pw >= ph
            for end in (0, 1):
                if horiz:
                    px = x - 8 if end == 0 else x + pw - 6
                    cv2.rectangle(img, (px, y - 4), (px + 14, y + ph + 4), gold, -1)
                else:
                    py = y - 8 if end == 0 else y + ph - 6
                    cv2.rectangle(img, (x - 4, py), (x + pw + 4, py + 14), gold, -1)
        elif kind == "capacitor":
            cv2.circle(img, (x + 16, y + pw // 2), 7, gold, -1)
            cv2.circle(img, (x + pw - 16, y + pw // 2), 7, gold, -1)
        else:  # ic: pad rows left and right
            for i in range(6):
                py = y + 10 + i * (ph - 24) // 5
                cv2.rectangle(img, (x - 14, py), (x + 4, py + 8), gold, -1)
                cv2.rectangle(img, (x + pw - 4, py), (x + pw + 14, py + 8), gold, -1)
        cv2.putText(img, name, (x, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (240, 240, 240), 2, cv2.LINE_AA)
    return img


def draw_part(img, kind, x, y, w, h, variant=0):
    if kind == "resistor":
        cv2.rectangle(img, (x, y), (x + w, y + h), (150, 185, 215), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (90, 110, 130), 1)
        bands = [(30, 60, 140), (20, 20, 20), (30, 120, 200), (60, 160, 210)]
        for i in range(3):
            b = bands[(variant + i) % 4]
            if w >= h:
                bx = x + int(w * (0.22 + 0.18 * i))
                cv2.rectangle(img, (bx, y), (bx + max(4, w // 12), y + h), b, -1)
            else:
                by = y + int(h * (0.22 + 0.18 * i))
                cv2.rectangle(img, (x, by), (x + w, by + max(4, h // 12)), b, -1)
    elif kind == "capacitor":
        c = (x + w // 2, y + h // 2)
        cv2.circle(img, c, w // 2, (140, 80, 30), -1, cv2.LINE_AA)
        cv2.circle(img, c, w // 2 - 7, (185, 120, 60), -1, cv2.LINE_AA)
        cv2.rectangle(img, (x + w // 2, y + 4), (x + w - 6, y + h - 4), (215, 215, 215), -1)
        cv2.circle(img, c, w // 2, (60, 40, 20), 2, cv2.LINE_AA)
    elif kind == "ic":
        cv2.rectangle(img, (x, y), (x + w, y + h), (28, 28, 28), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (80, 80, 80), 2)
        cv2.circle(img, (x + 14, y + 14), 6, (120, 120, 120), -1, cv2.LINE_AA)
        cv2.putText(img, "IC-%d" % (variant + 1), (x + 24, y + h // 2 + 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (170, 170, 170), 2, cv2.LINE_AA)
        for i in range(6):
            py = y + 10 + i * (h - 24) // 5
            cv2.rectangle(img, (x - 10, py), (x, py + 8), (200, 200, 205), -1)
            cv2.rectangle(img, (x + w, py), (x + w + 10, py + 8), (200, 200, 205), -1)
    elif kind == "connector":
        cv2.rectangle(img, (x, y), (x + w, y + h), (225, 225, 225), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (110, 110, 110), 2)
        for i in range(8):
            sx = x + 12 + i * (w - 24) // 8
            cv2.rectangle(img, (sx, y + 12), (sx + 12, y + h - 12), (40, 40, 40), -1)
    elif kind == "crystal":
        cv2.rectangle(img, (x, y), (x + w, y + h), (205, 205, 210), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (120, 120, 125), 2)
        cv2.putText(img, "XT", (x + 20, y + h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (70, 70, 70), 2, cv2.LINE_AA)


def render(base: np.ndarray, missing=()) -> np.ndarray:
    img = base.copy()
    for i, (name, kind, x, y, w, h) in enumerate(PARTS):
        if name not in missing:
            draw_part(img, kind, x, y, w, h, variant=i)
    return img


def camera(img, dx=0, dy=0, angle=0.0, gain=1.0, bias=0.0, noise=3.0, seed=0):
    """Imitate a real camera: small shift/rotation, lighting change, sensor noise."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    m[:, 2] += (dx, dy)
    out = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(40, 40, 40)).astype(np.float32)
    out = out * gain + bias
    out += np.random.default_rng(seed).normal(0, noise, out.shape)
    return cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0)


def generate(out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = make_base_board()
    files = {
        "reference.png": camera(render(base), seed=1),
        "test_good_shifted.png": camera(render(base), dx=14, dy=-9, angle=1.2,
                                        gain=0.85, bias=-6, seed=2),
        "test_missing_R3.png": camera(render(base, {"R3"}), dx=-6, dy=5, angle=-0.6,
                                      gain=1.0, seed=3),
        "test_missing_U1_C2.png": camera(render(base, {"U1", "C2"}), dx=10, dy=12,
                                         angle=0.8, gain=1.15, bias=8, seed=4),
    }
    for name, image in files.items():
        cv2.imwrite(str(out / name), image)
    expected = {"parts": [dict(name=n, x=x, y=y, w=w, h=h) for n, _, x, y, w, h in PARTS],
                "missing": {"test_good_shifted.png": [],
                            "test_missing_R3.png": ["R3"],
                            "test_missing_U1_C2.png": ["U1", "C2"]}}
    (out / "expected.json").write_text(json.dumps(expected, indent=2))
    return expected


if __name__ == "__main__":
    target = Path(__file__).parent / "output"
    generate(target)
    print(f"Demo images written to {target}")
