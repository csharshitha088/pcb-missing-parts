"""
selftest.py - quick automatic check of the detector using synthetic images.

Run from the project folder:   python selftest.py
It generates demo images in a temporary folder, runs the same detection code the
app uses, and prints PASS/FAIL for each case. Nothing here is used by the app.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import detector as det
from demo_data import make_demo_data as demo
from demo_data.make_demo_data import generate


def _light_gradient(img, strength):
    w = img.shape[1]
    g = np.linspace(1 - strength, 1 + strength, w)[None, :, None]
    return np.clip(img * g, 0, 255).astype(np.uint8)


def _perspective(img, k):
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[k, k * .5], [-k * .6, k], [-k, -k * .7], [k * .8, -k]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                               borderValue=(40, 40, 40))


def stress_cases():
    """Harder camera conditions: (label, image factory, expected missing names)."""
    base = demo.make_base_board()
    cam = demo.camera
    return [
        ("uneven light 35% + heavy noise, R5 missing",
         _light_gradient(cam(demo.render(base, {"R5"}), dx=8, dy=4, noise=8, seed=5), 0.35), ["R5"]),
        ("perspective tilt, J1+Y1 missing",
         _perspective(cam(demo.render(base, {"J1", "Y1"}), seed=6), 25), ["J1", "Y1"]),
        ("large shift 60px + 4 deg rotation, all present",
         cam(demo.render(base), dx=60, dy=-40, angle=4, seed=7), []),
        ("blurred + dark, C1 missing",
         cv2.GaussianBlur(cam(demo.render(base, {"C1"}), gain=0.5, seed=8), (7, 7), 0), ["C1"]),
    ]


def main() -> int:
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        expected = generate(tmp)
        ref = det.load_image(Path(tmp) / "reference.png")
        comps = [det.Component(**p) for p in expected["parts"]]

        cases = dict(expected["missing"])
        for name, want in cases.items():
            test = det.load_image(Path(tmp) / name)
            res = det.check_board(ref, comps, test)
            got = sorted(r.component.name for r in res.results if r.status == det.STATUS_MISSING)
            want_verdict = det.VERDICT_OK if not want else det.VERDICT_MISSING
            ok = got == sorted(want) and res.verdict == want_verdict
            failures += 0 if ok else 1
            scores = ", ".join(f"{r.component.name}={r.score:.2f}" for r in res.results)
            print(f"[{'PASS' if ok else 'FAIL'}] {name}: verdict={res.verdict} missing={got} "
                  f"align={res.alignment.method}/{res.alignment.quality:.2f}")
            print(f"        scores: {scores}")

        for label, image, want in stress_cases():
            res = det.check_board(ref, comps, image)
            got = sorted(r.component.name for r in res.results if r.status == det.STATUS_MISSING)
            want_verdict = det.VERDICT_OK if not want else det.VERDICT_MISSING
            ok = got == sorted(want) and res.verdict == want_verdict
            failures += 0 if ok else 1
            print(f"[{'PASS' if ok else 'FAIL'}] stress: {label}: verdict={res.verdict} missing={got}")

        # A completely different image must NOT be reported as OK.
        rng = np.random.default_rng(0)
        junk = rng.integers(0, 255, ref.shape, dtype=np.uint8)
        res = det.check_board(ref, comps, junk)
        ok = res.verdict == det.VERDICT_CANNOT_VERIFY
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] random noise image: verdict={res.verdict}")

        # A blank grey image must NOT be reported as OK either.
        blank = np.full(ref.shape, 128, np.uint8)
        res = det.check_board(ref, comps, blank)
        ok = res.verdict != det.VERDICT_OK
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] blank image: verdict={res.verdict}")

        # Same board at a different resolution (half size) should still work.
        test = det.load_image(Path(tmp) / "test_missing_R3.png")
        small = cv2.resize(test, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        res = det.check_board(ref, comps, small)
        got = sorted(r.component.name for r in res.results if r.status == det.STATUS_MISSING)
        ok = got == ["R3"]
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] half-resolution test image: missing={got}")

    print("\nALL TESTS PASSED" if failures == 0 else f"\n{failures} TEST(S) FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
