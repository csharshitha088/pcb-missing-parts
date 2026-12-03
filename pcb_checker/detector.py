from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

# ----------------------------------------------------------------------------
# Constants (all explained in README.md / ARCHITECTURE.md)
# ----------------------------------------------------------------------------
MAX_SIDE = 1600            # images are shrunk so their longest side is <= this
MIN_ALIGN_QUALITY = 0.50   # below this the alignment is rejected
GOOD_ALIGN_QUALITY = 0.65  # below this an "OK" is downgraded to "CHECK"
UNCERTAIN_BAND = 0.06      # score within this distance below threshold = CHECK
MIN_BOX_SIZE = 8           # smallest usable component box in pixels

STATUS_PRESENT = "PRESENT"
STATUS_MISSING = "MISSING"
STATUS_UNCERTAIN = "CHECK"
STATUS_NOT_CHECKED = "NOT CHECKED"

VERDICT_OK = "OK"
VERDICT_MISSING = "MISSING"
VERDICT_CHECK = "CHECK"
VERDICT_CANNOT_VERIFY = "CANNOT_VERIFY"

# BGR colours used when drawing
GREEN = (0, 170, 0)
RED = (0, 0, 230)
ORANGE = (0, 140, 255)
GREY = (150, 150, 150)


# ----------------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------------
@dataclass
class Component:
    name: str
    x: int
    y: int
    w: int
    h: int


@dataclass
class Alignment:
    ok: bool
    method: str            # "features", "ecc" or "none"
    quality: float         # 0..1 similarity between reference and aligned test
    inliers: int           # feature matches that agree with the transform
    message: str
    warped: np.ndarray     # test image warped into reference coordinates (BGR)
    valid_mask: np.ndarray  # 255 where the warped image has real pixels


@dataclass
class ComponentResult:
    component: Component
    status: str
    score: float           # combined similarity 0..1 (1 = looks identical)
    ncc: float
    edge: Optional[float]
    diff: float
    note: str = ""


@dataclass
class BoardResult:
    verdict: str
    alignment: Alignment
    results: List[ComponentResult]
    annotated: np.ndarray
    warnings: List[str]


# ----------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------
def load_image(source) -> np.ndarray:
    """Read a path or file-like object and return a BGR uint8 array.

    Phone photos are rotated according to EXIF, and very large images are
    shrunk so everything stays fast on a normal laptop CPU.
    """
    try:
        pil = Image.open(source)
        pil = ImageOps.exif_transpose(pil).convert("RGB")
    except Exception as exc:  # corrupt file, wrong format, ...
        raise ValueError(f"This file could not be read as an image ({exc}).") from exc

    w, h = pil.size
    if min(w, h) < 100:
        raise ValueError("The image is too small (smaller than 100 pixels).")
    scale = MAX_SIDE / max(w, h)
    if scale < 1.0:
        pil = pil.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ----------------------------------------------------------------------------
# Pre-processing helpers
# ----------------------------------------------------------------------------
def _preprocess(bgr: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE. CLAHE evens out lighting differences between photos."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two equal-sized patches, clipped to 0..1.

    Subtracting the mean and dividing by the spread makes the score ignore
    brightness and contrast changes.
    """
    a = a.astype(np.float32) - float(a.mean())
    b = b.astype(np.float32) - float(b.mean())
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip((a * b).sum() / (na * nb), 0.0, 1.0))


# ----------------------------------------------------------------------------
# Alignment
# ----------------------------------------------------------------------------
def _global_quality(g_ref: np.ndarray, warped_bgr: np.ndarray, mask: np.ndarray) -> float:
    """How similar is the whole aligned test image to the reference? (0..1)

    Works on a 4x smaller blurred copy so a missing component or two barely
    changes it, while a bad alignment makes it collapse.
    """
    g_w = _preprocess(warped_bgr)
    size = (max(1, g_ref.shape[1] // 4), max(1, g_ref.shape[0] // 4))
    a = cv2.resize(g_ref, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(g_w, size, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if m.mean() < 0.3:
        return 0.0
    a = cv2.GaussianBlur(a, (5, 5), 0)[m]
    b = cv2.GaussianBlur(b, (5, 5), 0)[m]
    return _ncc(a, b)


def _homography_is_sane(H: Optional[np.ndarray], w: int, h: int) -> bool:
    """Reject absurd transforms (flipped, collapsed, hugely stretched)."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    pts = cv2.perspectiveTransform(corners, H).astype(np.float32)
    if not cv2.isContourConvex(pts):
        return False
    ratio = cv2.contourArea(pts) / float(w * h)
    return 0.6 < ratio < 1.6


def _try_features(g_ref: np.ndarray, test_bgr: np.ndarray):
    """ORB feature matching + RANSAC homography. Returns an attempt dict or None."""
    h, w = g_ref.shape
    g_test = _preprocess(test_bgr)
    orb = cv2.ORB_create(nfeatures=4000)
    k_ref, d_ref = orb.detectAndCompute(g_ref, None)
    k_test, d_test = orb.detectAndCompute(g_test, None)
    if d_ref is None or d_test is None or len(k_ref) < 15 or len(k_test) < 15:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(d_test, d_ref, k=2)
    # Lowe ratio test: keep a match only if it is clearly better than the 2nd best
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 12:
        return None

    src = np.float32([k_test[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k_ref[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None or inlier_mask is None:
        return None
    inliers = int(inlier_mask.sum())
    if inliers < 12 or inliers / len(good) < 0.3 or not _homography_is_sane(H, w, h):
        return None

    warped = cv2.warpPerspective(test_bgr, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(test_bgr.shape[:2], 255, np.uint8)
    mask = cv2.warpPerspective(ones, H, (w, h), flags=cv2.INTER_NEAREST)
    return {"method": "features", "warped": warped, "mask": mask, "inliers": inliers}


def _try_ecc(g_ref: np.ndarray, test_bgr: np.ndarray):
    """Fallback: ECC image alignment (affine). Good for small shifts/rotations
    on boards that have too few distinctive features for ORB."""
    h, w = g_ref.shape
    g_test = _preprocess(test_bgr)
    s = min(1.0, 800.0 / max(h, w))            # run on a smaller copy for speed
    small = (max(1, round(w * s)), max(1, round(h * s)))
    a = cv2.GaussianBlur(cv2.resize(g_ref, small, interpolation=cv2.INTER_AREA), (5, 5), 0)
    b = cv2.GaussianBlur(cv2.resize(g_test, small, interpolation=cv2.INTER_AREA), (5, 5), 0)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-6)
    try:
        _, warp = cv2.findTransformECC(a.astype(np.float32), b.astype(np.float32),
                                       warp, cv2.MOTION_AFFINE, criteria, None, 5)
    except cv2.error:
        return None
    warp[:, 2] /= s                              # convert translation back to full size
    flags = cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(test_bgr, warp, (w, h), flags=flags,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(test_bgr.shape[:2], 255, np.uint8)
    mask = cv2.warpAffine(ones, warp, (w, h), flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
    return {"method": "ecc", "warped": warped, "mask": mask, "inliers": 0}


def align_to_reference(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> Alignment:
    """Warp the test image so it lines up with the reference image.

    1. Resize the test image to the reference size (handles different resolution).
    2. Try ORB feature matching + homography (handles shift/rotation/perspective).
    3. If that fails or is mediocre, try ECC alignment.
    4. Keep the best attempt and measure how good it really is.
    """
    h, w = ref_bgr.shape[:2]
    th, tw = test_bgr.shape[:2]
    note = ""
    if abs((tw / th) - (w / h)) / (w / h) > 0.10:
        note = " The test image has a different shape than the reference."
    interp = cv2.INTER_AREA if tw * th > w * h else cv2.INTER_LINEAR
    test = cv2.resize(test_bgr, (w, h), interpolation=interp)
    g_ref = _preprocess(ref_bgr)

    attempts = []
    feat = _try_features(g_ref, test)
    if feat is not None:
        feat["quality"] = _global_quality(g_ref, feat["warped"], feat["mask"])
        attempts.append(feat)
    if feat is None or feat["quality"] < 0.75:
        ecc = _try_ecc(g_ref, test)
        if ecc is not None:
            ecc["quality"] = _global_quality(g_ref, ecc["warped"], ecc["mask"])
            attempts.append(ecc)

    if not attempts:  # nothing worked: keep the plain resized image for display
        full = np.full((h, w), 255, np.uint8)
        return Alignment(False, "none", 0.0, 0,
                         "Could not align this image to the reference." + note, test, full)

    best = max(attempts, key=lambda a: a["quality"])
    ok = best["quality"] >= MIN_ALIGN_QUALITY
    if ok:
        msg = f"Aligned using {best['method']} (quality {best['quality']:.0%})." + note
    else:
        msg = (f"Alignment is unreliable (quality {best['quality']:.0%}). Make sure this is the "
             f"same board, photographed the same way as the reference." + note)
    return Alignment(ok, best["method"], best["quality"], best["inliers"], msg,
                     best["warped"], best["mask"])


# ----------------------------------------------------------------------------
# Component comparison
# ----------------------------------------------------------------------------
def _result(comp, status, score=0.0, ncc=0.0, edge=None, diff=0.0, note=""):
    return ComponentResult(comp, status, float(score), float(ncc), edge, float(diff), note)


def _compare_one(comp: Component, g_ref, g_test, ref_edges, test_edges, valid,
                 tolerance: int, threshold: float) -> ComponentResult:
    """Compare one marked box in the reference with the same place in the test image.

    Three simple measures are combined into one similarity score:
      * ncc  - do the brightness patterns match? (searched +/- tolerance pixels)
      * edge - are the reference outlines (edges) also present in the test image?
      * diff - how small is the pixel difference after normalising brightness?
    """
    H, W = g_ref.shape
    x0, y0 = max(0, comp.x), max(0, comp.y)
    x1, y1 = min(W, comp.x + comp.w), min(H, comp.y + comp.h)
    pw, ph = x1 - x0, y1 - y0
    if pw < MIN_BOX_SIZE or ph < MIN_BOX_SIZE:
        return _result(comp, STATUS_UNCERTAIN, note="Box is too small or outside the image.")
    if valid[y0:y1, x0:x1].mean() < 0.9 * 255:
        return _result(comp, STATUS_UNCERTAIN, note="Box is partly outside the aligned photo.")

    ref_patch = g_ref[y0:y1, x0:x1]
    if float(ref_patch.std()) < 4.0:
        return _result(comp, STATUS_UNCERTAIN,
                       note="Box has too little detail in the reference to judge.")

    # Search a small window so a tiny leftover shift does not cause a false alarm.
    pad = int(tolerance)
    sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
    sx1, sy1 = min(W, x1 + pad), min(H, y1 + pad)
    window = g_test[sy0:sy1, sx0:sx1]
    res = cv2.matchTemplate(window, ref_patch, cv2.TM_CCOEFF_NORMED)
    res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, _, _, loc = cv2.minMaxLoc(res)
    tx, ty = sx0 + loc[0], sy0 + loc[1]
    test_patch = g_test[ty:ty + ph, tx:tx + pw]

    if float(test_patch.std()) < 1.0:          # flat/empty region -> nothing there
        ncc, diff, edge = 0.0, 0.0, 0.0
    else:
        ncc = _ncc(ref_patch, test_patch)
        a = ref_patch.astype(np.float32)
        b = test_patch.astype(np.float32)
        za = (a - a.mean()) / (a.std() + 1e-6)
        zb = (b - b.mean()) / (b.std() + 1e-6)
        diff = float(np.clip(1.0 - np.abs(za - zb).mean() / 1.1, 0.0, 1.0))
        ref_e = ref_edges[y0:y1, x0:x1] > 0
        edge = None
        if int(ref_e.sum()) >= 20:
            test_e = test_edges[ty:ty + ph, tx:tx + pw] > 0
            edge = float((ref_e & test_e).sum() / ref_e.sum())

    parts, weights = [ncc, diff], [0.5, 0.25]
    if edge is not None:
        parts.append(edge)
        weights.append(0.25)
    score = float(np.dot(parts, weights) / sum(weights))

    if score >= threshold:
        status = STATUS_PRESENT
    elif score >= threshold - UNCERTAIN_BAND:
        status = STATUS_UNCERTAIN
    else:
        status = STATUS_MISSING
    return _result(comp, status, score, ncc, edge, diff)


def evaluate_components(ref_bgr: np.ndarray, components: Sequence[Component],
                        alignment: Alignment, threshold: float,
                        tolerance: int) -> List[ComponentResult]:
    """Compare every marked component. `alignment.warped` must match ref size."""
    g_ref = cv2.GaussianBlur(_preprocess(ref_bgr), (3, 3), 0)
    g_test = cv2.GaussianBlur(_preprocess(alignment.warped), (3, 3), 0)
    ref_edges = cv2.Canny(g_ref, 40, 120)
    test_edges = cv2.dilate(cv2.Canny(g_test, 40, 120), np.ones((3, 3), np.uint8))
    return [_compare_one(c, g_ref, g_test, ref_edges, test_edges, alignment.valid_mask,
                         tolerance, threshold) for c in components]


# ----------------------------------------------------------------------------
# Drawing + overall verdict
# ----------------------------------------------------------------------------
def annotate(image_bgr: np.ndarray, results: Sequence[ComponentResult]) -> np.ndarray:
    """Draw boxes on a copy of the image. Red = missing, orange = check, green = present."""
    out = image_bgr.copy()
    H, W = out.shape[:2]
    colours = {STATUS_PRESENT: GREEN, STATUS_MISSING: RED,
               STATUS_UNCERTAIN: ORANGE, STATUS_NOT_CHECKED: GREY}

    overlay = out.copy()
    for r in results:
        if r.status == STATUS_MISSING:
            c = r.component
            cv2.rectangle(overlay, (c.x, c.y), (c.x + c.w, c.y + c.h), RED, -1)
    out = cv2.addWeighted(overlay, 0.25, out, 0.75, 0)

    thick_base = max(2, round(W / 700))
    font_scale = max(0.5, W / 1600 * 0.8)
    for r in results:
        c, col = r.component, colours.get(r.status, GREY)
        thick = thick_base if r.status == STATUS_PRESENT else thick_base * 2
        cv2.rectangle(out, (c.x, c.y), (c.x + c.w, c.y + c.h), col, thick)
        if r.status == STATUS_PRESENT:
            continue
        label = c.name if r.status != STATUS_UNCERTAIN else f"{c.name}?"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = c.y - 6 if c.y - th - base - 6 > 0 else c.y + c.h + th + 6
        cv2.rectangle(out, (c.x, ty - th - 4), (c.x + tw + 6, ty + base), col, -1)
        cv2.putText(out, label, (c.x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


def check_board(ref_bgr: np.ndarray, components: Sequence[Component], test_bgr: np.ndarray,
                threshold: float = 0.55, tolerance: int = 6,
                alignment: Optional[Alignment] = None) -> BoardResult:
    """Full check of one test image. Pass `alignment` to reuse a cached alignment."""
    if alignment is None:
        alignment = align_to_reference(ref_bgr, test_bgr)
    warnings: List[str] = []

    if not alignment.ok:
        results = [_result(c, STATUS_NOT_CHECKED, note="Alignment failed.") for c in components]
        warnings.append(alignment.message)
        return BoardResult(VERDICT_CANNOT_VERIFY, alignment, results,
                           annotate(alignment.warped, results), warnings)

    results = evaluate_components(ref_bgr, components, alignment, threshold, tolerance)
    statuses = [r.status for r in results]
    if STATUS_MISSING in statuses:
        verdict = VERDICT_MISSING
    elif STATUS_UNCERTAIN in statuses:
        verdict = VERDICT_CHECK
        warnings.append("Some components are close to the threshold. Please look at them by eye.")
    else:
        verdict = VERDICT_OK

    if alignment.quality < GOOD_ALIGN_QUALITY:
        warnings.append(f"Alignment quality is only fair ({alignment.quality:.0%}); "
                        "the result may be less reliable.")
        if verdict == VERDICT_OK:
            verdict = VERDICT_CHECK
    return BoardResult(verdict, alignment, results, annotate(alignment.warped, results), warnings)
