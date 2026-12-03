"""
app.py - Streamlit user interface for the PCB Missing Component Checker.

All image processing lives in detector.py. This file only handles the screen:
    Step 1: upload a reference image, draw + name component boxes, save.
    Step 2: upload up to 3 test images and see which components are missing.

Run with:  streamlit run app.py
Works fully offline: no network calls are made by this project.
"""
from __future__ import annotations

import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import detector as det

try:  # drawing widget; if it is missing we fall back to typing coordinates
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except Exception:  # pragma: no cover - depends on the local installation
    CANVAS_AVAILABLE = False

DATA_DIR = Path(__file__).parent / "saved_reference"
REF_FILE = DATA_DIR / "reference.png"
COMP_FILE = DATA_DIR / "components.json"
IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]
MAX_TEST_IMAGES = 3
MAX_CANVAS_WIDTH = 900


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def digest(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def preview_boxes(img: np.ndarray, comps: List[det.Component]) -> np.ndarray:
    """Reference image with blue boxes and names (used for review only)."""
    out = img.copy()
    scale = max(0.5, img.shape[1] / 1600 * 0.8)
    for c in comps:
        cv2.rectangle(out, (c.x, c.y), (c.x + c.w, c.y + c.h), (255, 120, 0), 2)
        cv2.putText(out, c.name, (c.x, max(15, c.y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 120, 0), 2, cv2.LINE_AA)
    return out


def build_components(boxes: List[dict], width: int, height: int) -> List[det.Component]:
    """Validate the boxes drawn by the user and turn them into Components."""
    if not boxes:
        raise ValueError("Please mark at least one component.")
    comps, seen = [], set()
    for i, b in enumerate(boxes, 1):
        name = str(b["name"]).strip()
        if not name:
            raise ValueError(f"Box {i} has no name. Please type a name for every box.")
        if name.lower() in seen:
            raise ValueError(f"The name '{name}' is used more than once. Names must be different.")
        seen.add(name.lower())
        x0, y0 = max(0, round(b["x"])), max(0, round(b["y"]))
        x1, y1 = min(width, round(b["x"] + b["w"])), min(height, round(b["y"] + b["h"]))
        if x1 - x0 < det.MIN_BOX_SIZE or y1 - y0 < det.MIN_BOX_SIZE:
            raise ValueError(f"Box '{name}' is too small (at least {det.MIN_BOX_SIZE}x"
                             f"{det.MIN_BOX_SIZE} pixels) or outside the image.")
        comps.append(det.Component(name, x0, y0, x1 - x0, y1 - y0))
    return comps


def save_reference(img: np.ndarray, comps: List[det.Component]) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    if not cv2.imwrite(str(REF_FILE), img):
        raise OSError("Could not write the reference image to disk.")
    payload = {"image_size": [img.shape[1], img.shape[0]],
               "components": [asdict(c) for c in comps]}
    COMP_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_saved_reference() -> Tuple[np.ndarray, List[det.Component]]:
    if not REF_FILE.exists() or not COMP_FILE.exists():
        raise FileNotFoundError("No saved reference was found.")
    img = det.load_image(REF_FILE)
    try:
        payload = json.loads(COMP_FILE.read_text(encoding="utf-8"))
        comps = [det.Component(str(c["name"]), int(c["x"]), int(c["y"]),
                               int(c["w"]), int(c["h"])) for c in payload["components"]]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"The saved components file is damaged ({exc}).") from exc
    if not comps:
        raise ValueError("The saved reference has no components.")
    if payload.get("image_size") != [img.shape[1], img.shape[0]]:
        raise ValueError("The saved image and coordinates do not match. Please save again.")
    return img, comps


def activate_reference(img: np.ndarray, comps: List[det.Component]) -> None:
    st.session_state["ref_img"] = img
    st.session_state["components"] = comps
    st.session_state["ref_id"] = digest(img.tobytes())
    st.session_state["align_cache"] = {}


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
def sidebar() -> Tuple[float, int]:
    with st.sidebar:
        st.header("Settings")
        threshold = st.slider(
            "Detection threshold", 0.30, 0.90, 0.55, 0.01,
            help="A component is 'present' when its similarity score is at least this value. "
                 "Raise it if missing parts are being overlooked. Lower it if good parts "
                 "are being flagged.")
        with st.expander("Advanced"):
            tolerance = st.slider(
                "Search tolerance (pixels)", 0, 20, 6,
                help="How far a component may have moved in the photo and still be matched.")
        st.divider()
        st.subheader("Active reference")
        comps = st.session_state.get("components")
        if comps:
            st.success(f"{len(comps)} components ready.")
        else:
            st.warning("No reference yet. Complete Step 1.")
        if REF_FILE.exists() and COMP_FILE.exists():
            if st.button("Load previously saved reference"):
                try:
                    img, saved = load_saved_reference()
                    activate_reference(img, saved)
                    st.rerun()
                except (OSError, ValueError) as exc:
                    st.error(str(exc))
    return threshold, tolerance


# ----------------------------------------------------------------------------
# Step 1 - reference + components
# ----------------------------------------------------------------------------
def boxes_from_canvas(img: np.ndarray, rid: str) -> List[dict]:
    """Let the user drag rectangles on the image, then ask for a name for each."""
    h, w = img.shape[:2]
    disp_w = min(MAX_CANVAS_WIDTH, w)
    scale = disp_w / w
    disp_h = round(h * scale)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).resize((disp_w, disp_h))
    st.caption("Click and drag on the picture to draw a box around each component. "
               "Use the toolbar below the picture to undo or clear.")
    result = st_canvas(fill_color="rgba(255, 165, 0, 0.2)", stroke_width=2,
                       stroke_color="#ff2d2d", background_image=pil, update_streamlit=True,
                       height=disp_h, width=disp_w, drawing_mode="rect", key=f"canvas_{rid}")
    objects = [o for o in (result.json_data or {}).get("objects", []) if o.get("type") == "rect"]
    if not objects:
        return []
    st.subheader("Name each box")
    boxes, cols = [], st.columns(3)
    for i, o in enumerate(objects):
        name = cols[i % 3].text_input(f"Box {i + 1}", key=f"name_{rid}_{i}",
                                      placeholder="e.g. R1, C3, U2")
        boxes.append({"name": name,
                      "x": o["left"] / scale, "y": o["top"] / scale,
                      "w": o["width"] * o.get("scaleX", 1) / scale,
                      "h": o["height"] * o.get("scaleY", 1) / scale})
    return boxes


def boxes_from_numbers(img: np.ndarray) -> List[dict]:
    """Fallback: add boxes by typing x, y, width, height (in image pixels)."""
    h, w = img.shape[:2]
    boxes: List[dict] = st.session_state.setdefault("manual_boxes", [])
    st.caption(f"The image is {w} x {h} pixels. (0, 0) is the top-left corner.")
    with st.form("add_box", clear_on_submit=True):
        c = st.columns([2, 1, 1, 1, 1])
        name = c[0].text_input("Name", placeholder="e.g. R1")
        x = c[1].number_input("x", 0, w - 1, 0)
        y = c[2].number_input("y", 0, h - 1, 0)
        bw = c[3].number_input("width", det.MIN_BOX_SIZE, w, 60)
        bh = c[4].number_input("height", det.MIN_BOX_SIZE, h, 40)
        if st.form_submit_button("Add component"):
            boxes.append({"name": name, "x": x, "y": y, "w": bw, "h": bh})
    for i, b in enumerate(list(boxes)):
        c = st.columns([5, 1])
        c[0].write(f"**{b['name'] or '(no name)'}**  x={b['x']}, y={b['y']}, "
                   f"w={b['w']}, h={b['h']}")
        if c[1].button("Remove", key=f"rm_{i}"):
            boxes.pop(i)
            st.rerun()
    if boxes:
        shown = [det.Component(b["name"] or "?", int(b["x"]), int(b["y"]),
                               int(b["w"]), int(b["h"])) for b in boxes]
        st.image(preview_boxes(img, shown), channels="BGR", use_column_width=True)
    return boxes


def setup_tab() -> None:
    st.markdown("**1.** Upload a photo of a good board.  **2.** Draw a box around every "
                "component you want checked.  **3.** Type a name for each box.  "
                "**4.** Click *Save*.")
    upload = st.file_uploader("Reference image (a good board)", type=IMAGE_TYPES, key="ref_upload")
    if upload is not None:
        data = upload.getvalue()
        rid = digest(data)
        if st.session_state.get("draft_id") != rid:
            try:
                st.session_state["draft_img"] = det.load_image(io.BytesIO(data))
                st.session_state["draft_id"] = rid
                st.session_state["manual_boxes"] = []
            except ValueError as exc:
                st.error(str(exc))
                return

    active = st.session_state.get("ref_img")
    draft = st.session_state.get("draft_img") if upload is not None else None
    if draft is None:
        if active is not None:
            with st.expander("Current reference and components", expanded=True):
                st.image(preview_boxes(active, st.session_state["components"]),
                         channels="BGR", use_column_width=True)
        else:
            st.info("Upload a reference image to begin.")
        return

    rid = st.session_state["draft_id"]
    options = ["Draw on the image", "Type coordinates"] if CANVAS_AVAILABLE else ["Type coordinates"]
    mode = st.radio("How do you want to mark components?", options, horizontal=True)
    boxes = boxes_from_canvas(draft, rid) if mode == options[0] and CANVAS_AVAILABLE \
        else boxes_from_numbers(draft)

    if st.button("Save reference and components", type="primary"):
        try:
            comps = build_components(boxes, draft.shape[1], draft.shape[0])
            save_reference(draft, comps)
            activate_reference(draft.copy(), comps)
            st.success(f"Saved {len(comps)} components. Go to Step 2 to check boards.")
        except (ValueError, OSError) as exc:
            st.error(str(exc))


# ----------------------------------------------------------------------------
# Step 2 - checking test images
# ----------------------------------------------------------------------------
def verdict_banner(board: det.BoardResult, results_count: int) -> None:
    v = board.verdict
    if v == det.VERDICT_OK:
        st.markdown(
            "<div style='background:#1b8a3a;color:#fff;padding:14px;border-radius:10px;"
            "text-align:center;font-size:44px;font-weight:800;'>OK</div>",
            unsafe_allow_html=True)
        st.success(f"All {results_count} components were found.")
    elif v == det.VERDICT_MISSING:
        names = ", ".join(r.component.name for r in board.results
                          if r.status == det.STATUS_MISSING)
        st.error(f"MISSING: {names}")
    elif v == det.VERDICT_CHECK:
        names = ", ".join(r.component.name for r in board.results
                          if r.status == det.STATUS_UNCERTAIN)
        msg = f"CHECK BY EYE: {names}" if names else "CHECK BY EYE: the result is uncertain."
        st.warning(msg)
    else:
        st.warning("CANNOT VERIFY this image. No OK/MISSING result is given.")
    for w in board.warnings:
        st.warning(w)


def result_rows(board: det.BoardResult) -> List[Dict[str, str]]:
    icons = {det.STATUS_PRESENT: "✅ Present", det.STATUS_MISSING: "❌ MISSING",
             det.STATUS_UNCERTAIN: "⚠️ Check by eye", det.STATUS_NOT_CHECKED: "— Not checked"}
    rows = []
    for r in board.results:
        checked = r.status != det.STATUS_NOT_CHECKED
        rows.append({"Component": r.component.name, "Status": icons[r.status],
                     "Similarity": f"{r.score:.0%}" if checked and not r.note else "—",
                     "Note": r.note})
    return rows


def detail_rows(board: det.BoardResult) -> List[Dict[str, str]]:
    return [{"Component": r.component.name, "Combined": f"{r.score:.2f}",
             "Pattern match": f"{r.ncc:.2f}",
             "Outline match": "n/a" if r.edge is None else f"{r.edge:.2f}",
             "Pixel match": f"{r.diff:.2f}"}
            for r in board.results if r.status != det.STATUS_NOT_CHECKED and not r.note]


def show_one_test(index: int, upload, threshold: float, tolerance: int) -> None:
    st.subheader(f"Test image {index}: {upload.name}")
    data = upload.getvalue()
    try:
        test = det.load_image(io.BytesIO(data))
    except ValueError as exc:
        st.error(f"{upload.name}: {exc}")
        return

    ref, comps = st.session_state["ref_img"], st.session_state["components"]
    cache: dict = st.session_state.setdefault("align_cache", {})
    key = (st.session_state["ref_id"], digest(data))
    try:
        if key not in cache:
            if len(cache) > 12:
                cache.clear()
            with st.spinner("Aligning image to the reference..."):
                cache[key] = det.align_to_reference(ref, test)
        board = det.check_board(ref, comps, test, threshold, tolerance, alignment=cache[key])
    except Exception as exc:  # last-resort guard so one bad file never crashes the page
        st.error(f"Unexpected problem while checking {upload.name}: {exc}")
        return

    left, right = st.columns([3, 2])
    with left:
        st.image(board.annotated, channels="BGR", use_column_width=True,
                 caption="Red = missing, orange = check by eye, green = present "
                         "(photo is shown aligned to the reference)")
        ok, png = cv2.imencode(".png", board.annotated)
        if ok:
            st.download_button("Download marked image", png.tobytes(),
                               file_name=f"result_{Path(upload.name).stem}.png",
                               mime="image/png", key=f"dl_{index}")
    with right:
        verdict_banner(board, len(comps))
        st.dataframe(result_rows(board), use_container_width=True, hide_index=True)
        with st.expander("Details (how each score was made)"):
            st.write(f"Alignment: {board.alignment.message}")
            if detail_rows(board):
                st.dataframe(detail_rows(board), use_container_width=True, hide_index=True)
    st.divider()


def check_tab(threshold: float, tolerance: int) -> None:
    if st.session_state.get("ref_img") is None:
        st.info("Complete Step 1 first (or load a saved reference from the sidebar).")
        return
    st.markdown("Upload up to 3 photos of the same board, taken the same way as the reference.")
    uploads = st.file_uploader("Test images", type=IMAGE_TYPES, accept_multiple_files=True,
                               key="test_upload")
    if not uploads:
        return
    if len(uploads) > MAX_TEST_IMAGES:
        st.warning(f"Only the first {MAX_TEST_IMAGES} images are checked.")
        uploads = uploads[:MAX_TEST_IMAGES]
    for i, up in enumerate(uploads, 1):
        show_one_test(i, up, threshold, tolerance)


# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="PCB Missing Component Checker", page_icon="🔍",
                       layout="wide")
    st.title("PCB Missing Component Checker")
    st.caption("Works offline. Results are a decision aid: always look at warnings.")
    threshold, tolerance = sidebar()
    tab1, tab2 = st.tabs(["Step 1: Set up reference board", "Step 2: Check boards"])
    with tab1:
        setup_tab()
    with tab2:
        check_tab(threshold, tolerance)


if __name__ == "__main__":
    main()
