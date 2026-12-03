# PCB Missing Component Checker

A small offline web app for a factory line with a fixed camera. You show it one good
board, mark and name the components, and it then tells you which named components are
missing from up to 3 test photos of the same board.

* 100% offline after installation. No cloud, no online API, no AI service, no GPU.
* Pure image processing with Python, OpenCV, NumPy, Pillow and Streamlit. No model training.
* Never says "OK" when it is unsure. It shows a warning instead.

## What you need

* Python **3.11 or 3.12** (3.12 recommended). Python 3.13 is not recommended because the pinned
  Pillow version has no ready-made 3.13 build.
* About 500 MB of disk space for the libraries.
* Internet **only once**, to install the libraries. After that the app runs with no network.

## Installation

Open a terminal in this project folder.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell refuses to run the activate script, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first, or use Command Prompt and
`.venv\Scripts\activate.bat`.

## Run the app

```bash
streamlit run app.py
```

The browser opens at <http://localhost:8501>. If it does not, open that address yourself.
To stop the app press `Ctrl + C` in the terminal.

## How to use it

1. **Step 1: Set up reference board**
   1. Upload a clear photo of a good board.
   2. Click and drag to draw a box around each component you want checked.
   3. Type a name for each box (for example `R1`, `C3`, `U2`). Names must be different.
   4. Click **Save reference and components**. They are stored in the `saved_reference/` folder,
      so you can use **Load previously saved reference** in the sidebar next time.
   * If drawing does not work in your browser, choose **Type coordinates** instead.
2. **Step 2: Check boards**
   1. Upload up to 3 photos of boards, taken the same way as the reference.
   2. Read the result for each photo:
      * Big green **OK** = every component was found.
      * Red box and **MISSING: name** = those components are missing.
      * Orange **Check by eye** = the program is not sure. Look at the board yourself.
      * Yellow **CANNOT VERIFY** = the photo could not be lined up with the reference. No OK/MISSING answer is given.
3. **Detection threshold** (left sidebar): the minimum similarity for a component to count as present.
   Raise it if missing parts are overlooked. Lower it if good parts are flagged.

## Tips for good results

* Use the same camera, distance, angle and roughly the same lighting for reference and test photos.
* Draw boxes slightly larger than the component, but do not include large empty board areas.
* Boxes on plain areas with almost no detail cannot be judged. The app tells you if this happens.

## Try it without a real board (optional)

```bash
python demo_data/make_demo_data.py
```

This writes synthetic images to `demo_data/output/`. Upload `reference.png` as the reference and
mark a few parts yourself, then upload the `test_*.png` files. The app never needs these files.

## Check that the detector works

```bash
python selftest.py
```

It generates synthetic boards (shifted, rotated, tilted, noisy, darker, half resolution), runs the
same detection code as the app, and prints PASS or FAIL for each case.

## Project files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit screens (upload, draw, results) |
| `detector.py` | All image processing: loading, alignment, comparison, drawing |
| `demo_data/make_demo_data.py` | Synthetic demo images (optional, not used by the app) |
| `selftest.py` | Automatic tests using the synthetic images |
| `requirements.txt` | Pinned dependencies |
| `ARCHITECTURE.md`, `RESEARCH.md`, `AI_COLLAB.md` | Design, research and AI-collaboration notes |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ImportError: cannot import name 'image_to_url'` | Wrong Streamlit version. Run `pip install -r requirements.txt` again. |
| Drawing area stays blank | Reload the page, or use **Type coordinates**. |
| "CANNOT VERIFY" for a good photo | Photo is too different from the reference (angle, zoom, other board). Retake it like the reference. |
| Good parts flagged as missing | Lower the threshold a little, or increase *Search tolerance* under Advanced. |
| Missing parts reported as present | Raise the threshold, or draw the box tighter around the part. |

## Known limits

See "Limitations" in `ARCHITECTURE.md`. In short: this is a decision aid for a fixed camera, not
a certified inspection system.
