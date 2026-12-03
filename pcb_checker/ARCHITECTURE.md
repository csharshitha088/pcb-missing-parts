# Architecture

## Goal

Given one good reference photo with named component boxes, report which named components are
missing from new photos of the same board, taken by the same fixed camera. Everything runs on a
normal CPU with no network access.

## Diagram

```mermaid
flowchart TD
    subgraph UI["app.py (Streamlit screens)"]
        A[Upload reference image] --> B[Draw boxes + type names]
        B --> C[Validate names and sizes]
        C --> D[(saved_reference/<br/>reference.png + components.json)]
        E[Upload up to 3 test images] --> F[Threshold + tolerance sliders]
        R[Result banner, table, marked image]
    end

    subgraph CORE["detector.py (OpenCV + NumPy)"]
        L[load_image<br/>EXIF fix, resize to max 1600 px]
        AL[align_to_reference]
        AL1[ORB features + ratio test<br/>RANSAC homography]
        AL2[ECC affine fallback]
        Q{Alignment quality<br/>good enough?}
        EV[evaluate_components]
        M1[Pattern match: NCC in small search window]
        M2[Outline match: Canny edges]
        M3[Pixel match: normalised difference]
        S[Combined similarity score]
        T{Compare with threshold}
        V[Verdict: OK / MISSING / CHECK / CANNOT VERIFY]
        AN[annotate: red / orange / green boxes]
    end

    D --> L
    E --> L
    L --> AL --> AL1
    AL1 -->|fails or weak| AL2
    AL1 --> Q
    AL2 --> Q
    Q -->|no| V
    Q -->|yes| EV
    EV --> M1 & M2 & M3 --> S --> T --> V
    F --> T
    V --> AN --> R
```

## Modules

| Module | Responsibility | Why separate |
|--------|----------------|--------------|
| `app.py` | Screens, drawing widget, validation of user input, saving/loading the reference, showing results | Contains no image-processing maths, so it is easy to read |
| `detector.py` | Loading, alignment, scoring, drawing boxes, final verdict | Has no Streamlit code, so `selftest.py` can test it directly |
| `demo_data/make_demo_data.py` | Makes synthetic boards for demos and tests | Optional. The app never imports it |
| `selftest.py` | Automatic PASS/FAIL checks | Evidence that the detector works and that it refuses bad input |

## How detection works

1. **Load**: each image is read with Pillow, rotated by its EXIF tag, converted to BGR and shrunk so
   its longest side is at most 1600 px.
2. **Align**: the test image is resized to the reference size. ORB finds corner-like features in both
   images, the Lowe ratio test keeps only clear matches, and RANSAC fits a homography (a perspective
   transform) while ignoring wrong matches. If that fails, ECC alignment is tried. The best result
   is judged by a *global similarity* between the reference and the aligned test photo. If it is
   below 0.50 the image is rejected as "CANNOT VERIFY".
3. **Compare**: for every named box, the reference patch is compared with the same place in the aligned
   test photo. Both images are first converted to grayscale and evened out with CLAHE.
   * *Pattern match*: normalised cross-correlation, searched +/- a few pixels so tiny leftover shifts
     do not matter. Ignores brightness and contrast changes.
   * *Outline match*: what fraction of the reference's Canny edges also appear in the test image.
   * *Pixel match*: average difference after both patches are normalised.
   * Combined score = 0.5 x pattern + 0.25 x outline + 0.25 x pixel (outline is skipped if the box has
     almost no edges).
4. **Decide**: score >= threshold gives *present*. Between threshold - 0.06 and threshold gives
   *check by eye*. Lower gives *missing*.
5. **Verdict**: any missing means MISSING. Otherwise any "check" means CHECK. Otherwise OK. An OK is
   also downgraded to CHECK if alignment quality is only fair (below 0.65).

## Design decisions and trade-offs

| Decision | Benefit | Cost / trade-off |
|----------|---------|------------------|
| Classical image processing, no neural network | No training data, no GPU, fully explainable, works on any new board after one reference | Cannot recognise *what* a part is. Only "does this box still look like the reference?" |
| Compare against the user's own reference | Works on boards never seen before, nothing hardcoded | Needs one good reference photo and consistent photographing |
| ORB + RANSAC homography | Free (no patent issues), fast on CPU, handles shift, rotation, perspective | Needs enough texture. Repeating patterns can confuse it |
| ECC fallback | Rescues boards with few features and small shifts | Slower. Only converges for small misalignments |
| Three combined measures | One measure alone is fooled in some cases (e.g. lighting or pad patterns) | More constants to explain. Weights are chosen by reasoning and synthetic tests, not learned |
| Small search window | Tolerates residual shift after alignment | A large window could match a neighbouring look-alike and hide a missing part, so the default is small (6 px) |
| One global threshold slider | Simple for factory staff | Components differ in contrast. One value will not be perfect for all |
| "Check by eye" band and "Cannot verify" | Avoids false OK, which is the costly mistake | More manual checks when images are borderline |
| Result shown on the aligned photo | Boxes line up exactly with the marked regions | The picture is slightly warped compared with the raw photo |
| Pinned Streamlit 1.38.0 + drawable-canvas 0.9.3 | Real click-and-drag rectangles in the browser | Older Streamlit version, and an extra third-party package. "Type coordinates" is the fallback |
| Reference stored as PNG + JSON in `saved_reference/` | Survives restarts, easy to inspect | Only one saved reference at a time |
| Images capped at 1600 px | Keeps each check to roughly a second on a laptop | Very tiny components in huge photos lose some detail |

## Limitations

* Only **presence or absence** is checked. A wrong part, wrong value, rotated or slightly misplaced
  part may still look "present".
* Developed and tested on **synthetic boards**. It has not been validated on real factory images,
  so thresholds on real boards must be tuned and checked by a person.
* Works best with a fixed camera. Very different angle, zoom, blur or glare can lead to "CANNOT VERIFY"
  or wrong results.
* A missing part that leaves a very similar-looking area (for example pads or silkscreen of a similar
  pattern in a box that is drawn too large) can score as present.
* Boxes on nearly flat, low-detail areas cannot be judged and are marked "check by eye".
* Strong shadows, glare, or very shiny parts change local appearance and can raise false alarms.
* A single global threshold is used for every component.
* The result is a decision aid. It is not a certified inspection system.
