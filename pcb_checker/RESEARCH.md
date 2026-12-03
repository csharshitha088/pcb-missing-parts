# Research: choosing an approach

The task: the user marks components on one good reference photo, then we must find which ones are
missing in new photos. There is **no labelled data**, no GPU, no internet at run time, and the
boards are never seen in advance. The approaches below were compared against those constraints.

## Approaches compared

| Approach | Idea | Strengths | Weaknesses for this task | Decision |
|----------|------|-----------|--------------------------|----------|
| **Plain image differencing** | Subtract test from reference, look for large differences | Very simple, easy to explain | Any shift of a few pixels or a lighting change lights up the whole picture | Used only as one small part (normalised "pixel match"), never alone |
| **Template matching** | Slide the reference patch over the test image and find the best normalised correlation | Handles small shifts, ignores brightness/contrast (with the normalised form), built into OpenCV | Cannot fix rotation or perspective by itself. A small window is needed or it may match something else | **Selected** (as the main "pattern match", inside a small search window) |
| **Feature matching + homography** | Detect keypoints (ORB, SIFT...), match them, fit a perspective transform with RANSAC | Aligns whole images despite shift, rotation, tilt, resolution change. Robust to a few missing parts | Needs texture. Repeating patterns can mislead | **Selected** for alignment (ORB) |
| **ECC image alignment** | Directly maximise correlation between images to find an affine/homography transform | Works without keypoints. Sub-pixel accurate | Needs a roughly aligned start. Slower | **Selected** as fallback only |
| **Edge / structural comparison** | Compare Canny edges or structural similarity of patches | Less sensitive to lighting than raw pixels. Shows outlines of components | Silkscreen and pads add edges on bare boards, so it is not decisive alone | **Selected** as the "outline match" |
| **Object detection (e.g. YOLO) / classification CNN** | Train a network to find or classify components | Can identify part types and defects. Can cope with big variation | Needs many labelled images of each board type, usually a GPU to train, and the requirement says boards are new and unseen. Would break "no training unless absolutely necessary" | Rejected |
| **Anomaly detection with deep features or autoencoders** | Learn what a good board looks like, flag differences | No defect labels needed | Still needs a trained model and several good images per board. Harder to explain in an interview | Rejected |

## Why this combination

* The reference photo is the only knowledge we have, so *compare to the reference* is the natural fit.
* Fixed-camera setups are mostly off by small shifts, small rotations and lighting changes. Feature
  alignment removes most of that, template matching removes the rest, and normalisation removes lighting.
* Every step has a plain-language explanation and can be tested on its own.
* A global alignment-quality check lets the app say "I can't tell" instead of guessing.

## Sources

Official documentation (OpenCV):

* Feature matching + homography tutorial: https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html
* ORB (Oriented FAST and Rotated BRIEF) tutorial: https://docs.opencv.org/4.x/d1/d89/tutorial_py_orb.html
* Template matching tutorial: https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html
* Canny edge detection tutorial: https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html
* Histogram equalization and CLAHE: https://docs.opencv.org/4.x/d5/daf/tutorial_py_histogram_equalization.html
* Motion analysis and object tracking (includes `findTransformECC`): https://docs.opencv.org/4.x/dc/d6b/group__video__track.html

Papers:

* Rublee, Rabaud, Konolige, Bradski. *ORB: An efficient alternative to SIFT or SURF.* ICCV 2011. https://doi.org/10.1109/ICCV.2011.6126544
* Fischler, Bolles. *Random sample consensus: a paradigm for model fitting...* Communications of the ACM, 1981 (RANSAC). https://doi.org/10.1145/358669.358692
* Evangelidis, Psarakis. *Parametric image alignment using enhanced correlation coefficient maximization.* IEEE TPAMI, 2008. https://doi.org/10.1109/TPAMI.2008.113
* Redmon, Divvala, Girshick, Farhadi. *You Only Look Once: Unified, Real-Time Object Detection.* 2015. https://arxiv.org/abs/1506.02640
* Huang, Wei. *A PCB Dataset for Defects Detection and Classification.* 2019. https://arxiv.org/abs/1901.08204

Tools:

* Streamlit documentation: https://docs.streamlit.io
* streamlit-drawable-canvas (rectangle drawing widget): https://github.com/andfanilo/streamlit-drawable-canvas

> Note: the links above were written from the author's knowledge of these well-known references, and
> the sandbox used to build this project had no general web access to open them. Please click each
> one once before submitting and remove any that do not open.
