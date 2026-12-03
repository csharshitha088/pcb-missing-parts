## How I guided the AI

* I gave the AI one detailed brief: the Task B requirements, the allowed libraries, and the hard
  rules (offline only, no hosted AI, no GPU, no training unless absolutely necessary, no hardcoded
  images or coordinates, understandable by a fresher).
* I asked it to think through the architecture first, to deliver complete files with no pseudocode or
  TODOs, and to review its own work for missing imports, wrong APIs, bad file paths and offline use.
* I told it not to claim perfect detection and to show a warning instead of a false OK. This shaped
  decisions 4 and 5 below.
* I asked for a synthetic demo-data generator but required that the app never depends on it.
* The AI built the project, ran it, and fixed problems it found by running it.



## Decision 1: Drawing boxes in Streamlit

* **What AI suggested:** Use the `streamlit-drawable-canvas` package for real click-and-drag rectangles,
  plus a "type coordinates" mode as a fallback.
* **What I decided:** Use the canvas widget, pin `streamlit==1.38.0` with `streamlit-drawable-canvas==0.9.3`,
  and keep the coordinate fallback.
* **Why:** Plain Streamlit cannot draw rectangles on an image. The widget gives the simple
  rectangle-selection the task asks for. The two package versions are pinned together because the
  widget depends on a Streamlit internal that newer Streamlit versions removed. The fallback means a
  broken widget cannot block the whole app.
* **Evidence / testing:** The pinned versions install together and the page loads (Streamlit
  `AppTest` and a headless server both returned healthy). Running the app also showed that
  `st.image` in Streamlit 1.38 needs `use_column_width`, not `use_container_width`. This was fixed.
* **Relevant chat excerpt:**
  * My request: "Display the image and allow the user to mark component regions using a simple rectangle-selection interface."
  * AI reply: *Paste the AI reply about the drawing widget from your saved chat history.*

## Decision 2: Classical image processing instead of a trained model

* **What AI suggested:** Compare each marked region to the reference using alignment plus image
  comparison. Do not train a detector.
* **What I decided:** No machine-learning model at all.
* **Why:** The brief says "Do not train a model unless absolutely necessary" and the test boards are
  unseen, so there is no labelled data. The user's own reference photo is all the knowledge available.
* **Evidence / testing:** `RESEARCH.md` compares the options. The detector finds the missing parts in
  all the synthetic cases in `selftest.py` without any training step.
* **Relevant chat excerpt:**
  * My request: "Do not train a model unless absolutely necessary." / "The interviewer will test the app with new PCB images that I have never seen."
  * AI reply: *Paste the AI reply about the approach from your saved chat history.*

## Decision 3: Align first with ORB + homography, with ECC as a fallback

* **What AI suggested:** Align test images to the reference with ORB features and RANSAC homography,
  and check how good the alignment really was.
* **What I decided:** Use ORB + homography first, and try ECC alignment if ORB fails or looks weak.
* **Why:** The task requires handling slight camera shifts. ORB is free, fast on CPU and handles
  shift, rotation and tilt. ECC rescues boards with few distinct features.
* **Evidence / testing:** `python selftest.py` passes with a 14 px shift, 1.2 degree rotation, a 60 px shift with
  4 degree rotation, a perspective tilt and a half-resolution test image. The ECC path was also run
  on its own on a shifted and rotated image and gave a global alignment quality of 0.98 and the correct
  missing part. The suite also passes on OpenCV 4.10 and 5.1.
* **Relevant chat excerpt:**
  * My request: "Align test images to the reference using OpenCV feature matching and homography where possible."
  * AI reply: *Paste the AI reply about alignment from your saved chat history.*

## Decision 4: Combine three measures instead of using one

* **What AI suggested:** Normalised template matching inside a small search window, combined with an edge
  comparison and a normalised pixel difference.
* **What I decided:** Combined score = 0.5 x pattern + 0.25 x outline + 0.25 x pixel.
* **Why:** Each measure alone has a weakness. Raw pixel difference breaks with lighting. Edges are
  affected by silkscreen and pads. Template matching alone can be fooled by a similar-looking area.
  Together they were more stable. The small search window absorbs leftover shift.
* **Evidence / testing:** In the synthetic runs, present components scored about 0.93 to 0.99 and
  removed components about 0.15 to 0.21, including with 35 percent uneven lighting, heavy noise and
  blur plus darkness. The weights were chosen by reasoning and synthetic tests. They are not tuned
  on real boards.
* **Relevant chat excerpt:**
  * My request: "Handle image resizing, slight camera shifts, lighting variation, and detection errors as reasonably as possible."
  * AI reply: *Paste the AI reply about scoring from your saved chat history.*

## Decision 5: Show warnings instead of a false "OK"

* **What AI suggested:** Add a "Check by eye" band just below the threshold and a "Cannot verify" result
  when alignment is poor. Downgrade OK to CHECK if alignment is only fair.
* **What I decided:** Keep all three. OK is shown only when alignment is good and every component is
  clearly above the threshold.
* **Why:** In a factory, a false OK (a faulty board passes) is worse than an extra manual check.
  The brief also says to show a clear warning rather than incorrectly reporting OK.
* **Evidence / testing:** In `selftest.py` a random-noise image and a blank grey image both give
  CANNOT VERIFY, never OK.
* **Relevant chat excerpt:**
  * My request: "Do not claim perfect detection. If alignment fails or the result is uncertain, show a clear warning rather than incorrectly reporting OK."
  * AI reply: *Paste the AI reply about uncertainty from your saved chat history.*

## Decision 6: Keep detection code separate from the user interface

* **What AI suggested:** Put all image processing in `detector.py` and keep `app.py` for screens only.
* **What I decided:** Two main files, with a `__main__` guard so that `app.py` can be imported by tests.
* **Why:** It is easier to explain in 20 minutes ("screen" vs "brain"), and the detector can be tested
  without opening a browser.
* **Evidence / testing:** `selftest.py` imports only `detector.py`. A separate test imported the app's
  functions, ran the whole upload-to-result path with fake uploads (OK, MISSING and a corrupt file) and
  checked save/load and the name and size validation.
* **Relevant chat excerpt:**
  * My request: "Keep the implementation understandable enough for a fresher to explain." / "Make the code easy to explain in a 20-minute interview."
  * AI reply: *Paste the AI reply about structure from your saved chat history.*

## Decision 7: Synthetic demo data that the app never uses

* **What AI suggested:** Include a small generator that draws a fake board with removable parts, and use
  it only for testing and demos.
* **What I decided:** Keep it in `demo_data/`, not imported by `app.py` or `detector.py`. The app always
  starts from what the user uploads and draws.
* **Why:** It allows repeatable tests (including shifted, noisy and darker photos) without real board
  images, while respecting "do not hardcode sample images or component locations".
* **Evidence / testing:** `python selftest.py` generates the images in a temporary folder and checks the
  detector against them. The component positions in the generator are used only to check results.
* **Relevant chat excerpt:**
  * My request: "Include a small synthetic demo-data generator if useful, but never make the application depend on generated demo data."
  * AI reply: *Paste the AI reply about demo data from your saved chat history.*

## Decision 8: Pinned dependencies and Python version

* **What AI suggested:** Pin the versions that work together and recommend Python 3.11 or 3.12.
* **What I decided:** `requirements.txt` pins Streamlit and the canvas widget, limits Pillow below 11 and
  allows OpenCV 4.9 up to 5.x. The README recommends Python 3.11 or 3.12.
* **Why:** The drawing widget breaks with newer Streamlit, and Streamlit 1.38 needs Pillow below 11.
  Pillow 10.x has no ready-made Python 3.13 build.
* **Evidence / testing:** Installed and run on Python 3.12 only. **Python 3.11 was not run here**, so test
  it on your machine if that is what you will use.
* **Relevant chat excerpt:**
  * My request: "Make sure the code is compatible with Python 3.11 or newer."
  * AI reply: *Paste the AI reply about versions from your saved chat history.*

