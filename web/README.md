# Cyber-SHIP Gaze Lab

Browser tool for comparing where two navigators look on the Cyber-SHIP Lab bridge when an alarm sounds (NY/NJ Harbour container-ship geohack scenario, University of Plymouth).

Everything runs in the browser. Participant files are read locally and never uploaded anywhere.

## Use

1. Open `index.html` (GitHub Pages, or any static web server).
2. Load each participant (maximum 2) on the Home page:
   - **First time:** drop the Pupil Labs Neon **Timeseries Data + Scene Video** export folder and enter the alarm time (m:ss into the recording). The app trims both people to the same window around the alarm (default 30 s before, 150 s after) and maps every scene-camera frame onto the bridge photo.
   - **Next time:** drop the processed `.json` file saved from the Analysis page. It opens instantly. Add the scene video as well if you want it shown.
3. **Analysis:** overlaid or side-by-side heat maps that build over time, live gaze, per-area strips, scan measures and entropy. Download the current view as an image, or record the replay as a video.
4. **Feedback:** rubric scores (v0.2, provisional) and two training priorities per person.

## Files per participant

| File | Needed for |
| --- | --- |
| `gaze.csv` | Required |
| Scene video `*.mp4` (not the gaze-overlay render) | Required for mapping |
| `world_timestamps.csv` or `info.json` | Required for timing |
| `fixations.csv` | Entropy, cross-check and rubric scores |
| `blinks.csv`, `saccades.csv` | Workload and saccade measures (optional) |

## Method

Gaze is binned at 10 Hz (median of 200 Hz samples, blinks and not-worn samples removed). Scene frames at 5 or 10 frames/s are matched to `assets/reference.jpg` with OpenCV.js (AKAZE features, ratio-test matching, RANSAC homography, local refinement around the gaze point). Against the original Python SIFT pipeline, the browser mapping agrees to a median of about 6 px on the 3391 px reference photo.

Entropy uses fixations mapped to four area groups (navigation displays, instruments, controls and panels, outside view), normalised by log2(4).

## Privacy

Do not commit processed participant files (`*_processed.json`) or raw exports to this repository. `.gitignore` excludes the common names.

## Files

- `index.html`: the app
- `assets/reference.jpg`: the bridge reference photo (the coordinate space for areas of interest and gaze)
- `assets/cybership-lab.jpg`: homepage image
- `assets/plymouth-logo-white-2.png`: University logo
- `assets/opencv.js`: OpenCV.js 4.10 (Apache 2.0), loaded on demand for mapping
