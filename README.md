# Cyber-SHIP Gaze Lab

Browser tool for comparing where two navigators look on the Cyber-SHIP Lab bridge when an alarm sounds (NY/NJ Harbour container-ship geohack scenario, University of Plymouth).

Everything runs in the browser. Participant files are read locally and never uploaded anywhere.

## Use

1. Open `index.html` (GitHub Pages, any static web server, or double-click it).
2. Pick **Scenario 1** (gradual GNSS spoof) or **Scenario 2** (sudden loss of steering and propulsion). The window, event wording and scoring rubric follow the scenario.
3. Load each participant (maximum 2), with their name, role (Master, Pilot, Officer of the Watch, Navigation, Helmsman, Other) and experience:
   - **First time:** drop the Pupil Labs Neon **Timeseries Data + Scene Video** export folder and enter the alarm time (m:ss into the recording). The app trims both people to the same window around the alarm (default 30 s before, 150 s after) and maps every scene-camera frame onto the bridge photo.
   - **Next time:** drop the processed `.json` file saved from the Analysis page. It opens instantly. Add the scene video as well if you want it shown.
4. **Analysis:** overlaid or side-by-side heat maps that build over time, live gaze, per-area strips, scan measures and entropy. When speech is available, live captions under the view show what is being said and where the speaker was looking. Download the current view as an image, or record the replay as a video.
5. **Audio:** check and confirm the automatic transcript (see below).
6. **Feedback:** rubric scores (v0.4, provisional, specific to scenario and role) and two training priorities per person. Master, Pilot, Officer of the Watch and Navigation are scored on the nine-dimension command team profile. The helmsman is scored on five gaze dimensions built around the helm task, plus the time to the first spoken report, scored from the transcript.
7. **About:** the research behind the project, the two scenarios and the rationale for each rubric dimension.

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

## Speech (Audio tab)

The Neon scene video carries the audio from the glasses. When a scene video is loaded, the app transcribes it automatically in the background: nothing extra to upload.

- Only the analysis window is transcribed (by default 30 s before to 150 s after the event), so the pre-task chatter is skipped.
- It runs in the browser on your own computer (Silero VAD finds speech, Whisper small.en int8 transcribes it, through ONNX Runtime Web). Audio never leaves the machine.
- The first time, the browser downloads the speech model (about 250 MB, `assets/asr/small.en/`). It is cached after that. Expect one to three minutes per participant, depending on the computer.
- The app must be opened from a web address (GitHub Pages or a local server), not by double-clicking the file.

**Audio tab.** Pick a participant, listen to each line (or click the waveform), correct the words, the tag and the timing (0.2 s steps), and tick each line. Press **Confirm transcript** when done. Until then, speech measures on the Feedback page are marked provisional. **Save processed file** keeps the transcript and your corrections, so the next load skips transcription.

Each line is tagged by keyword (Report, Action, Question, Talk). "Gaze before speaking" is the area looked at most in the 2 s before the line starts. Feedback shows the first report of the problem, the first action stated and the number of questions; the helmsman's communication row is scored from the first report.

The microphone hears everyone near the wearer, so a transcript is the speech around a person, not only their own words.

`tools/transcribe.py` does the same offline with a larger model (Whisper large-v3-turbo), if you prefer. Its `*_transcript.json` or `.csv` can be dropped in with a participant's files.

## Privacy

Do not commit processed participant files (`*_processed.json`), transcripts (`*_transcript.*`) or raw exports to this repository. Voices are identifiable: check that your ethics approval covers transcription. `.gitignore` excludes the common names.

## Files

- `index.html`: the app
- `assets/reference.jpg`: the bridge reference photo (the coordinate space for areas of interest and gaze)
- `assets/cybership-lab.jpg`: homepage image
- `assets/plymouth-logo-white-2.png`: University logo
- `assets/about/`: recoloured bridge cut-outs for the About page
- `assets/opencv.js`: OpenCV.js 4.10 (Apache 2.0), loaded on demand for mapping
- `assets/asr/`: speech worker, Silero VAD and Whisper small.en (int8, from sherpa-onnx, embedding re-quantised to int8, split into 24 MB parts)
- `assets/ort/`: ONNX Runtime Web 1.22 (MIT)
- `tools/transcribe.py`: optional offline speech-to-text for Neon exports
