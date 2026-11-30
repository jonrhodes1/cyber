#!/usr/bin/env python3
"""
Cyber-SHIP Gaze Lab: transcribe the audio from a Pupil Labs Neon export.

Runs entirely on this computer. Audio never leaves the machine.
Speech is found with Silero VAD and transcribed with Whisper large-v3-turbo
(int8, via sherpa-onnx). Models download once from the sherpa-onnx GitHub
releases into ~/.cache/cybership/.

Usage
  python3 transcribe.py "<Neon export folder>" --event 6:48 --name Participant_1
  python3 transcribe.py "<Neon export folder>"            # whole recording

Output (next to the export folder unless --out is given)
  <name>_transcript.json   load this in the app with the participant's files
  <name>_transcript.csv    the same lines, for checking and correcting by hand.
                           Edit text or add a tag (report, action, question,
                           other), then load the CSV instead of the JSON.

Times are seconds from the start of the recording, the same clock as gaze.csv.
Requires: pip install sherpa-onnx soundfile numpy ; ffmpeg on the PATH.
"""
import argparse, csv, glob, json, os, re, subprocess, sys, tarfile, time, urllib.request
import numpy as np

REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
MODELS = {"turbo": "sherpa-onnx-whisper-turbo", "small.en": "sherpa-onnx-whisper-small.en"}
CACHE = os.path.expanduser("~/.cache/cybership")

# Whisper says these when there is no speech: drop them if short.
FILLERS = {"you", "thank you", "thanks", "oh", "hello everyone", "bye", "so", "uh", "um", "hmm", "the", "to the", "and"}
# Common mishearings of bridge vocabulary. Each change is kept in the output ("raw").
FIXES = [
    (r"\b(ryder|rider|rutter)\b", "rudder"),
    (r"\bhard to (pour|pore|ball|bore)\b", "hard to port"),
    (r"\bhard a ?(port|starboard)\b", r"hard a-\1"),
    (r"\bstaring (pumps?|gear)\b", r"steering \1"),
    (r"\btag ?boats?\b", "tugboats"),
    (r"\bjackals?\b", "shackles"),
    (r"\bports and\b", "port and"),
]


def mmss(s):
    if ":" in s:
        m, x = s.split(":")
        return int(m) * 60 + float(x)
    return float(s)


def fetch(url, dest):
    print("Downloading", os.path.basename(url), "(once only)", flush=True)
    urllib.request.urlretrieve(url, dest)


def model_dir(name):
    d = os.path.join(CACHE, MODELS[name])
    if not os.path.isdir(d):
        os.makedirs(CACHE, exist_ok=True)
        tb = d + ".tar.bz2"
        fetch(REL + MODELS[name] + ".tar.bz2", tb)
        with tarfile.open(tb) as t:
            t.extractall(CACHE)
        os.remove(tb)
    vad = os.path.join(CACHE, "silero_vad.onnx")
    if not os.path.exists(vad):
        fetch(REL + "silero_vad.onnx", vad)
    return d, vad


def find_video(folder):
    vids = [v for v in glob.glob(os.path.join(folder, "*.mp4")) if "overlay" not in v.lower() and "crop" not in v.lower()]
    if not vids:
        sys.exit("No scene video (.mp4) found in " + folder)
    return max(vids, key=os.path.getsize)


def video_offset(folder):
    """Seconds between recording start (info.json) and the first scene frame."""
    try:
        start = json.load(open(os.path.join(folder, "info.json")))["start_time"]
        with open(os.path.join(folder, "world_timestamps.csv")) as f:
            next(f)
            first = int(next(f).strip().split(",")[-1])
        return (first - start) / 1e9
    except Exception:
        return 0.0


def clean(text):
    raw = text.strip()
    t = raw
    for a, b in FIXES:
        t = re.sub(a, b, t, flags=re.I)
    return t, raw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--event", help="event time in the recording, m:ss (sets the window)")
    ap.add_argument("--before", type=float, default=60)
    ap.add_argument("--after", type=float, default=180)
    ap.add_argument("--name", help="output name, e.g. Participant_1")
    ap.add_argument("--out", help="output folder")
    ap.add_argument("--model", choices=list(MODELS), default="turbo")
    a = ap.parse_args()

    import soundfile as sf, sherpa_onnx as so
    folder = os.path.abspath(a.folder)
    video, off = find_video(folder), video_offset(folder)
    t_from = max(0.0, mmss(a.event) - a.before) if a.event else 0.0
    dur = (a.before + a.after) if a.event else None
    wav = os.path.join(CACHE, "_audio.wav")
    os.makedirs(CACHE, exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(max(0.0, t_from - off))]
    cmd += (["-t", str(dur)] if dur else []) + ["-i", video, "-vn", "-ac", "1", "-ar", "16000", wav]
    subprocess.run(cmd, check=True)

    mdir, vad_path = model_dir(a.model)
    pre = glob.glob(os.path.join(mdir, "*encoder.int8.onnx"))[0].split("encoder.int8.onnx")[0]
    rec = so.OfflineRecognizer.from_whisper(encoder=pre + "encoder.int8.onnx", decoder=pre + "decoder.int8.onnx",
                                            tokens=pre + "tokens.txt", language="en", task="transcribe",
                                            num_threads=max(1, (os.cpu_count() or 4)))
    x, sr = sf.read(wav, dtype="float32")
    c = so.VadModelConfig()
    c.silero_vad.model = vad_path
    c.silero_vad.threshold = 0.45
    c.silero_vad.min_silence_duration = 0.35
    c.silero_vad.min_speech_duration = 0.25
    c.silero_vad.max_speech_duration = 15
    c.sample_rate = sr
    vad = so.VoiceActivityDetector(c, buffer_size_in_seconds=600)
    ws, segs, i = c.silero_vad.window_size, [], 0

    def drain():
        while not vad.empty():
            f = vad.front
            segs.append((f.start / sr, np.array(f.samples, dtype="float32")))
            vad.pop()

    while i + ws <= len(x):
        vad.accept_waveform(x[i:i + ws]); i += ws; drain()
    vad.flush(); drain()
    print(f"{len(segs)} speech segments found, transcribing", flush=True)

    base = max(t_from, off)
    out, t0 = [], time.time()
    pad0, pad1 = np.zeros(int(.2 * sr), "float32"), np.zeros(int(.3 * sr), "float32")
    for k, (st, smp) in enumerate(segs):
        s = rec.create_stream()
        s.accept_waveform(sr, np.concatenate([pad0, smp, pad1]))
        rec.decode_stream(s)
        text, raw = clean(s.result.text)
        d = len(smp) / sr
        if not text or (text.lower().strip(" .!?,") in FILLERS and d < 2.5):
            continue
        seg = {"t0": round(base + st, 2), "t1": round(base + st + d, 2), "text": text}
        if raw != text:
            seg["raw"] = raw
        out.append(seg)
        print(f"  {k + 1}/{len(segs)}", end="\r", flush=True)

    name = a.name or os.path.basename(folder.rstrip("/"))
    dest = a.out or os.path.dirname(folder)
    os.makedirs(dest, exist_ok=True)
    doc = {"format": "cybership-transcript-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "source": os.path.basename(video), "clock": "seconds from recording start",
           "model": f"Whisper {a.model} (int8, sherpa-onnx) + Silero VAD", "checked": False,
           "window": [round(t_from, 2), round(t_from + dur, 2) if dur else None], "segments": out}
    jp = os.path.join(dest, f"{name}_transcript.json")
    json.dump(doc, open(jp, "w"), indent=1)
    cp = os.path.join(dest, f"{name}_transcript.csv")
    with open(cp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "text", "tag"])
        for s in out:
            w.writerow([s["t0"], s["t1"], s["text"], ""])
    print(f"\n{len(out)} lines in {time.time() - t0:.0f} s\n  {jp}\n  {cp}")


if __name__ == "__main__":
    main()
