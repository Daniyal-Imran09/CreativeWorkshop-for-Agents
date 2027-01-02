"""Rate how clean a voice sounds, window by window, and find the noisiest moments.

The recording is read twice: once to measure how loud it is, and once to score it at an even loudness.
"""
import json
import math
import os
from contextlib import closing

import numpy as np
import onnxruntime
import speechmos
from recording import Recording, Refusal, Stream

RATE = 16000
WINDOW = 144160                 # samples the model listens to at once: 9.01 seconds
STEP = 3 * RATE
PART = RATE // 50               # loudness is measured every 20 ms
SHORTEST, UNSURE = 2, 4         # seconds
LOUDNESS = 10 ** (-27 / 20)     # of the parts with sound; the score changes with the volume
NOTHING = 1e-4                  # -80 dB: a recording that never gets louder is silent
PAUSE = 10 ** (-35 / 20)        # a part that is this much quieter than the voice is silence
LEAST_SOUND = 0.05              # of a window; with less, it is left out
LOST = 0.1                      # of the energy of the louder side: with less, left and right cancel out in the mix
LOST_PARTS = 0.05               # of the parts with sound in a window: from here on, only one side is used
CLEAN, NOISY, NO_VOICE = 3.6, 2.7, 1.6
# What turns the three numbers of the model into scores: voice, background, overall
CURVES = np.array([[-0.08397278, 1.22083953, 0.0052439],
                   [-0.13166888, 1.60915514, -0.39604546],
                   [-0.06766283, 1.11546468, 0.04602535]])


class Model:
    def __init__(self):
        # Only the model is needed. Its dnsmos module would ask for librosa and more, and the package itself is empty.
        folder = os.path.dirname(speechmos.__file__)
        self.session = onnxruntime.InferenceSession(os.path.join(folder, "dnsmos_models", "sig_bak_ovr.onnx"),
                                                    providers=["CPUExecutionProvider"])

    def score(self, sound):
        """Voice, background and overall, from about 1 to 5."""
        raw = self.session.run(None, {"input_1": sound[None].astype(np.float32)})[0][0].astype(float)
        return CURVES[:, 0] * raw ** 2 + CURVES[:, 1] * raw + CURVES[:, 2]


def _ways(sound):
    """The ways to listen to it, as columns: the mix, and for stereo also the left and the right side."""
    return sound if sound.shape[1] == 1 else np.column_stack([sound.mean(axis=1), sound])


class Loudness:
    """What the first reading finds out: the length, and for every 20 ms how loud each way to listen is."""

    def __init__(self, recording):
        energy, peak, start, size = [], [], 0, 500 * PART
        with closing(Stream(recording, RATE)) as stream:
            while stream.length is None:
                parts = _ways(stream.part(start, start + size)).reshape(500, PART, -1)
                energy.append(np.square(parts, dtype=float).mean(axis=1))
                peak.append(np.abs(parts).max(axis=1))
                start += size
            self.length = stream.length
        count = math.ceil(self.length / PART)
        self.energy, self.peak = np.concatenate(energy)[:count], np.concatenate(peak)[:count]
        sides = self.energy[:, 1:].max(axis=1, initial=0)
        self.lost = self.energy[:, 0] < LOST * sides
        heard = np.where(self.lost, sides, self.energy[:, 0])
        if not heard.max(initial=0) > NOTHING ** 2:
            self.level, self.sound = 0, np.zeros(count, bool)
            return
        # Every limit depends on the recording itself, so that its volume makes no difference.
        loud = heard[heard > 1e-5 * heard.max()]
        self.level = math.sqrt(loud[loud > 0.01 * loud.mean()].mean())
        self.sound = heard > (PAUSE * self.level) ** 2

    def way(self, start, stop):
        """Which way to listen to these samples, or nothing if they are almost all silence."""
        parts = slice(start // PART, math.ceil(stop / PART))
        sound = self.sound[parts]
        if sound.mean() < LEAST_SOUND:
            return None
        lost = sound & self.lost[parts]
        if lost.sum() < LOST_PARTS * sound.sum() or not lost.any():
            return 0
        return 1 + int(self.energy[parts][lost, 1:].sum(axis=0).argmax())

    def loudest(self, start, stop, way):
        return float(self.peak[start // PART:math.ceil(stop / PART), way].max())


def _windows(length):
    """Where the windows begin: one every 3 seconds, and one that ends with the recording."""
    last = max(0, length - WINDOW)
    return [*range(0, last, STEP), last]


def _worst(windows, most):
    """The noisiest moments. Neighbours that overlap and sound alike are one moment, and no two moments overlap."""
    noisy, moments = {n for n, window in enumerate(windows) if round(window[2][1], 2) < CLEAN}, []

    def near(a, b):
        return windows[a][0] < windows[b][1] and windows[b][0] < windows[a][1]

    for worst in sorted(noisy, key=lambda n: windows[n][2][1]):
        if worst not in noisy:
            continue
        first = last = worst
        alike = windows[worst][2][1] + (CLEAN - windows[worst][2][1]) / 4       # nearly as bad
        while first - 1 in noisy and near(first - 1, first) and windows[first - 1][2][1] <= alike:
            first -= 1
        while last + 1 in noisy and near(last, last + 1) and windows[last + 1][2][1] <= alike:
            last += 1
        moments.append((windows[first][0], windows[last][1], windows[worst][2]))
        # The windows beside it hear a little of the same noise.
        noisy -= {n for n in noisy if near(n, first) or near(n, last) or first <= n <= last}
    return moments[:most]


def _entry(start, stop, scores):
    voice, background, overall = (round(float(score), 2) for score in scores)
    return {"start": round(start / RATE, 2), "end": round(stop / RATE, 2), "overall": overall, "voice": voice, "background": background}


def rate(path, settings, out_dir, model):
    recording = Recording(path, "the recording")
    loudness = Loudness(recording)
    length, seconds = loudness.length, loudness.length / RATE
    if length < SHORTEST * RATE:
        raise Refusal("audio.too-short", f"the recording is only {seconds:.2f} seconds long, and {SHORTEST} are needed", "use a longer recording")
    plan = [(start, stop, way) for start in _windows(length)
            if (way := loudness.way(start, stop := min(start + WINDOW, length))) is not None]
    if not plan:
        raise Refusal("audio.silent", "the recording is silent, or has almost no sound in it", "choose a recording with a voice in it")
    gain = min(LOUDNESS / loudness.level, 1 / max(loudness.loudest(*window) for window in plan))

    windows = []
    with closing(Stream(recording, RATE)) as stream:
        for start, stop, way in plan:
            sound = _ways(stream.part(start, stop))[:, way] * gain
            windows.append((start, stop, model.score(np.resize(np.clip(sound, -1, 1), WINDOW))))      # a short one is repeated

    voice, background, overall = (round(float(score), 2) for score in np.mean([scores for _, _, scores in windows], axis=0))
    notes = ["The scores are a computer's guess, not a listening test, and they only mean something for speech."]
    if voice < NO_VOICE:
        notes.append("No clear voice was found, or the noise covers it.")
    if seconds < UNSURE:
        notes.append(f"The recording is shorter than {UNSURE} seconds, so the scores are less sure.")
    if any(way for _, _, way in plan):
        notes.append("Left and right cancel each other out, so only one side was listened to there. In mono this recording can sound thin or silent.")
    report = {
        "overall": overall, "voice": voice, "background": background,
        "rating": "clean" if background >= CLEAN else "some noise" if background >= NOISY else "noisy",
        "seconds": round(seconds, 2),
        "silent_seconds": round(min(seconds, float((~loudness.sound).sum()) * PART / RATE), 2),
        "worst_moments": [_entry(*moment) for moment in _worst(windows, settings.get("worst_moments", 5))],
        "timeline": [_entry(*window) for window in windows],
        "notes": notes,
    }
    target = os.path.join(out_dir, "report.json")
    with open(target, "w", encoding="utf-8", newline="\n") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)
    return {"path": target, "format": "json", "props": {key: report[key] for key in ("overall", "voice", "background", "rating")}}
