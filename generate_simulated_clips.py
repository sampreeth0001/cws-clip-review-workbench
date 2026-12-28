"""Generate 6 clearly marked SIMULATED bioacoustic test clips & a redacted manifest.

Run once to create `data/simulated_audio/` and `data/sample_manifest.csv` for
offline workflow testing (no real CWS field recordings or confidential locations).
"""

from __future__ import annotations

import csv
import wave
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
AUDIO_DIR = DATA_DIR / "simulated_audio"
MANIFEST_PATH = DATA_DIR / "sample_manifest.csv"

SAMPLE_RATE = 22050
DURATION_SEC = 4.0


def write_wav(path: Path, signal: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    peak = float(np.max(np.abs(signal)))
    if peak > 0:
        signal = signal / peak * 0.85
    pcm = (signal * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def forest_noise(t: np.ndarray, rng: np.random.Generator, amp: float = 0.12) -> np.ndarray:
    raw = rng.normal(0, 1.0, size=t.shape)
    rumble = np.convolve(raw, np.ones(48) / 48.0, mode="same")
    rumble = rumble / (np.max(np.abs(rumble)) + 1e-6) * amp
    return rumble + rng.normal(0, amp * 0.14, size=t.shape)


def make_bird_call(rng: np.random.Generator, noisy: bool = False) -> np.ndarray:
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    sig = forest_noise(t, rng, amp=0.35 if noisy else 0.08)
    for start in (0.45, 1.5, 2.55, 3.35):
        dur = 0.28
        m = (t >= start) & (t < start + dur)
        lt = t[m] - start
        env = np.sin(np.pi * lt / dur) ** 1.4
        f0 = 4200 - 1400 * (lt / dur)
        ph = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        gain = 0.32 if noisy else 0.65
        sig[m] += env * (gain * np.sin(ph) + gain * 0.35 * np.sin(2 * ph))
    return sig


def make_frog_call(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    sig = forest_noise(t, rng, amp=0.12)
    for bout in (0.35, 1.85, 3.05):
        for p in range(4):
            start = bout + p * 0.14
            dur = 0.08
            m = (t >= start) & (t < start + dur)
            lt = t[m] - start
            env = np.sin(np.pi * lt / dur)
            sig[m] += env * (0.68 * np.sin(2 * np.pi * 1150 * lt) + 0.32 * np.sin(2 * np.pi * 2300 * lt))
    return sig


def make_wind_background(rng: np.random.Generator, false_whistle: bool = False) -> np.ndarray:
    t = np.linspace(0, DURATION_SEC, int(SAMPLE_RATE * DURATION_SEC), endpoint=False)
    sig = forest_noise(t, rng, amp=0.45)
    if false_whistle:
        m = (t >= 1.6) & (t < 2.15)
        lt = t[m] - 1.6
        env = np.sin(np.pi * lt / 0.55)
        sig[m] += 0.14 * env * np.sin(2 * np.pi * (2850 + 220 * lt) * lt)
    return sig


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(108)

    clips = [
        (
            "SIM-001",
            make_bird_call(rng, noisy=False),
            {
                "clip_id": "SIM-001",
                "audio_relpath": "simulated_audio/SIM-001.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "Simulated_Bird",
                "reference_label_status": "Checked",
                "classifier_prediction": "Simulated_Bird",
                "classifier_confidence": "0.93",
            },
        ),
        (
            "SIM-002",
            make_bird_call(rng, noisy=True),
            {
                "clip_id": "SIM-002",
                "audio_relpath": "simulated_audio/SIM-002.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "Simulated_Bird",
                "reference_label_status": "Checked",
                "classifier_prediction": "Background_Wind",
                "classifier_confidence": "0.59",
            },
        ),
        (
            "SIM-003",
            make_frog_call(rng),
            {
                "clip_id": "SIM-003",
                "audio_relpath": "simulated_audio/SIM-003.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "Simulated_Frog",
                "reference_label_status": "Checked",
                "classifier_prediction": "Simulated_Bird",
                "classifier_confidence": "0.67",
            },
        ),
        (
            "SIM-004",
            make_wind_background(rng, false_whistle=True),
            {
                "clip_id": "SIM-004",
                "audio_relpath": "simulated_audio/SIM-004.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "Background_Wind",
                "reference_label_status": "Checked",
                "classifier_prediction": "Simulated_Bird",
                "classifier_confidence": "0.74",
            },
        ),
        (
            "SIM-005",
            make_wind_background(rng, false_whistle=False),
            {
                "clip_id": "SIM-005",
                "audio_relpath": "simulated_audio/SIM-005.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "Background_Wind",
                "reference_label_status": "Checked",
                "classifier_prediction": "Background_Wind",
                "classifier_confidence": "0.91",
            },
        ),
        (
            "SIM-006",
            make_frog_call(rng),
            {
                "clip_id": "SIM-006",
                "audio_relpath": "simulated_audio/SIM-006.wav",
                "audio_type": "Simulated",
                "source_redacted": "Synthetic Test Set",
                "permission_basis": "Simulated local test clip (no CWS audio)",
                "reference_label": "",
                "reference_label_status": "Unavailable",
                "classifier_prediction": "Simulated_Frog",
                "classifier_confidence": "0.72",
            },
        ),
    ]

    fields = [
        "clip_id",
        "audio_relpath",
        "audio_type",
        "source_redacted",
        "permission_basis",
        "reference_label",
        "reference_label_status",
        "classifier_prediction",
        "classifier_confidence",
    ]

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for cid, sig, row in clips:
            write_wav(AUDIO_DIR / f"{cid}.wav", sig)
            writer.writerow(row)

    print(f"Generated {len(clips)} simulated clips in {AUDIO_DIR}")
    print(f"Wrote redacted manifest to {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
