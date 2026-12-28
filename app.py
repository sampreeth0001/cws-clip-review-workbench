"""CWS Bioacoustics — Field Clip-Review & Validation Workbench (v4.0).

Authentic wildlife field-research UI with a high-DPI HTML5 Canvas spectrogram
and interactive bar waveform — 100% offline (127.0.0.1), zero external CDNs.

Usage:
    python app.py
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import re
import threading
import urllib.parse
import wave
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_PATH = DATA_DIR / "sample_manifest.csv"
REVIEW_CSV_PATH = DATA_DIR / "review_records.csv"

# Fixed, reproducible spectrogram parameters (logged in Methods Note)
SPEC_NPERSEG = 512
SPEC_OVERLAP = 0.75
SPEC_DYNAMIC_RANGE_DB = 65.0

VALID_CATEGORIES = {"", "Bird", "Amphibian", "Mammal", "Insect", "Background"}
VALID_AUDIO_TYPES = {"Simulated", "Public_Sample", "CWS_Permitted"}
VALID_REF_STATUSES = {"Checked", "Uncertain", "Unavailable"}
CLIP_ID_PREFIX_RE = re.compile(r"^[A-Za-z0-9_-]{2,16}$")
MAX_IMPORT_BYTES = 100 * 1024 * 1024

MANIFEST_FIELDS = [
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

REVIEW_FIELDS = [
    "clip_id",
    "audio_type",
    "source_redacted",
    "permission_basis",
    "reference_label",
    "reference_label_status",
    "classifier_prediction",
    "classifier_confidence",
    "reviewer_decision",
    "category",
    "final_label",
    "reviewer_id",
    "review_timestamp_utc",
    "notes_redacted",
]

GPS_PATTERN = re.compile(r"\b-?\d{1,2}\.\d{3,}\s*[,/ ]\s*-?\d{1,3}\.\d{3,}\b")
CSV_LOCK = threading.Lock()


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, dict[str, str]]:
    if not manifest_path.exists():
        return {}
    clips: dict[str, dict[str, str]] = {}
    with open(manifest_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = (row.get("clip_id") or "").strip()
            if cid:
                clips[cid] = {k: (v or "").strip() for k, v in row.items()}
    return clips


def resolve_audio_path(clip_row: dict[str, str], data_dir: Path = DATA_DIR) -> Path:
    """Resolve clip path safely inside data_dir across Windows, macOS, and Linux."""
    rel = (clip_row.get("audio_relpath") or "").replace("\\", "/")
    resolved = (data_dir / Path(rel)).resolve()
    root = data_dir.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Audio path escapes approved local workspace.") from exc
    if not resolved.exists():
        raise FileNotFoundError(f"Audio file missing for clip {clip_row.get('clip_id')}")
    return resolved


def get_wav_meta(wav_path: Path) -> dict[str, float]:
    """Return non-identifying duration & Nyquist max frequency."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
    duration = round(n_frames / float(sr), 3) if sr > 0 else 0.0
    max_khz = round((sr / 2.0) / 1000.0, 3) if sr > 0 else 11.025
    return {"duration_sec": duration, "max_freq_khz": max_khz}


def sanitize_clip_for_ui(row: dict[str, str], meta: dict[str, float] | None = None) -> dict[str, Any]:
    """Never send internal file paths or confidential location fields to the UI."""
    out: dict[str, Any] = {
        "clip_id": row.get("clip_id", ""),
        "audio_type": row.get("audio_type", ""),
        "source_redacted": row.get("source_redacted", ""),
        "permission_basis": row.get("permission_basis", ""),
        "reference_label": row.get("reference_label", ""),
        "reference_label_status": row.get("reference_label_status", ""),
        "classifier_prediction": row.get("classifier_prediction", ""),
        "classifier_confidence": row.get("classifier_confidence", ""),
    }
    if meta:
        out.update(meta)
    return out


def load_reviews(review_path: Path = REVIEW_CSV_PATH) -> dict[str, dict[str, str]]:
    if not review_path.exists():
        return {}
    reviews: dict[str, dict[str, str]] = {}
    with open(review_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = (row.get("clip_id") or "").strip()
            if cid:
                reviews[cid] = {k: (v or "").strip() for k, v in row.items()}
    return reviews


def read_wav_mono(wav_path: Path) -> tuple[int, np.ndarray]:
    sr, raw = wavfile.read(str(wav_path))
    if raw.dtype == np.int16:
        data = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        data = raw.astype(np.float32) / 2147483648.0
    elif raw.dtype == np.uint8:
        data = (raw.astype(np.float32) - 128.0) / 128.0
    else:
        data = raw.astype(np.float32)
        peak = float(np.max(np.abs(data))) if data.size else 1.0
        if peak > 1.0:
            data = data / peak
    if data.ndim > 1:
        data = data.mean(axis=1)
    return int(sr), data


def compute_spec_db(wav_path: Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sr, samples = read_wav_mono(wav_path)
    nperseg = min(SPEC_NPERSEG, max(128, len(samples) // 4))
    noverlap = int(nperseg * SPEC_OVERLAP)
    freqs, seg_times, sxx = spectrogram(
        samples, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="spectrum"
    )
    sxx_db = 10.0 * np.log10(np.maximum(sxx, 1e-12))
    return sr, samples, freqs, seg_times, sxx_db


def get_spec_canvas_data(wav_path: Path, n_f: int = 128, n_t: int = 380, n_wave: int = 240) -> dict[str, Any]:
    """Return compact high-res quantized spectrogram + bar-waveform envelope for live HTML5 Canvas."""
    sr, samples, freqs, seg_times, sxx_db = compute_spec_db(wav_path)
    duration = len(samples) / float(sr) if sr > 0 else 0.0

    # Frequency resample (preserve full bandwidth)
    src_f, src_t = sxx_db.shape
    f_idx = np.linspace(0, src_f - 1, min(n_f, src_f)).astype(int)
    sub = sxx_db[f_idx, :]

    # Time max-pool so crisp short bird/frog calls never blur away
    cols = min(n_t, src_t)
    if src_t > cols:
        edges = np.linspace(0, src_t, cols + 1).astype(int)
        pooled = np.empty((sub.shape[0], cols), dtype=np.float32)
        for j in range(cols):
            a, b = edges[j], max(edges[j] + 1, edges[j + 1])
            pooled[:, j] = sub[:, a:b].max(axis=1)
        mat = pooled
    else:
        mat = sub.astype(np.float32)

    db_max = float(np.percentile(mat, 99.8))
    db_floor = float(np.percentile(mat, 35.0))
    db_min = max(db_max - 90.0, float(np.min(mat)))
    span = max(db_max - db_min, 1.0)
    quant = np.clip(((mat - db_min) / span) * 255.0, 0, 255).astype(np.uint8)

    # Bar-waveform peak envelope
    n_samples = len(samples)
    w_edges = np.linspace(0, n_samples, n_wave + 1).astype(int)
    wave_bars = []
    for i in range(n_wave):
        a, b = w_edges[i], max(w_edges[i] + 1, w_edges[i + 1])
        seg = np.abs(samples[a:b])
        wave_bars.append(round(float(np.max(seg)) if seg.size else 0.0, 3))
    w_peak = max(wave_bars) if wave_bars else 1.0
    if w_peak > 0:
        wave_bars = [round(v / w_peak, 3) for v in wave_bars]

    return {
        "duration_sec": round(duration, 3),
        "max_freq_khz": round((sr / 2.0) / 1000.0, 3),
        "rows": int(quant.shape[0]),
        "cols": int(quant.shape[1]),
        "db_min": round(db_min, 2),
        "db_floor": round(db_floor, 2),
        "db_max": round(db_max, 2),
        "spec_b64": base64.b64encode(quant.tobytes()).decode("ascii"),
        "wave": wave_bars,
    }


def get_spec_db_grid(wav_path: Path, n_f: int = 48, n_t: int = 96) -> dict[str, Any]:
    """Legacy compact dBFS grid endpoint (kept for API compatibility)."""
    sr, samples, freqs, seg_times, sxx_db = compute_spec_db(wav_path)
    duration = len(samples) / float(sr) if sr > 0 else 0.0
    f_idx = np.linspace(0, sxx_db.shape[0] - 1, min(n_f, sxx_db.shape[0])).astype(int)
    t_idx = np.linspace(0, sxx_db.shape[1] - 1, min(n_t, sxx_db.shape[1])).astype(int)
    grid = np.round(sxx_db[np.ix_(f_idx, t_idx)], 1).tolist()
    return {
        "duration_sec": round(duration, 3),
        "max_freq_khz": round((sr / 2.0) / 1000.0, 3),
        "rows": len(grid),
        "cols": len(grid[0]) if grid else 0,
        "db": grid,
    }


def render_spectrogram_png(wav_path: Path, clip_id: str, audio_type: str, theme: str = "light") -> bytes:
    """PNG spectrogram fallback/export endpoint."""
    sr, samples, freqs, seg_times, sxx_db = compute_spec_db(wav_path)
    duration = len(samples) / float(sr) if sr > 0 else 0.0
    vmax = float(np.percentile(sxx_db, 99.6))
    vmin = max(vmax - SPEC_DYNAMIC_RANGE_DB, float(np.min(sxx_db)))
    fig, ax = plt.subplots(figsize=(9.5, 3.6), dpi=130, facecolor="#111815")
    ax.pcolormesh(seg_times, freqs / 1000.0, sxx_db, shading="gouraud", cmap="inferno", vmin=vmin, vmax=vmax)
    ax.set_xlim(0.0, duration)
    ax.set_ylim(0.0, (sr / 2.0) / 1000.0)
    ax.set_ylabel("kHz", color="#cbd5e1", fontsize=9)
    ax.set_xlabel("Seconds", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#24322b")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def save_review(
    clip_row: dict[str, str],
    reviewer_decision: str,
    category: str,
    final_label: str,
    reviewer_id: str,
    notes_redacted: str,
    review_path: Path = REVIEW_CSV_PATH,
) -> dict[str, str]:
    decision = reviewer_decision.strip()
    if decision not in {"Confirm", "Correct", "Unsure"}:
        raise ValueError("Choose Confirm, Correct, or Unsure.")

    clean_cat = category.strip()
    if clean_cat not in VALID_CATEGORIES:
        raise ValueError("Invalid category selection.")

    clean_notes = notes_redacted.strip()
    if GPS_PATTERN.search(clean_notes):
        raise ValueError(
            "Safeguard: Notes appear to contain GPS coordinates. Remove location details before saving."
        )

    clean_reviewer = reviewer_id.strip()
    if not clean_reviewer:
        raise ValueError("Reviewer ID / initials are required.")

    clean_final = final_label.strip()
    if decision == "Correct" and not clean_final:
        raise ValueError("Enter the corrected species label.")
    if decision == "Confirm" and not clean_final:
        clean_final = clip_row.get("reference_label") or clip_row.get("classifier_prediction") or ""

    record = {
        "clip_id": clip_row["clip_id"],
        "audio_type": clip_row.get("audio_type", ""),
        "source_redacted": clip_row.get("source_redacted", ""),
        "permission_basis": clip_row.get("permission_basis", ""),
        "reference_label": clip_row.get("reference_label", ""),
        "reference_label_status": clip_row.get("reference_label_status", ""),
        "classifier_prediction": clip_row.get("classifier_prediction", ""),
        "classifier_confidence": clip_row.get("classifier_confidence", ""),
        "reviewer_decision": decision,
        "category": clean_cat,
        "final_label": clean_final,
        "reviewer_id": clean_reviewer,
        "review_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "notes_redacted": clean_notes,
    }

    with CSV_LOCK:
        existing = load_reviews(review_path)
        existing[record["clip_id"]] = record
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with open(review_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            for cid in sorted(existing.keys()):
                writer.writerow({k: existing[cid].get(k, "") for k in REVIEW_FIELDS})

    return record


def _next_clip_id(prefix: str, existing_ids: set[str]) -> str:
    n = 1
    while True:
        cand = f"{prefix}-{n:03d}"
        if cand not in existing_ids:
            return cand
        n += 1


def import_clips(
    files: list[Any],
    id_prefix: str,
    audio_type: str,
    source_redacted: str,
    permission_basis: str,
    reference_label: str = "",
    reference_label_status: str = "Unavailable",
    classifier_prediction: str = "",
    classifier_confidence: str = "",
    data_dir: Path = DATA_DIR,
    manifest_path: Path = MANIFEST_PATH,
) -> list[dict[str, Any]]:
    """Save local WAV clips offline inside data/imported_audio/ with non-identifying Clip IDs."""
    if not files:
        raise ValueError("Select at least one .wav file to import.")

    prefix = (id_prefix or "CLIP").strip().upper()
    if not CLIP_ID_PREFIX_RE.match(prefix):
        raise ValueError("Clip ID prefix must be 2-16 letters, numbers, hyphens, or underscores.")

    atype = (audio_type or "").strip()
    if atype not in VALID_AUDIO_TYPES:
        raise ValueError("Choose Public_Sample, CWS_Permitted, or Simulated for Audio Type.")

    default_meta = {
        "Public_Sample": ("Public wildlife audio (redacted)", "Open-license public sample"),
        "CWS_Permitted": ("CWS local batch (redacted)", "CWS Research team permitted"),
        "Simulated": ("Local test batch (simulated)", "Local workflow test clip"),
    }
    def_src, def_perm = default_meta.get(atype, ("Local test batch (redacted)", "Local permitted test clip"))
    src_redacted = (source_redacted or "").strip() or def_src
    perm_basis = (permission_basis or "").strip() or def_perm
    if GPS_PATTERN.search(src_redacted) or GPS_PATTERN.search(perm_basis):
        raise ValueError("Safeguard: Remove GPS coordinates from source or permission fields.")

    ref_status = (reference_label_status or "Unavailable").strip()
    if ref_status not in VALID_REF_STATUSES:
        raise ValueError("Reference status must be Checked, Uncertain, or Unavailable.")

    ref_lbl = (reference_label or "").strip()
    pred_lbl = (classifier_prediction or "").strip()
    conf_str = (classifier_confidence or "").strip()
    if conf_str:
        try:
            conf_val = float(conf_str)
            if not (0.0 <= conf_val <= 1.0):
                raise ValueError
            conf_str = f"{conf_val:.2f}"
        except ValueError as exc:
            raise ValueError("Classifier confidence must be a number between 0.0 and 1.0.") from exc

    decoded_wavs: list[bytes] = []
    for idx, item in enumerate(files, start=1):
        if isinstance(item, (bytes, bytearray)):
            raw = bytes(item)
        else:
            b64 = (item.get("audio_base64") or "").strip()
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            try:
                raw = base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise ValueError(f"File #{idx} could not be decoded.") from exc
        if not raw or len(raw) > MAX_IMPORT_BYTES:
            raise ValueError(f"File #{idx} must be a non-empty WAV under 100 MB.")
        try:
            sr, data = wavfile.read(io.BytesIO(raw))
            if sr <= 0 or data.size == 0:
                raise ValueError("Empty WAV.")
            if data.ndim > 1:
                data = data.astype(np.float32).mean(axis=1)
            else:
                data = data.astype(np.float32)
            peak = float(np.max(np.abs(data))) if data.size else 1.0
            if peak > 1.0:
                data = data / peak
            pcm16 = np.clip(data * 32767.0, -32768.0, 32767.0).astype(np.int16)
            out_buf = io.BytesIO()
            wavfile.write(out_buf, int(sr), pcm16)
            normalized = out_buf.getvalue()
        except Exception as exc:
            raise ValueError(
                f"File #{idx} could not be read as a .wav audio file. Convert MP3/OGG to .wav first."
            ) from exc
        decoded_wavs.append(normalized)

    imported_ui: list[dict[str, Any]] = []
    with CSV_LOCK:
        manifest = load_manifest(manifest_path)
        existing_ids = set(manifest.keys())
        out_dir = data_dir / "imported_audio"
        out_dir.mkdir(parents=True, exist_ok=True)

        for raw in decoded_wavs:
            cid = _next_clip_id(prefix, existing_ids)
            existing_ids.add(cid)
            wav_path = out_dir / f"{cid}.wav"
            wav_path.write_bytes(raw)
            row = {
                "clip_id": cid,
                "audio_relpath": f"imported_audio/{cid}.wav",
                "audio_type": atype,
                "source_redacted": src_redacted,
                "permission_basis": perm_basis,
                "reference_label": ref_lbl,
                "reference_label_status": ref_status,
                "classifier_prediction": pred_lbl,
                "classifier_confidence": conf_str,
            }
            manifest[cid] = row
            imported_ui.append(sanitize_clip_for_ui(row, get_wav_meta(wav_path)))

        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for row in manifest.values():
                writer.writerow({k: row.get(k, "") for k in MANIFEST_FIELDS})

    return imported_ui


def compute_validation(
    manifest: dict[str, dict[str, str]],
    reviews: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Compute per-species Precision, Recall, FP/FN error list, and excluded clips."""
    pairs = []
    excluded = []
    has_simulated = any((m.get("audio_type") or "").lower() == "simulated" for m in manifest.values())

    for cid, m in manifest.items():
        rev = reviews.get(cid)
        pred = (m.get("classifier_prediction") or "").strip()

        if not rev:
            excluded.append({"clip_id": cid, "audio_type": m.get("audio_type", ""), "reason": "Not yet reviewed"})
            continue
        if rev.get("reviewer_decision") == "Unsure" or not (rev.get("final_label") or "").strip():
            excluded.append({"clip_id": cid, "audio_type": m.get("audio_type", ""), "reason": "Marked Unsure (excluded from metrics)"})
            continue
        if not pred:
            excluded.append({"clip_id": cid, "audio_type": m.get("audio_type", ""), "reason": "No classifier prediction available"})
            continue

        pairs.append({
            "clip_id": cid,
            "audio_type": m.get("audio_type", ""),
            "category": rev.get("category", ""),
            "truth": rev["final_label"],
            "pred": pred,
            "confidence": m.get("classifier_confidence", ""),
            "reviewer_id": rev.get("reviewer_id", ""),
            "notes_redacted": rev.get("notes_redacted", ""),
        })

    species_list = sorted({p["truth"] for p in pairs} | {p["pred"] for p in pairs})
    per_species = []
    for sp in species_list:
        tp = sum(1 for p in pairs if p["truth"] == sp and p["pred"] == sp)
        fp = sum(1 for p in pairs if p["truth"] != sp and p["pred"] == sp)
        fn = sum(1 for p in pairs if p["truth"] == sp and p["pred"] != sp)
        support = tp + fn
        prec = round(tp / (tp + fp), 3) if (tp + fp) > 0 else None
        rec = round(tp / (tp + fn), 3) if (tp + fn) > 0 else None
        per_species.append({
            "species": sp, "support": support, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec,
        })

    errors = [
        {
            "clip_id": p["clip_id"],
            "category": p["category"],
            "verified_label": p["truth"],
            "classifier_prediction": p["pred"],
            "classifier_confidence": p["confidence"],
            "notes_redacted": p["notes_redacted"],
        }
        for p in pairs if p["truth"] != p["pred"]
    ]

    return {
        "total_clips": len(manifest),
        "reviewed_clips": len(reviews),
        "evaluated_clips": len(pairs),
        "error_count": len(errors),
        "excluded_count": len(excluded),
        "has_simulated": has_simulated,
        "per_species": per_species,
        "errors": errors,
        "excluded": excluded,
    }


def build_methods_note_md(val: dict[str, Any]) -> str:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    sim_warn = (
        "> **Simulated Data Notice:** This run includes synthetic clips marked `Simulated`. "
        "Numbers below test the workflow only and must not be cited as real CWS classifier accuracy.\n\n"
        if val["has_simulated"] else ""
    )
    lines = [
        "# CWS Bioacoustics — Reproducible Methods & Validation Note",
        "",
        f"- **Generated:** {now_utc}",
        f"- **Spectrogram Settings (Fixed):** Hann window, FFT `{SPEC_NPERSEG}`, overlap `{int(SPEC_OVERLAP*100)}%`, default dynamic range `{SPEC_DYNAMIC_RANGE_DB:.0f} dB`.",
        "- **Evaluation Protocol:** Overall accuracy is omitted due to class imbalance; per-species Precision, Recall, FP, and FN are reported instead.",
        "- **Exclusions:** Unreviewed clips and clips marked `Unsure` are excluded from metrics and listed below.",
        "- **Safeguards:** Offline local tool only; zero audio files, file paths, or confidential locations are included.",
        "",
        sim_warn,
        "## Per-Species Precision & Recall",
        "| Species | Support | TP | FP | FN | Precision | Recall |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if val["per_species"]:
        for r in val["per_species"]:
            p = f"{r['precision']:.3f}" if r["precision"] is not None else "—"
            rc = f"{r['recall']:.3f}" if r["recall"] is not None else "—"
            lines.append(f"| {r['species']} | {r['support']} | {r['tp']} | {r['fp']} | {r['fn']} | {p} | {rc} |")
    else:
        lines.append("| *(No verified clips yet)* | 0 | 0 | 0 | 0 | — | — |")

    lines += [
        "",
        "## Classifier Errors (What the Model Got Wrong)",
        "| Clip ID | Category | Verified Label | Classifier Prediction | Confidence | Notes |",
        "| :--- | :--- | :--- | :--- | ---: | :--- |",
    ]
    if val["errors"]:
        for e in val["errors"]:
            lines.append(
                f"| {e['clip_id']} | {e['category'] or '—'} | {e['verified_label']} | "
                f"{e['classifier_prediction']} | {e['classifier_confidence'] or '—'} | {e['notes_redacted'] or '—'} |"
            )
    else:
        lines.append("| *(No errors recorded yet)* | — | — | — | — | — |")

    lines += [
        "",
        "## Excluded / Pending Clips",
        "| Clip ID | Audio Type | Reason |",
        "| :--- | :--- | :--- |",
    ]
    if val["excluded"]:
        for ex in val["excluded"]:
            lines.append(f"| {ex['clip_id']} | {ex['audio_type']} | {ex['reason']} |")
    else:
        lines.append("| *(None)* | — | — |")

    return "\n".join(lines) + "\n"


HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>CWS Bioacoustics · Field Workbench v4.4</title>
<style>
  /* Alpine Forest & Mist Light Theme
     Shipmate #7CA2CA · Salty Ice #CCE5F8 · New Shoot #8A9D3F · Fiji Green #607221
     Hawkesbury #749483 · Darkest Forest #222E0E · Freedom #3C5C68 */
  :root {
    --bg: #f1f6fa;
    --surface: #ffffff;
    --surface-2: #e6f1f8;
    --surface-3: #cce5f8;
    --border: #d0e1ec;
    --border-strong: #7ca2ca;
    --text: #222e0e;
    --text-2: #3c5c68;
    --muted: #587567;
    --forest: #607221;
    --forest-hover: #222e0e;
    --forest-soft: rgba(138, 157, 63, 0.15);
    --ochre: #3c5c68;
    --ochre-soft: #cce5f8;
    --crimson: #b91c1c;
    --crimson-soft: #fee2e2;
    --slate-spec: #0c1116;
    --shadow-xs: 0 1px 2px rgba(34, 46, 14, 0.05);
    --shadow-sm: 0 3px 14px rgba(60, 92, 104, 0.09);
    --radius: 9px;
    --mono: "Cascadia Code", "Consolas", ui-monospace, SFMono-Regular, Menlo, monospace;
    --serif: "Rockwell", "Palatino Linotype", "Book Antiqua", Georgia, serif;
    --sans: "Trebuchet MS", "Candara", "Segoe UI", -apple-system, sans-serif;
  }

  /* Darkest Forest & Freedom Night Theme */
  [data-theme="dark"] {
    --bg: #11170a;
    --surface: #1b240f;
    --surface-2: #222e0e;
    --surface-3: #2e3d16;
    --border: #334320;
    --border-strong: #749483;
    --text: #eef6fc;
    --text-2: #cce5f8;
    --muted: #749483;
    --forest: #8a9d3f;
    --forest-hover: #a2b750;
    --forest-soft: rgba(138, 157, 63, 0.18);
    --ochre: #7ca2ca;
    --ochre-soft: rgba(124, 162, 202, 0.18);
    --crimson: #fb7185;
    --crimson-soft: rgba(251, 113, 133, 0.16);
    --slate-spec: #0a0f14;
    --shadow-xs: 0 1px 2px rgba(0, 0, 0, 0.4);
    --shadow-sm: 0 8px 24px rgba(0, 0, 0, 0.45);
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0; min-height: 100%;
    font-family: var(--sans); background: var(--bg); color: var(--text);
    -webkit-font-smoothing: antialiased;
  }

  /* Top Instrument Bar */
  header {
    position: sticky; top: 0; z-index: 30;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    padding: 0 24px; min-height: 58px;
    background: var(--surface); border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 11px; }
  .emblem {
    width: 32px; height: 32px; border-radius: 8px;
    background: var(--forest); color: #ffffff;
    display: grid; place-items: center; flex-shrink: 0;
  }
  [data-theme="dark"] .emblem { color: #0c1210; }
  .brand-title {
    font-family: var(--serif); font-size: 1.14rem; font-weight: 700;
    letter-spacing: 0.04em; text-transform: uppercase;
    display: flex; align-items: baseline; gap: 8px;
  }
  .ver-tag {
    font-family: var(--mono); font-size: 0.68rem; font-weight: 700;
    color: var(--forest); background: var(--forest-soft);
    padding: 2px 7px; border-radius: 5px; letter-spacing: 0.02em;
  }
  .brand-sub { font-size: 0.72rem; color: var(--muted); letter-spacing: 0.01em; }

  .nav-tabs {
    display: flex; gap: 2px; height: 58px; align-items: stretch;
  }
  .nav-tab {
    border: none; background: transparent; color: var(--muted);
    padding: 0 16px; font-size: 0.83rem; font-weight: 600; cursor: pointer;
    border-bottom: 2px solid transparent; transition: color 0.15s, border-color 0.15s;
  }
  .nav-tab:hover { color: var(--text); }
  .nav-tab.active { color: var(--forest); border-bottom-color: var(--forest); }

  .top-actions { display: flex; gap: 7px; align-items: center; }
  .tool-btn {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--surface); color: var(--text-2); font-size: 0.78rem; font-weight: 600;
    text-decoration: none; cursor: pointer; transition: all 0.14s;
  }
  .tool-btn:hover { border-color: var(--border-strong); background: var(--surface-2); color: var(--text); }
  .tool-btn.icon-only { padding: 6px 9px; font-family: var(--mono); }

  /* Simulated Data Banner */
  .sim-bar {
    display: none; align-items: center; justify-content: center; gap: 8px;
    padding: 7px 16px; font-size: 0.76rem; font-weight: 600;
    background: var(--ochre-soft); color: var(--ochre);
    border-bottom: 1px solid rgba(180, 83, 9, 0.22);
  }
  .sim-bar.show { display: flex; }

  .pane { display: none; }
  .pane.active { display: block; }

  /* Two-Column Field Workbench */
  .workbench {
    display: grid; grid-template-columns: 280px 1fr;
    max-width: 1440px; margin: 0 auto; min-height: calc(100vh - 58px);
  }

  /* Left Recording Queue */
  aside {
    padding: 16px 14px; border-right: 1px solid var(--border);
    background: var(--surface); display: flex; flex-direction: column; gap: 12px;
  }
  .side-head { display: flex; justify-content: space-between; align-items: center; }
  .side-title {
    font-family: var(--mono); font-size: 0.7rem; font-weight: 700;
    color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em;
  }
  .import-btn {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 5px 11px; border-radius: 6px; border: 1px solid var(--forest);
    background: var(--forest); color: #ffffff; font-size: 0.75rem; font-weight: 600;
    cursor: pointer; transition: background 0.14s;
  }
  [data-theme="dark"] .import-btn { color: #0c1210; }
  .import-btn:hover { background: var(--forest-hover); }

  .prog-box {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px;
  }
  .prog-row {
    display: flex; justify-content: space-between; font-size: 0.75rem;
    font-family: var(--mono); color: var(--text-2); margin-bottom: 6px;
  }
  .prog-track { height: 5px; background: var(--surface-3); border-radius: 3px; overflow: hidden; }
  .prog-fill { height: 100%; background: var(--forest); width: 0%; transition: width 0.25s ease; }

  .filter-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .f-btn {
    padding: 5px 8px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--surface); color: var(--muted); font-size: 0.72rem; font-weight: 600;
    cursor: pointer; text-align: left; display: flex; justify-content: space-between;
    transition: all 0.12s;
  }
  .f-btn:hover { border-color: var(--border-strong); color: var(--text); }
  .f-btn.active { background: var(--forest-soft); border-color: var(--forest); color: var(--forest); }
  .f-cnt { font-family: var(--mono); opacity: 0.85; }

  .queue { display: flex; flex-direction: column; gap: 4px; overflow-y: auto; }
  .q-item {
    padding: 10px 11px; border-radius: 8px; border: 1px solid transparent;
    cursor: pointer; transition: all 0.12s;
  }
  .q-item:hover { background: var(--bg); border-color: var(--border); }
  .q-item.active {
    background: var(--forest-soft); border-color: var(--forest);
  }
  .q-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 3px; }
  .q-id { font-family: var(--mono); font-size: 0.84rem; font-weight: 700; color: var(--text); }
  .q-sub { font-size: 0.73rem; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .q-empty { text-align: center; padding: 24px 10px; font-size: 0.78rem; color: var(--muted); }

  .tag {
    display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 4px;
    font-family: var(--mono); font-size: 0.67rem; font-weight: 700; letter-spacing: 0.02em;
  }
  .t-ok { background: var(--forest-soft); color: var(--forest); }
  .t-warn { background: var(--ochre-soft); color: var(--ochre); }
  .t-err { background: var(--crimson-soft); color: var(--crimson); }
  .t-muted { background: var(--surface-2); color: var(--muted); }

  /* Main Analysis Area */
  main { padding: 20px 26px 32px; display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px 20px; box-shadow: var(--shadow-xs);
  }
  .panel-head {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    flex-wrap: wrap; margin-bottom: 14px;
  }
  .clip-heading {
    font-family: var(--serif); font-size: 1.26rem; font-weight: 700; margin: 0;
    letter-spacing: 0.02em; display: flex; align-items: center; gap: 10px;
  }

  /* Compact Metadata Strip */
  .meta-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 1px;
    background: var(--border); border: 1px solid var(--border);
    border-radius: 8px; overflow: hidden; margin-bottom: 14px;
  }
  .meta-cell { background: var(--bg); padding: 9px 12px; }
  .meta-k {
    font-family: var(--mono); font-size: 0.64rem; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.07em;
  }
  .meta-v { font-size: 0.84rem; font-weight: 600; color: var(--text); margin-top: 2px; }

  /* High-DPI Interactive Acoustic Instrument */
  .instrument {
    background: var(--slate-spec); border-radius: 10px; overflow: hidden;
    border: 1px solid #263942; box-shadow: var(--shadow-sm);
  }
  .inst-bar {
    display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
    padding: 8px 14px; background: #10181f; border-bottom: 1px solid #1f303a;
    color: #cce5f8; font-size: 0.74rem;
  }
  .inst-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .inst-title { font-family: var(--mono); font-weight: 700; color: #eef6fc; letter-spacing: 0.04em; }
  .cmap-select {
    width: auto; background: #182630; color: #eef6fc; border: 1px solid #3c5c68;
    border-radius: 5px; padding: 3px 8px; font-size: 0.72rem; font-family: var(--mono); cursor: pointer;
  }
  .range-ctrl {
    display: inline-flex; align-items: center; gap: 6px; font-family: var(--mono);
    font-size: 0.7rem; color: #9ec0d9;
  }
  .range-ctrl input { width: 72px; accent-color: #7ca2ca; cursor: pointer; }
  .telemetry {
    font-family: var(--mono); font-size: 0.76rem; font-weight: 700;
    color: #34d399; background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.3); padding: 3px 10px; border-radius: 5px;
    font-variant-numeric: tabular-nums;
  }
  .telemetry.idle { color: #749483; background: transparent; border-color: #243742; font-weight: 500; }
  .ab-pill {
    display: none; align-items: center; gap: 5px; padding: 2px 9px; border-radius: 5px;
    background: rgba(251, 191, 36, 0.16); border: 1px solid rgba(251, 191, 36, 0.45);
    color: #fbbf24; font-family: var(--mono); font-size: 0.72rem; font-weight: 700; cursor: pointer;
  }
  .ab-pill.show { display: inline-flex; }

  .canvas-stage { position: relative; width: 100%; cursor: crosshair; user-select: none; }
  #specCanvas { display: block; width: 100%; height: 270px; }
  #waveCanvas { display: block; width: 100%; height: 68px; border-top: 1px solid #1f303a; cursor: pointer; }

  /* Clean Acoustic Transport Bar */
  .transport {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 10px 14px; background: #10181f; border-top: 1px solid #1f303a;
  }
  .tr-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .play-main {
    width: 36px; height: 36px; border-radius: 50%; border: none;
    background: #7ca2ca; color: #0c1116; cursor: pointer;
    display: grid; place-items: center; transition: transform 0.12s, background 0.12s;
  }
  .play-main:hover { background: #cce5f8; transform: scale(1.04); }
  .tr-btn {
    border: 1px solid #263942; background: #182630; color: #cce5f8;
    padding: 5px 10px; border-radius: 6px; font-family: var(--mono); font-size: 0.73rem;
    font-weight: 600; cursor: pointer; transition: all 0.12s;
  }
  .tr-btn:hover { border-color: #7ca2ca; color: #ffffff; }
  .tr-btn.active { background: rgba(124, 162, 202, 0.22); border-color: #7ca2ca; color: #eef6fc; }
  .tr-time {
    font-family: var(--mono); font-size: 0.78rem; color: #eef6fc;
    font-variant-numeric: tabular-nums; margin: 0 4px;
  }
  .tr-div { width: 1px; height: 20px; background: #263942; margin: 0 2px; }
  .tr-lbl { font-family: var(--mono); font-size: 0.66rem; color: #749483; text-transform: uppercase; letter-spacing: 0.06em; }

  .spec-foot {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    margin-top: 8px; font-size: 0.73rem; color: var(--muted);
  }

  /* Labelling Form */
  .dec-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
  .dec-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
    padding: 11px 12px; border-radius: 8px; border: 1.5px solid var(--border);
    background: var(--surface); color: var(--text); font-size: 0.88rem; font-weight: 700;
    cursor: pointer; transition: all 0.14s;
  }
  .dec-btn:hover { border-color: var(--border-strong); background: var(--bg); }
  .dec-btn.selected[data-val="Confirm"] { background: var(--forest-soft); border-color: var(--forest); color: var(--forest); }
  .dec-btn.selected[data-val="Correct"] { background: var(--ochre-soft); border-color: var(--ochre); color: var(--ochre); }
  .dec-btn.selected[data-val="Unsure"] { background: var(--surface-2); border-color: var(--text-2); color: var(--text); }

  .chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .chip {
    padding: 5px 11px; border-radius: 6px; border: 1px solid var(--border);
    background: var(--bg); color: var(--text-2); font-size: 0.76rem; font-weight: 600;
    cursor: pointer; transition: all 0.12s;
  }
  .chip:hover { border-color: var(--forest); color: var(--forest); }
  .chip.active { background: var(--forest); border-color: var(--forest); color: #ffffff; }
  [data-theme="dark"] .chip.active { color: #0c1210; }

  .quick-picks { display: none; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
  .quick-picks.show { display: flex; }
  .sp-chip {
    padding: 3px 9px; border-radius: 5px; border: 1px solid rgba(180, 83, 9, 0.35);
    background: var(--ochre-soft); color: var(--ochre); font-size: 0.73rem; font-weight: 600; cursor: pointer;
  }

  .form-2col { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  label { display: block; font-size: 0.74rem; color: var(--muted); font-weight: 600; margin-bottom: 5px; }
  input[type="text"], textarea, select {
    width: 100%; padding: 9px 11px; border-radius: 7px;
    border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
    font-size: 0.86rem; font-family: inherit;
  }
  input[type="text"]:focus, textarea:focus, select:focus {
    outline: none; border-color: var(--forest); box-shadow: 0 0 0 3px var(--forest-soft);
  }
  textarea { min-height: 58px; resize: vertical; margin-bottom: 12px; }

  .foot-row { display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .btn-group { display: flex; gap: 8px; align-items: center; }
  .primary-btn {
    background: var(--forest); color: #ffffff; border: none;
    padding: 9px 20px; border-radius: 7px; font-size: 0.85rem; font-weight: 700;
    cursor: pointer; transition: background 0.14s;
  }
  [data-theme="dark"] .primary-btn { color: #0c1210; }
  .primary-btn:hover { background: var(--forest-hover); }
  .auto-next { display: inline-flex; align-items: center; gap: 6px; font-size: 0.78rem; color: var(--muted); cursor: pointer; }
  .auto-next input { accent-color: var(--forest); }

  /* Tab 2: Validation */
  .val-wrap { max-width: 1120px; margin: 0 auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }
  .method-note {
    background: var(--forest-soft); border-left: 3px solid var(--forest);
    color: var(--text); padding: 12px 16px; border-radius: 6px; font-size: 0.83rem;
  }
  .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; }
  .kpi-k { font-family: var(--mono); font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .kpi-v { font-family: var(--mono); font-size: 1.65rem; font-weight: 700; margin-top: 4px; }

  table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { font-family: var(--mono); font-size: 0.69rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; background: var(--bg); }
  tr:last-child td { border-bottom: none; }
  .num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .inspect-btn {
    border: 1px solid var(--forest); background: var(--forest-soft); color: var(--forest);
    padding: 4px 11px; border-radius: 5px; font-size: 0.75rem; font-weight: 700; cursor: pointer;
  }
  .inspect-btn:hover { background: var(--forest); color: #ffffff; }
  [data-theme="dark"] .inspect-btn:hover { color: #0c1210; }

  /* Modals & Toast */
  .modal-bg {
    position: fixed; inset: 0; z-index: 60; background: rgba(12, 18, 16, 0.55);
    backdrop-filter: blur(3px); display: none; align-items: center; justify-content: center; padding: 20px;
  }
  .modal-bg.show { display: flex; }
  .modal {
    width: 100%; max-width: 540px; max-height: 92vh; overflow-y: auto;
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 22px; box-shadow: 0 20px 50px rgba(0, 0, 0, 0.25);
  }
  .modal-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
  .modal-x { border: none; background: var(--surface-2); color: var(--text); width: 28px; height: 28px; border-radius: 6px; font-size: 1rem; cursor: pointer; }
  .drop-zone {
    border: 1.5px dashed var(--forest); background: var(--forest-soft);
    border-radius: 8px; padding: 16px; text-align: center; cursor: pointer; margin-bottom: 12px;
  }
  .drop-title { font-size: 0.86rem; font-weight: 700; color: var(--forest); }
  .drop-sub { font-size: 0.73rem; color: var(--muted); margin-top: 3px; }
  .kbd-grid { display: grid; grid-template-columns: auto 1fr; gap: 8px 14px; font-size: 0.83rem; align-items: center; }
  kbd {
    padding: 2px 7px; border-radius: 5px; font-family: var(--mono); font-size: 0.74rem;
    font-weight: 700; background: var(--surface-2); border: 1px solid var(--border-strong);
  }
  .toast {
    position: fixed; right: 20px; bottom: 20px; z-index: 70;
    padding: 10px 16px; border-radius: 8px; font-size: 0.82rem; font-weight: 600;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.2); opacity: 0; transform: translateY(10px);
    pointer-events: none; transition: all 0.2s;
  }
  .toast.show { opacity: 1; transform: translateY(0); }
  .toast.ok { background: var(--text); color: var(--surface); }
  .toast.err { background: var(--crimson); color: #ffffff; }

  @media (max-width: 900px) {
    .workbench { grid-template-columns: 1fr; }
    aside { border-right: none; border-bottom: 1px solid var(--border); }
    .meta-grid, .kpi-row, .form-2col { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="emblem" aria-hidden="true">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
        <path d="M3 12h2l2-6 3 12 3-9 2 5 2-2h4"/>
      </svg>
    </div>
    <div>
      <div class="brand-title">CWS Bioacoustics <span class="ver-tag">v4.4</span></div>
      <div class="brand-sub">Field Clip-Review &amp; Species Validation Workbench</div>
    </div>
  </div>

  <nav class="nav-tabs">
    <button class="nav-tab active" data-tab="review">1. Acoustic Review</button>
    <button class="nav-tab" data-tab="validation">2. Species Validation &amp; Errors</button>
  </nav>

  <div class="top-actions">
    <button type="button" class="tool-btn icon-only" id="helpBtn" title="Shortcuts (?)">?</button>
    <button type="button" class="tool-btn" id="themeBtn" title="Toggle Field Light / Canopy Dark">
      <span id="themeLbl">Dark</span>
    </button>
    <a class="tool-btn" href="/api/export_csv" download="review_records_redacted.csv">Export CSV</a>
    <a class="tool-btn" href="/api/export_methods" download="methods_and_results.md">Methods Note</a>
  </div>
</header>

<div id="simBar" class="sim-bar">
  Simulated test clips active — workflow demonstration only, not real CWS classifier accuracy.
</div>

<!-- TAB 1: REVIEW -->
<section id="pane-review" class="pane active">
  <div class="workbench">
    <aside>
      <div class="side-head">
        <span class="side-title">Recordings</span>
        <button type="button" class="import-btn" id="openImportBtn">+ Add WAV</button>
      </div>
      <div class="prog-box">
        <div class="prog-row"><span id="progText">0 / 0 verified</span><span id="progPct">0%</span></div>
        <div class="prog-track"><div class="prog-fill" id="progFill"></div></div>
      </div>
      <div class="filter-bar">
        <button type="button" class="f-btn active" data-filter="all"><span>All</span><span class="f-cnt" id="cnt-all">0</span></button>
        <button type="button" class="f-btn" data-filter="pending"><span>Pending</span><span class="f-cnt" id="cnt-pending">0</span></button>
        <button type="button" class="f-btn" data-filter="unsure"><span>Unsure</span><span class="f-cnt" id="cnt-unsure">0</span></button>
        <button type="button" class="f-btn" data-filter="lowconf"><span>Low Conf</span><span class="f-cnt" id="cnt-lowconf">0</span></button>
      </div>
      <div class="queue" id="clipQueue"></div>
    </aside>

    <main>
      <div class="panel">
        <div class="panel-head">
          <h2 class="clip-heading"><span id="clipTitle">Select a clip</span></h2>
          <div style="display:flex;gap:6px;">
            <span id="typePill" class="tag"></span>
            <span id="refPill" class="tag"></span>
          </div>
        </div>

        <div class="meta-grid" id="infoStrip"></div>

        <audio id="audioPlayer" preload="metadata" style="display:none;"></audio>

        <!-- High-DPI Native Canvas Acoustic Instrument -->
        <div class="instrument">
          <div class="inst-bar">
            <div class="inst-left">
              <span class="inst-title" id="specHeadTitle">SPECTROGRAM</span>
              <select id="cmapSelect" class="cmap-select" title="Spectrogram colormap">
                <option value="viridis">Viridis (OG)</option>
                <option value="inferno">Inferno</option>
                <option value="mono">Monochrome</option>
              </select>
              <label class="range-ctrl" title="Fine-tune background noise floor suppression (dB)" style="margin:0;">
                Floor
                <input type="range" id="dbRange" min="-20" max="20" value="0" />
                <span id="dbRangeVal">Auto</span>
              </label>
              <button type="button" class="ab-pill" id="abBadge" title="Click to clear A-B loop"></button>
            </div>
            <span class="telemetry idle" id="liveReadout">Hover spectrogram for kHz · s · dBFS</span>
          </div>

          <div class="canvas-stage" id="canvasStage">
            <canvas id="specCanvas" title="Hover for Freq/Time/dBFS · Click to seek · Drag to A-B loop a call"></canvas>
            <canvas id="waveCanvas" title="Click anywhere on waveform to seek"></canvas>
          </div>

          <div class="transport">
            <div class="tr-group">
              <button type="button" class="play-main" id="playBtn" title="Play / Pause (Space)">
                <svg id="playIcon" width="15" height="15" viewBox="0 0 24 24" fill="currentColor"><polygon points="6 4 20 12 6 20 6 4"/></svg>
              </button>
              <button type="button" class="tr-btn" id="rewBtn" title="Rewind 5s (Left Arrow)">-5s</button>
              <button type="button" class="tr-btn" id="fwdBtn" title="Forward 5s (Right Arrow)">+5s</button>
              <span class="tr-time" id="timeLbl">0:00 / 0:00</span>
              <button type="button" class="tr-btn" id="loopBtn" title="Loop clip (L)">Loop</button>
            </div>

            <div class="tr-group">
              <span class="tr-lbl">Speed</span>
              <button type="button" class="tr-btn sp-btn" data-rate="0.5">0.5x</button>
              <button type="button" class="tr-btn sp-btn active" data-rate="1.0">1.0x</button>
              <button type="button" class="tr-btn sp-btn" data-rate="1.5">1.5x</button>
              <button type="button" class="tr-btn sp-btn" data-rate="2.0">2.0x</button>
              <span class="tr-div"></span>
              <span class="tr-lbl">Filter</span>
              <button type="button" class="tr-btn active" data-filter-mode="off">Off</button>
              <button type="button" class="tr-btn" data-filter-mode="wind" title="High-pass >800 Hz (playback only)">Wind Cut</button>
              <button type="button" class="tr-btn" data-filter-mode="bird" title="Band-pass 1-8 kHz (playback only)">Bird Band</button>
              <span class="tr-div"></span>
              <span class="tr-lbl">Boost</span>
              <button type="button" class="tr-btn active" data-gain="1">1x</button>
              <button type="button" class="tr-btn" data-gain="2">2x</button>
              <button type="button" class="tr-btn" data-gain="3">3x</button>
            </div>
          </div>
        </div>

        <div class="spec-foot">
          <span>Fixed analysis: Hann · FFT 512 · 75% overlap · Click to seek, drag across a call to A–B loop</span>
          <span>Offline local workbench · Paths &amp; GPS redacted · Filters affect playback only</span>
        </div>
      </div>

      <div class="panel">
        <div class="panel-head" style="margin-bottom:10px;">
          <h3 style="margin:0;font-size:0.98rem;">Species Verification</h3>
          <span style="font-size:0.74rem;color:var(--muted);font-family:var(--mono);">1 Confirm · 2 Correct · 3 Unsure · Space Play</span>
        </div>

        <div class="dec-grid">
          <button type="button" class="dec-btn" data-val="Confirm">Confirm</button>
          <button type="button" class="dec-btn" data-val="Correct">Correct</button>
          <button type="button" class="dec-btn" data-val="Unsure">Unsure</button>
        </div>

        <label>Taxonomic Group</label>
        <div class="chip-row">
          <button type="button" class="chip cat-pill" data-cat="Bird">Bird</button>
          <button type="button" class="chip cat-pill" data-cat="Amphibian">Amphibian</button>
          <button type="button" class="chip cat-pill" data-cat="Mammal">Mammal</button>
          <button type="button" class="chip cat-pill" data-cat="Insect">Insect</button>
          <button type="button" class="chip cat-pill" data-cat="Background">Background</button>
        </div>

        <div class="form-2col">
          <div>
            <label for="finalLabel">Verified Species / Class Label</label>
            <input type="text" id="finalLabel" list="speciesList" placeholder="Enter species or Background_Wind" />
            <datalist id="speciesList"></datalist>
            <div class="quick-picks" id="speciesQuickPicks"></div>
          </div>
          <div>
            <label for="reviewerId">Reviewer ID / Initials</label>
            <input type="text" id="reviewerId" value="REV-01" placeholder="e.g., REV-01" />
          </div>
        </div>

        <label for="notes">Field Acoustic Notes (never enter GPS or reserve names)</label>
        <div class="chip-row" style="margin-bottom:7px;">
          <button type="button" class="chip noise-chip" data-tag="Wind">+ Wind</button>
          <button type="button" class="chip noise-chip" data-tag="Rain">+ Rain</button>
          <button type="button" class="chip noise-chip" data-tag="Insects">+ Insects</button>
          <button type="button" class="chip noise-chip" data-tag="Silence">+ Silence</button>
          <button type="button" class="chip noise-chip" data-tag="Faint Call">+ Faint Call</button>
        </div>
        <textarea id="notes" placeholder="e.g., Distinct down-sweep harmonic at 1.4s (~3.8 kHz); light canopy wind."></textarea>

        <div class="foot-row">
          <div class="btn-group">
            <button type="button" class="primary-btn" id="saveBtn">Save Verification</button>
            <label class="auto-next" style="margin:0;"><input type="checkbox" id="autoNext" checked /> Auto-advance</label>
          </div>
          <div class="btn-group">
            <button type="button" class="tool-btn" id="prevBtn">&larr; Prev</button>
            <button type="button" class="tool-btn" id="nextBtn">Next &rarr;</button>
          </div>
        </div>
      </div>
    </main>
  </div>
</section>

<!-- TAB 2: VALIDATION -->
<section id="pane-validation" class="pane">
  <div class="val-wrap">
    <div class="method-note">
      <strong>Class-Imbalance Evaluation Protocol:</strong> Overall accuracy is omitted because wildlife calls occupy a small fraction of field recordings. Per-species <strong>Precision, Recall, TP, FP, and FN</strong> are reported alongside every classifier error for human inspection.
    </div>
    <div class="kpi-row" id="kpiGrid"></div>
    <div class="panel">
      <div class="panel-head"><h3 style="margin:0;">Per-Species Precision &amp; Recall</h3></div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Species / Class</th><th class="num">Support</th><th class="num">TP</th><th class="num">FP</th><th class="num">FN</th><th class="num">Precision</th><th class="num">Recall</th></tr></thead>
          <tbody id="speciesBody"></tbody>
        </table>
      </div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h3 style="margin:0;">Classifier Errors (Audit Queue)</h3>
        <span style="font-size:0.76rem;color:var(--muted);">Inspect any mismatch directly in Tab 1</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Clip ID</th><th>Group</th><th>Verified Label</th><th>Classifier Prediction</th><th class="num">Conf</th><th>Notes</th><th></th></tr></thead>
          <tbody id="errorBody"></tbody>
        </table>
      </div>
    </div>
    <div class="panel">
      <div class="panel-head"><h3 style="margin:0;">Excluded / Pending Clips</h3></div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Clip ID</th><th>Audio Type</th><th>Reason Excluded</th></tr></thead>
          <tbody id="excludedBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</section>

<!-- OFFLINE + ADD WAV MODAL -->
<div id="importModal" class="modal-bg" role="dialog" aria-modal="true">
  <div class="modal">
    <div class="modal-head">
      <h3 style="margin:0;font-family:var(--serif);">Import Local Audio (.wav)</h3>
      <button type="button" class="modal-x" id="closeImportBtn">&times;</button>
    </div>
    <div class="drop-zone" id="dropZone">
      <input type="file" id="wavFileInput" accept=".wav,audio/wav" multiple style="display:none;" />
      <div class="drop-title" id="dropTitle">Click to browse or drop .wav files here</div>
      <div class="drop-sub" id="dropSub">100% offline · Original filenames are stripped &amp; auto-numbered</div>
    </div>
    <div class="form-2col">
      <div><label for="impPrefix">Clip ID Prefix</label><input type="text" id="impPrefix" value="CLIP" /></div>
      <div>
        <label for="impType">Audio Type</label>
        <select id="impType">
          <option value="Public_Sample">Public_Sample</option>
          <option value="CWS_Permitted">CWS_Permitted</option>
          <option value="Simulated">Simulated</option>
        </select>
      </div>
    </div>
    <div class="form-2col">
      <div><label for="impSource">Source (Redacted — optional)</label><input type="text" id="impSource" value="Public wildlife audio (redacted)" /></div>
      <div><label for="impPerm">Permission Basis (optional)</label><input type="text" id="impPerm" value="Open-license public sample" /></div>
    </div>
    <div class="form-2col">
      <div><label for="impRef">Reference Label (optional)</label><input type="text" id="impRef" list="speciesList" placeholder="Leave blank if unknown" /></div>
      <div>
        <label for="impRefStatus">Reference Status</label>
        <select id="impRefStatus">
          <option value="Unavailable">Unavailable</option>
          <option value="Checked">Checked</option>
          <option value="Uncertain">Uncertain</option>
        </select>
      </div>
    </div>
    <div class="form-2col">
      <div><label for="impPred">Classifier Prediction (optional)</label><input type="text" id="impPred" list="speciesList" placeholder="e.g., Malabar_Whistling_Thrush" /></div>
      <div><label for="impConf">Confidence 0.0–1.0 (optional)</label><input type="text" id="impConf" placeholder="e.g., 0.84" /></div>
    </div>
    <div class="foot-row" style="margin-top:6px;">
      <span id="impStatus" style="font-size:0.76rem;color:var(--muted);"></span>
      <div class="btn-group">
        <button type="button" class="tool-btn" id="cancelImportBtn">Cancel</button>
        <button type="button" class="primary-btn" id="submitImportBtn">Import Locally</button>
      </div>
    </div>
  </div>
</div>

<!-- SHORTCUTS MODAL -->
<div id="helpModal" class="modal-bg" role="dialog" aria-modal="true">
  <div class="modal" style="max-width:400px;">
    <div class="modal-head">
      <h3 style="margin:0;font-family:var(--serif);">Keyboard Shortcuts</h3>
      <button type="button" class="modal-x" id="closeHelpBtn">&times;</button>
    </div>
    <div class="kbd-grid">
      <kbd>Space</kbd><span>Play / Pause</span>
      <kbd>&larr; / &rarr;</kbd><span>Seek -5s / +5s</span>
      <kbd>L</kbd><span>Toggle clip Loop</span>
      <kbd>Drag Canvas</kbd><span>Loop specific call (A–B)</span>
      <kbd>1 / 2 / 3</kbd><span>Confirm / Correct / Unsure</span>
      <kbd>?</kbd><span>Toggle shortcuts</span>
      <kbd>Esc</kbd><span>Clear A–B loop or close modal</span>
    </div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
// Scientific Colormap LUTs (256 RGB entries each)
function buildLUT(stops) {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let j = 0;
    while (j < stops.length - 2 && t > stops[j + 1][0]) j++;
    const [t0, r0, g0, b0] = stops[j];
    const [t1, r1, g1, b1] = stops[j + 1];
    const u = (t - t0) / Math.max(t1 - t0, 1e-6);
    lut[i * 3]     = Math.round(r0 + (r1 - r0) * u);
    lut[i * 3 + 1] = Math.round(g0 + (g1 - g0) * u);
    lut[i * 3 + 2] = Math.round(b0 + (b1 - b0) * u);
  }
  return lut;
}
const CMAPS = {
  jungle:  buildLUT([[0,26,30,13],[0.24,53,61,19],[0.48,98,107,45],[0.70,168,123,54],[0.88,191,171,114],[1,252,244,212]]),
  inferno: buildLUT([[0,10,12,16],[0.22,52,16,74],[0.48,148,38,88],[0.72,226,98,38],[0.90,250,185,46],[1,252,250,178]]),
  canopy:  buildLUT([[0,7,13,11],[0.25,14,48,42],[0.52,22,115,86],[0.76,74,204,132],[0.92,190,242,100],[1,250,252,210]]),
  viridis: buildLUT([[0,16,14,42],[0.28,48,54,122],[0.55,33,145,140],[0.80,104,205,91],[1,253,231,37]]),
  mono:    buildLUT([[0,10,14,12],[0.5,112,130,120],[1,244,248,245]]),
};

let state = { clips: [], reviews: {}, validation: null };
let activeId = null;
let selectedDecision = "";
let selectedCategory = "";
let playbackRate = 1.0;
let isLooping = false;
let activeFilter = "all";
let knownSpecies = [];
let selectedImportFiles = [];
let currentTheme = localStorage.getItem("cws_theme") || "light";
let currentCmap = localStorage.getItem("cws_cmap_v43") || "viridis";
let floorOffsetDb = 0;
let specCache = {};
let activeSpec = null;
let hoverPos = null; // {xFrac, yFrac}
let abStart = null, abEnd = null, isDraggingAB = false, dragStartFrac = 0;
let toastTimer = null;

// Web Audio API Live Listening Aids
let audioCtx = null, hpFilter = null, lpFilter = null, gainNode = null;
let filterMode = "off", gainLevel = 1.0;

const audioEl = document.getElementById("audioPlayer");
const playIcon = document.getElementById("playIcon");
const timeLbl = document.getElementById("timeLbl");
const specCanvas = document.getElementById("specCanvas");
const waveCanvas = document.getElementById("waveCanvas");
const liveReadout = document.getElementById("liveReadout");
const abBadge = document.getElementById("abBadge");
const offscreenSpec = document.createElement("canvas");

const PAD_L = 44, PAD_R = 68, PAD_T = 14, PAD_B = 22;

function showToast(msg, type = "ok") {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = `toast ${type} show`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
}

function fmtTime(sec) {
  if (!sec || isNaN(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s < 10 ? "0" : ""}${s}`;
}

function applyTheme(theme) {
  currentTheme = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", currentTheme);
  localStorage.setItem("cws_theme", currentTheme);
  document.getElementById("themeLbl").textContent = currentTheme === "dark" ? "Light" : "Dark";
}
document.getElementById("themeBtn").addEventListener("click", () => applyTheme(currentTheme === "dark" ? "light" : "dark"));
applyTheme(currentTheme);

document.getElementById("cmapSelect").value = currentCmap;
document.getElementById("cmapSelect").addEventListener("change", e => {
  currentCmap = e.target.value;
  localStorage.setItem("cws_cmap_v43", currentCmap);
  rebuildOffscreenSpec();
  drawAll();
});
document.getElementById("dbRange").addEventListener("input", e => {
  floorOffsetDb = parseInt(e.target.value, 10);
  document.getElementById("dbRangeVal").textContent = floorOffsetDb === 0 ? "Auto" : `${floorOffsetDb > 0 ? "+" : ""}${floorOffsetDb}dB`;
  rebuildOffscreenSpec();
  drawAll();
});

function ensureWebAudio() {
  if (audioCtx) {
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return;
  }
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    audioCtx = new Ctx();
    const src = audioCtx.createMediaElementSource(audioEl);
    hpFilter = audioCtx.createBiquadFilter();
    lpFilter = audioCtx.createBiquadFilter();
    gainNode = audioCtx.createGain();
    src.connect(hpFilter); hpFilter.connect(lpFilter); lpFilter.connect(gainNode); gainNode.connect(audioCtx.destination);
    applyListeningAids();
  } catch (_) { audioCtx = null; }
}
function applyListeningAids() {
  if (!hpFilter || !lpFilter || !gainNode) return;
  if (filterMode === "wind") { hpFilter.type = "highpass"; hpFilter.frequency.value = 800; lpFilter.type = "allpass"; }
  else if (filterMode === "bird") { hpFilter.type = "highpass"; hpFilter.frequency.value = 1000; lpFilter.type = "lowpass"; lpFilter.frequency.value = 8000; }
  else { hpFilter.type = "allpass"; lpFilter.type = "allpass"; }
  gainNode.gain.value = gainLevel;
}

document.querySelectorAll("[data-filter-mode]").forEach(btn => {
  btn.addEventListener("click", () => {
    filterMode = btn.dataset.filterMode;
    document.querySelectorAll("[data-filter-mode]").forEach(b => b.classList.toggle("active", b.dataset.filterMode === filterMode));
    ensureWebAudio(); applyListeningAids();
  });
});
document.querySelectorAll("[data-gain]").forEach(btn => {
  btn.addEventListener("click", () => {
    gainLevel = parseFloat(btn.dataset.gain);
    document.querySelectorAll("[data-gain]").forEach(b => b.classList.toggle("active", parseFloat(b.dataset.gain) === gainLevel));
    ensureWebAudio(); applyListeningAids();
  });
});

// High-DPI Canvas Spectrogram & Bar-Waveform Renderer
function decodeSpecBytes(b64) {
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return arr;
}

function rebuildOffscreenSpec() {
  if (!activeSpec) return;
  const { rows, cols, bytes, db_min, db_floor, db_max } = activeSpec;
  offscreenSpec.width = cols;
  offscreenSpec.height = rows;
  const octx = offscreenSpec.getContext("2d");
  const img = octx.createImageData(cols, rows);
  const lut = CMAPS[currentCmap] || CMAPS.inferno;
  const fullSpan = Math.max(db_max - db_min, 1.0);
  const baseFloor = (typeof db_floor === "number") ? db_floor : (db_max - 45.0);
  const floorDb = Math.min(db_max - 12.0, baseFloor + floorOffsetDb);
  const effSpan = Math.max(db_max - floorDb, 12.0);

  for (let r = 0; r < rows; r++) {
    const dstRow = rows - 1 - r; // flip so high freq is at top
    for (let c = 0; c < cols; c++) {
      const q = bytes[r * cols + c];
      const db = db_min + (q / 255) * fullSpan;
      const lin = Math.max(0, Math.min(1, (db - floorDb) / effSpan));
      const norm = Math.pow(lin, 1.15);
      const idx = Math.round(norm * 255) * 3;
      const p = (dstRow * cols + c) * 4;
      img.data[p]     = lut[idx];
      img.data[p + 1] = lut[idx + 1];
      img.data[p + 2] = lut[idx + 2];
      img.data[p + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
}

function drawSpectrogram() {
  const dpr = window.devicePixelRatio || 1;
  const w = specCanvas.clientWidth || 720;
  const h = specCanvas.clientHeight || 270;
  if (specCanvas.width !== Math.round(w * dpr) || specCanvas.height !== Math.round(h * dpr)) {
    specCanvas.width = Math.round(w * dpr);
    specCanvas.height = Math.round(h * dpr);
  }
  const ctx = specCanvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = "#0b1015";
  ctx.fillRect(0, 0, w, h);

  const pw = w - PAD_L - PAD_R;
  const ph = h - PAD_T - PAD_B;
  if (!activeSpec) {
    ctx.fillStyle = "#67746b";
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillText("Loading acoustic spectrum...", PAD_L + 12, PAD_T + 26);
    return;
  }

  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(offscreenSpec, PAD_L, PAD_T, pw, ph);

  // Crisp subtle kHz grid & labels
  const maxKhz = activeSpec.max_freq_khz || 11.0;
  const fStep = maxKhz > 14 ? 4 : maxKhz > 6 ? 2 : 1;
  ctx.font = "10.5px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let khz = 0; khz <= maxKhz + 0.01; khz += fStep) {
    const y = PAD_T + ph * (1 - khz / maxKhz);
    ctx.strokeStyle = "rgba(255,255,255,0.09)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PAD_L, y); ctx.lineTo(PAD_L + pw, y); ctx.stroke();
    ctx.fillStyle = "#8da397";
    ctx.fillText(khz === 0 ? "0" : `${khz}k`, PAD_L - 7, y);
  }

  // Time axis ruler
  const dur = activeSpec.duration_sec || audioEl.duration || 4.0;
  const tStep = dur > 30 ? 10 : dur > 12 ? 5 : dur > 6 ? 2 : 1;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let t = 0; t <= dur + 0.01; t += tStep) {
    const x = PAD_L + (t / dur) * pw;
    ctx.fillStyle = "#8da397";
    ctx.fillText(`${t}s`, x, PAD_T + ph + 5);
  }

  // A-B Loop Region Overlay
  if (abStart !== null && abEnd !== null) {
    const x1 = PAD_L + (abStart / dur) * pw;
    const x2 = PAD_L + (abEnd / dur) * pw;
    ctx.fillStyle = "rgba(251, 191, 36, 0.18)";
    ctx.fillRect(x1, PAD_T, x2 - x1, ph);
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(x1, PAD_T); ctx.lineTo(x1, PAD_T + ph);
    ctx.moveTo(x2, PAD_T); ctx.lineTo(x2, PAD_T + ph);
    ctx.stroke();
  }

  // Hover dashed crosshair
  if (hoverPos) {
    const hx = PAD_L + hoverPos.xFrac * pw;
    const hy = PAD_T + (1 - hoverPos.yFrac) * ph;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.72)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(hx, PAD_T); ctx.lineTo(hx, PAD_T + ph);
    ctx.moveTo(PAD_L, hy); ctx.lineTo(PAD_L + pw, hy);
    ctx.stroke();
    ctx.restore();
  }

  // Live 60fps Playhead
  if (audioEl.duration && !isNaN(audioEl.duration)) {
    const frac = Math.min(1, Math.max(0, audioEl.currentTime / audioEl.duration));
    const px = PAD_L + frac * pw;
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, PAD_T); ctx.lineTo(px, PAD_T + ph); ctx.stroke();
  }

  // Right-side Vertical Power (dBFS) Colorbar Scale
  const cbX = PAD_L + pw + 10;
  const cbW = 10;
  const lut = CMAPS[currentCmap] || CMAPS.viridis;
  const baseFloor = (typeof activeSpec.db_floor === "number") ? activeSpec.db_floor : (activeSpec.db_max - 45.0);
  const floorDb = Math.min(activeSpec.db_max - 12.0, baseFloor + floorOffsetDb);
  const topDb = activeSpec.db_max;

  const grad = ctx.createLinearGradient(0, PAD_T, 0, PAD_T + ph);
  for (let s = 0; s <= 10; s++) {
    const frac = s / 10; // 0 = top (loudest), 1 = bottom (floor)
    const idx = Math.round(Math.pow(1 - frac, 1.15) * 255) * 3;
    grad.addColorStop(frac, `rgb(${lut[idx]},${lut[idx+1]},${lut[idx+2]})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(cbX, PAD_T, cbW, ph);
  ctx.strokeStyle = "#263942";
  ctx.lineWidth = 1;
  ctx.strokeRect(cbX + 0.5, PAD_T + 0.5, cbW - 1, ph - 1);

  ctx.fillStyle = "#8da397";
  ctx.font = "9.5px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const ticks = 4;
  for (let k = 0; k <= ticks; k++) {
    const f = k / ticks;
    const ty = PAD_T + f * ph;
    const val = Math.round(topDb - f * (topDb - floorDb));
    ctx.fillText(`${val}`, cbX + cbW + 5, ty);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillStyle = "#749483";
  ctx.fillText("dBFS", cbX + cbW + 12, PAD_T + ph + 5);
}

function drawWaveform() {
  const dpr = window.devicePixelRatio || 1;
  const w = waveCanvas.clientWidth || 720;
  const h = waveCanvas.clientHeight || 68;
  if (waveCanvas.width !== Math.round(w * dpr) || waveCanvas.height !== Math.round(h * dpr)) {
    waveCanvas.width = Math.round(w * dpr);
    waveCanvas.height = Math.round(h * dpr);
  }
  const ctx = waveCanvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  ctx.fillStyle = "#0f161d";
  ctx.fillRect(0, 0, w, h);

  const pw = w - PAD_L - PAD_R;
  const midY = h / 2;

  ctx.fillStyle = "#6c8075";
  ctx.font = "9.5px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("AMP", PAD_L - 7, midY);

  if (!activeSpec || !activeSpec.wave) return;
  const bars = activeSpec.wave;
  const playedFrac = (audioEl.duration && !isNaN(audioEl.duration)) ? audioEl.currentTime / audioEl.duration : 0;
  const step = pw / bars.length;
  const barW = Math.max(1.5, step - 1);

  for (let i = 0; i < bars.length; i++) {
    const frac = i / bars.length;
    const amp = Math.max(0.05, bars[i]) * (h * 0.42);
    const x = PAD_L + i * step;
    ctx.fillStyle = frac <= playedFrac ? "#7ca2ca" : "#263942";
    ctx.fillRect(x, midY - amp, barW, amp * 2);
  }

  // Playhead tick on waveform
  const px = PAD_L + Math.min(1, Math.max(0, playedFrac)) * pw;
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(px, 4); ctx.lineTo(px, h - 4); ctx.stroke();
}

function drawAll() { drawSpectrogram(); drawWaveform(); }

// Smooth 60fps animation loop while playing
function tickPlayhead() {
  if (!audioEl.paused && audioEl.duration && !isNaN(audioEl.duration)) {
    if (abStart !== null && abEnd !== null && audioEl.currentTime >= abEnd) {
      audioEl.currentTime = abStart;
    }
    timeLbl.textContent = `${fmtTime(audioEl.currentTime)} / ${fmtTime(audioEl.duration)}`;
    drawAll();
    requestAnimationFrame(tickPlayhead);
  }
}

window.addEventListener("resize", drawAll);

function updatePlayIcon() {
  playIcon.innerHTML = audioEl.paused
    ? '<polygon points="6 4 20 12 6 20 6 4"/>'
    : '<rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/>';
}

document.getElementById("playBtn").addEventListener("click", () => {
  ensureWebAudio();
  audioEl.paused ? audioEl.play() : audioEl.pause();
});
audioEl.addEventListener("play", () => { ensureWebAudio(); updatePlayIcon(); requestAnimationFrame(tickPlayhead); });
audioEl.addEventListener("pause", () => { updatePlayIcon(); drawAll(); });
audioEl.addEventListener("ended", () => { updatePlayIcon(); drawAll(); });
audioEl.addEventListener("loadedmetadata", () => {
  timeLbl.textContent = `0:00 / ${fmtTime(audioEl.duration)}`;
  drawAll();
});
audioEl.addEventListener("seeked", () => {
  if (audioEl.duration && !isNaN(audioEl.duration)) {
    timeLbl.textContent = `${fmtTime(audioEl.currentTime)} / ${fmtTime(audioEl.duration)}`;
  }
  drawAll();
});

function seekBy(deltaSec) {
  if (!audioEl.duration || isNaN(audioEl.duration)) return;
  audioEl.currentTime = Math.min(audioEl.duration, Math.max(0, audioEl.currentTime + deltaSec));
  drawAll();
}
document.getElementById("rewBtn").addEventListener("click", () => seekBy(-5));
document.getElementById("fwdBtn").addEventListener("click", () => seekBy(5));

function toggleLoop() {
  isLooping = !isLooping;
  audioEl.loop = isLooping;
  document.getElementById("loopBtn").classList.toggle("active", isLooping);
}
document.getElementById("loopBtn").addEventListener("click", toggleLoop);

document.querySelectorAll(".sp-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".sp-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    playbackRate = parseFloat(btn.dataset.rate);
    audioEl.playbackRate = playbackRate;
  });
});

// Canvas Hover, Click-to-Seek, and Drag-to-A-B-Loop
function clearABRegion() {
  abStart = null; abEnd = null; isDraggingAB = false;
  abBadge.classList.remove("show");
  drawAll();
}
abBadge.addEventListener("click", clearABRegion);

function getSpecFracs(e) {
  const rect = specCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const pw = rect.width - PAD_L - PAD_R;
  const ph = rect.height - PAD_T - PAD_B;
  const xFrac = (x - PAD_L) / pw;
  const yFrac = 1.0 - (y - PAD_T) / ph;
  return { xFrac, yFrac };
}

specCanvas.addEventListener("mousemove", e => {
  if (!activeSpec) return;
  const { xFrac, yFrac } = getSpecFracs(e);
  if (xFrac < 0 || xFrac > 1 || yFrac < 0 || yFrac > 1) {
    hoverPos = null;
    liveReadout.textContent = "Hover spectrogram for kHz · s · dBFS";
    liveReadout.classList.add("idle");
    drawSpectrogram();
    return;
  }
  hoverPos = { xFrac, yFrac };
  const dur = activeSpec.duration_sec || audioEl.duration || 4.0;
  const tSec = (xFrac * dur).toFixed(2);
  const fKhz = (yFrac * activeSpec.max_freq_khz).toFixed(1);
  const r = Math.min(activeSpec.rows - 1, Math.max(0, Math.round(yFrac * (activeSpec.rows - 1))));
  const c = Math.min(activeSpec.cols - 1, Math.max(0, Math.round(xFrac * (activeSpec.cols - 1))));
  const q = activeSpec.bytes[r * activeSpec.cols + c];
  const db = activeSpec.db_min + (q / 255) * (activeSpec.db_max - activeSpec.db_min);
  liveReadout.textContent = `${fKhz} kHz @ ${tSec}s · ${db.toFixed(1)} dBFS`;
  liveReadout.classList.remove("idle");

  if (isDraggingAB) {
    const a = Math.min(dragStartFrac, xFrac);
    const b = Math.max(dragStartFrac, xFrac);
    if (b - a > 0.015) { abStart = a * dur; abEnd = b * dur; }
  }
  drawSpectrogram();
});

specCanvas.addEventListener("mouseleave", () => {
  hoverPos = null;
  liveReadout.textContent = "Hover spectrogram for kHz · s · dBFS";
  liveReadout.classList.add("idle");
  drawSpectrogram();
});

specCanvas.addEventListener("mousedown", e => {
  if (e.button !== 0 || !activeSpec) return;
  const { xFrac } = getSpecFracs(e);
  dragStartFrac = Math.min(1, Math.max(0, xFrac));
  isDraggingAB = true;
  e.preventDefault();
});

window.addEventListener("mouseup", e => {
  if (!isDraggingAB) return;
  isDraggingAB = false;
  if (!activeSpec || !audioEl.duration || isNaN(audioEl.duration)) return;
  const { xFrac } = getSpecFracs(e);
  const endFrac = Math.min(1, Math.max(0, xFrac));
  const a = Math.min(dragStartFrac, endFrac);
  const b = Math.max(dragStartFrac, endFrac);
  if (b - a > 0.015) {
    abStart = a * audioEl.duration;
    abEnd = b * audioEl.duration;
    abBadge.textContent = `A–B Loop ${abStart.toFixed(1)}s–${abEnd.toFixed(1)}s ×`;
    abBadge.classList.add("show");
    audioEl.currentTime = abStart;
  } else {
    audioEl.currentTime = endFrac * audioEl.duration;
  }
  ensureWebAudio();
  if (audioEl.paused) audioEl.play();
  drawAll();
});

waveCanvas.addEventListener("click", e => {
  if (!audioEl.duration || isNaN(audioEl.duration)) return;
  const rect = waveCanvas.getBoundingClientRect();
  const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - PAD_L) / (rect.width - PAD_L - PAD_R)));
  audioEl.currentTime = frac * audioEl.duration;
  ensureWebAudio();
  if (audioEl.paused) audioEl.play();
  drawAll();
});

// Tabs
document.querySelectorAll(".nav-tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".pane").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("pane-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "validation") renderValidation();
    else drawAll();
  });
});

// Labelling Controls
function setCategory(cat) {
  selectedCategory = cat;
  document.querySelectorAll(".cat-pill").forEach(p => p.classList.toggle("active", p.dataset.cat === cat));
}
document.querySelectorAll(".cat-pill").forEach(p => p.addEventListener("click", () => setCategory(selectedCategory === p.dataset.cat ? "" : p.dataset.cat)));

function syncNoiseChips() {
  const val = document.getElementById("notes").value || "";
  document.querySelectorAll(".noise-chip").forEach(ch => ch.classList.toggle("active", val.includes(`[${ch.dataset.tag}]`)));
}
document.querySelectorAll(".noise-chip").forEach(ch => {
  ch.addEventListener("click", () => {
    const tag = `[${ch.dataset.tag}]`;
    const ta = document.getElementById("notes");
    ta.value = ta.value.includes(tag)
      ? ta.value.replace(tag, "").replace(/\s{2,}/g, " ").trim()
      : (ta.value.trim() ? `${ta.value.trim()} ${tag}` : tag);
    syncNoiseChips();
  });
});
document.getElementById("notes").addEventListener("input", syncNoiseChips);

function renderSpeciesQuickPicks() {
  const box = document.getElementById("speciesQuickPicks");
  box.innerHTML = knownSpecies.map(s => `<button type="button" class="sp-chip" data-sp="${s}">${s}</button>`).join("");
  box.querySelectorAll(".sp-chip").forEach(b => b.addEventListener("click", () => { document.getElementById("finalLabel").value = b.dataset.sp; }));
}

function setDecision(val) {
  selectedDecision = val;
  document.querySelectorAll(".dec-btn").forEach(b => b.classList.toggle("selected", b.dataset.val === val));
  const c = state.clips.find(x => x.clip_id === activeId);
  const inp = document.getElementById("finalLabel");
  document.getElementById("speciesQuickPicks").classList.toggle("show", val === "Correct" && knownSpecies.length > 0);
  if (val === "Confirm" && c && !inp.value.trim()) inp.value = c.reference_label || c.classifier_prediction || "";
  if (val === "Correct") { inp.focus(); inp.select(); }
}
document.querySelectorAll(".dec-btn").forEach(b => b.addEventListener("click", () => setDecision(b.dataset.val)));

// Queue Filtering & Rendering
function getFilteredClips() {
  return state.clips.filter(c => {
    const rev = state.reviews[c.clip_id];
    if (activeFilter === "pending") return !rev;
    if (activeFilter === "unsure") return Boolean(rev && rev.reviewer_decision === "Unsure");
    if (activeFilter === "lowconf") { const cf = parseFloat(c.classifier_confidence); return !isNaN(cf) && cf < 0.70; }
    return true;
  });
}
document.querySelectorAll(".f-btn").forEach(b => {
  b.addEventListener("click", () => {
    activeFilter = b.dataset.filter;
    document.querySelectorAll(".f-btn").forEach(x => x.classList.toggle("active", x.dataset.filter === activeFilter));
    renderQueue();
  });
});

function renderQueue() {
  const total = state.clips.length;
  const done = Object.keys(state.reviews).length;
  const pct = total ? Math.round((done / total) * 100) : 0;
  document.getElementById("progText").textContent = `${done} / ${total} verified`;
  document.getElementById("progPct").textContent = `${pct}%`;
  document.getElementById("progFill").style.width = `${pct}%`;

  document.getElementById("cnt-all").textContent = total;
  document.getElementById("cnt-pending").textContent = state.clips.filter(c => !state.reviews[c.clip_id]).length;
  document.getElementById("cnt-unsure").textContent = state.clips.filter(c => state.reviews[c.clip_id]?.reviewer_decision === "Unsure").length;
  document.getElementById("cnt-lowconf").textContent = state.clips.filter(c => { const cf = parseFloat(c.classifier_confidence); return !isNaN(cf) && cf < 0.70; }).length;

  const q = document.getElementById("clipQueue");
  q.innerHTML = "";
  const visible = getFilteredClips();
  if (!visible.length) { q.innerHTML = `<div class="q-empty">No clips match this filter.</div>`; return; }
  visible.forEach(c => {
    const rev = state.reviews[c.clip_id];
    const isMismatch = rev && rev.reviewer_decision !== "Unsure" && rev.final_label && c.classifier_prediction && rev.final_label !== c.classifier_prediction;
    const badge = !rev ? `<span class="tag t-muted">Pending</span>` : isMismatch ? `<span class="tag t-err">Mismatch</span>` : `<span class="tag t-ok">${rev.reviewer_decision}</span>`;
    const el = document.createElement("div");
    el.className = "q-item" + (c.clip_id === activeId ? " active" : "");
    el.innerHTML = `<div class="q-top"><span class="q-id">${c.clip_id}</span>${badge}</div><div class="q-sub">${c.classifier_prediction || "No prediction"} · ${c.classifier_confidence || "—"}</div>`;
    el.onclick = () => selectClip(c.clip_id);
    q.appendChild(el);
  });
}

async function loadSpecData(cid) {
  if (!specCache[cid]) {
    const res = await fetch(`/api/specdata/${encodeURIComponent(cid)}`);
    if (!res.ok) return;
    const d = await res.json();
    d.bytes = decodeSpecBytes(d.spec_b64);
    specCache[cid] = d;
  }
  if (activeId !== cid) return;
  activeSpec = specCache[cid];
  document.getElementById("specHeadTitle").textContent = `SPECTROGRAM · 0–${activeSpec.max_freq_khz.toFixed(1)} kHz`;
  rebuildOffscreenSpec();
  drawAll();
}

function selectClip(cid) {
  activeId = cid;
  const c = state.clips.find(x => x.clip_id === cid);
  if (!c) return;
  const rev = state.reviews[cid];

  document.getElementById("clipTitle").textContent = `Clip ${c.clip_id}`;
  const tp = document.getElementById("typePill");
  tp.textContent = c.audio_type || "Unknown";
  tp.className = "tag " + (c.audio_type === "Simulated" ? "t-warn" : "t-ok");

  const rp = document.getElementById("refPill");
  rp.textContent = `Ref: ${c.reference_label_status || "Unknown"}`;
  rp.className = "tag " + (c.reference_label_status === "Checked" ? "t-ok" : "t-warn");

  const cells = [
    ["Classifier Prediction", c.classifier_prediction ? `${c.classifier_prediction} (${c.classifier_confidence || "—"})` : "Not provided"],
    ["Reference Label", c.reference_label || "Unavailable"],
    ["Source (Redacted)", c.source_redacted || "—"],
    ["Permission Basis", c.permission_basis || "—"],
  ];
  document.getElementById("infoStrip").innerHTML = cells.map(([k, v]) => `<div class="meta-cell"><div class="meta-k">${k}</div><div class="meta-v">${v}</div></div>`).join("");

  clearABRegion();
  audioEl.pause();
  audioEl.src = `/api/audio/${encodeURIComponent(cid)}?t=${Date.now()}`;
  audioEl.load();
  audioEl.playbackRate = playbackRate;
  audioEl.loop = isLooping;
  updatePlayIcon();

  activeSpec = null;
  drawAll();
  loadSpecData(cid);

  setDecision(rev ? rev.reviewer_decision : "");
  setCategory(rev ? (rev.category || "") : "");
  document.getElementById("finalLabel").value = rev ? rev.final_label : (c.reference_label || c.classifier_prediction || "");
  if (rev && rev.reviewer_id) document.getElementById("reviewerId").value = rev.reviewer_id;
  document.getElementById("notes").value = rev ? rev.notes_redacted : "";
  syncNoiseChips();
  renderQueue();
}

function inspectClip(cid) {
  document.querySelector('.nav-tab[data-tab="review"]').click();
  selectClip(cid);
}
window.inspectClip = inspectClip;

function renderValidation() {
  const v = state.validation;
  if (!v) return;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi"><div class="kpi-k">Permitted Clips</div><div class="kpi-v">${v.total_clips}</div></div>
    <div class="kpi"><div class="kpi-k">Evaluated</div><div class="kpi-v" style="color:var(--forest);">${v.evaluated_clips}</div></div>
    <div class="kpi"><div class="kpi-k">Classifier Errors</div><div class="kpi-v" style="color:${v.error_count ? "var(--crimson)" : "var(--forest)"};">${v.error_count}</div></div>
    <div class="kpi"><div class="kpi-k">Excluded / Pending</div><div class="kpi-v" style="color:var(--ochre);">${v.excluded_count}</div></div>
  `;
  document.getElementById("speciesBody").innerHTML = v.per_species.length
    ? v.per_species.map(r => `<tr><td><strong>${r.species}</strong></td><td class="num">${r.support}</td><td class="num">${r.tp}</td><td class="num">${r.fp}</td><td class="num">${r.fn}</td><td class="num">${r.precision !== null ? r.precision.toFixed(3) : "—"}</td><td class="num">${r.recall !== null ? r.recall.toFixed(3) : "—"}</td></tr>`).join("")
    : `<tr><td colspan="7" style="color:var(--muted);">Verify clips in Tab 1 to compute per-species Precision &amp; Recall.</td></tr>`;

  document.getElementById("errorBody").innerHTML = v.errors.length
    ? v.errors.map(e => `<tr><td><strong>${e.clip_id}</strong></td><td>${e.category || "—"}</td><td>${e.verified_label}</td><td><span class="tag t-err">${e.classifier_prediction}</span></td><td class="num">${e.classifier_confidence || "—"}</td><td>${e.notes_redacted || "—"}</td><td class="num"><button class="inspect-btn" onclick="inspectClip('${e.clip_id}')">Inspect &rarr;</button></td></tr>`).join("")
    : `<tr><td colspan="7" style="color:var(--muted);">No classifier errors recorded yet.</td></tr>`;

  document.getElementById("excludedBody").innerHTML = v.excluded.length
    ? v.excluded.map(x => `<tr><td><strong>${x.clip_id}</strong></td><td>${x.audio_type}</td><td>${x.reason}</td></tr>`).join("")
    : `<tr><td colspan="3" style="color:var(--muted);">All clips evaluated.</td></tr>`;
}

async function loadState() {
  const res = await fetch("/api/state");
  state = await res.json();
  document.getElementById("simBar").classList.toggle("show", Boolean(state.validation && state.validation.has_simulated));
  const sp = new Set(["Background_Wind"]);
  state.clips.forEach(c => { if (c.reference_label) sp.add(c.reference_label); if (c.classifier_prediction) sp.add(c.classifier_prediction); });
  Object.values(state.reviews || {}).forEach(r => { if (r.final_label) sp.add(r.final_label); });
  knownSpecies = [...sp].sort();
  document.getElementById("speciesList").innerHTML = knownSpecies.map(s => `<option value="${s}">`).join("");
  renderSpeciesQuickPicks();
  renderQueue();
  renderValidation();
  if (state.clips.length && !activeId) selectClip(state.clips[0].clip_id);
}

document.getElementById("saveBtn").addEventListener("click", async () => {
  if (!activeId) return;
  if (!selectedDecision) { showToast("Choose Confirm, Correct, or Unsure first.", "err"); return; }
  const res = await fetch("/api/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      clip_id: activeId, reviewer_decision: selectedDecision, category: selectedCategory,
      final_label: document.getElementById("finalLabel").value,
      reviewer_id: document.getElementById("reviewerId").value,
      notes_redacted: document.getElementById("notes").value,
    }),
  });
  const data = await res.json();
  if (!res.ok) { showToast(data.error || "Save failed.", "err"); return; }
  const savedId = activeId;
  await loadState();
  showToast(`Saved ${savedId} (${data.record.reviewer_decision})`, "ok");
  if (document.getElementById("autoNext").checked) stepClip(1);
});

function stepClip(delta) {
  const pool = getFilteredClips().length ? getFilteredClips() : state.clips;
  if (!pool.length) return;
  const idx = pool.findIndex(c => c.clip_id === activeId);
  selectClip(pool[idx < 0 ? 0 : (idx + delta + pool.length) % pool.length].clip_id);
}
document.getElementById("prevBtn").addEventListener("click", () => stepClip(-1));
document.getElementById("nextBtn").addEventListener("click", () => stepClip(1));

// Offline + Add WAV Modal
const importModal = document.getElementById("importModal");
const helpModal = document.getElementById("helpModal");
const wavInput = document.getElementById("wavFileInput");
const TYPE_DEFAULTS = {
  Public_Sample: ["Public wildlife audio (redacted)", "Open-license public sample"],
  CWS_Permitted: ["CWS local batch (redacted)", "CWS Research team permitted"],
  Simulated: ["Local test batch (simulated)", "Local workflow test clip"],
};
document.getElementById("impType").addEventListener("change", e => {
  const [s, p] = TYPE_DEFAULTS[e.target.value] || TYPE_DEFAULTS.Public_Sample;
  document.getElementById("impSource").value = s;
  document.getElementById("impPerm").value = p;
});

function openImportModal() {
  selectedImportFiles = []; wavInput.value = "";
  document.getElementById("dropTitle").textContent = "Click to browse or drop .wav files here";
  document.getElementById("impStatus").textContent = "";
  importModal.classList.add("show");
}
function closeImportModal() { importModal.classList.remove("show"); }
function handleSelectedFiles(list) {
  const arr = [...list].filter(f => f.name.toLowerCase().endsWith(".wav"));
  if (!arr.length) { showToast("Select uncompressed .wav files.", "err"); return; }
  selectedImportFiles = arr;
  const mb = (arr.reduce((s, f) => s + f.size, 0) / (1024 * 1024)).toFixed(2);
  document.getElementById("dropTitle").textContent = `${arr.length} .wav file(s) ready (${mb} MB)`;
}

document.getElementById("openImportBtn").addEventListener("click", openImportModal);
document.getElementById("closeImportBtn").addEventListener("click", closeImportModal);
document.getElementById("cancelImportBtn").addEventListener("click", closeImportModal);
importModal.addEventListener("click", e => { if (e.target === importModal) closeImportModal(); });
document.getElementById("helpBtn").addEventListener("click", () => helpModal.classList.add("show"));
document.getElementById("closeHelpBtn").addEventListener("click", () => helpModal.classList.remove("show"));
helpModal.addEventListener("click", e => { if (e.target === helpModal) helpModal.classList.remove("show"); });

const dropZone = document.getElementById("dropZone");
dropZone.addEventListener("click", () => wavInput.click());
wavInput.addEventListener("change", e => handleSelectedFiles(e.target.files));
dropZone.addEventListener("dragover", e => { e.preventDefault(); });
dropZone.addEventListener("drop", e => { e.preventDefault(); handleSelectedFiles(e.dataTransfer.files); });

document.getElementById("submitImportBtn").addEventListener("click", async () => {
  if (!selectedImportFiles.length) { showToast("Choose at least one .wav file first.", "err"); return; }
  const btn = document.getElementById("submitImportBtn");
  const statusEl = document.getElementById("impStatus");
  btn.disabled = true;
  const qs = new URLSearchParams({
    id_prefix: document.getElementById("impPrefix").value,
    audio_type: document.getElementById("impType").value,
    source_redacted: document.getElementById("impSource").value,
    permission_basis: document.getElementById("impPerm").value,
    reference_label: document.getElementById("impRef").value,
    reference_label_status: document.getElementById("impRefStatus").value,
    classifier_prediction: document.getElementById("impPred").value,
    classifier_confidence: document.getElementById("impConf").value,
  });
  const importedAll = [];
  try {
    for (let i = 0; i < selectedImportFiles.length; i++) {
      statusEl.textContent = `Importing ${i + 1} of ${selectedImportFiles.length}...`;
      const res = await fetch(`/api/import_file?${qs.toString()}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: selectedImportFiles[i],
      });
      let data = {};
      try { data = await res.json(); } catch (_) {}
      if (!res.ok) { showToast(data.error || "Import failed.", "err"); statusEl.textContent = data.error || "Import failed."; return; }
      if (data.imported) importedAll.push(...data.imported);
    }
    closeImportModal();
    activeFilter = "all";
    document.querySelectorAll(".f-btn").forEach(b => b.classList.toggle("active", b.dataset.filter === "all"));
    await loadState();
    if (importedAll.length) selectClip(importedAll[0].clip_id);
    showToast(`Imported ${importedAll.length} clip(s) offline (${importedAll[0]?.clip_id})`, "ok");
  } catch (_) {
    const msg = "Could not reach local server — make sure python app.py is running.";
    statusEl.textContent = msg; showToast(msg, "err");
  } finally { btn.disabled = false; }
});

document.addEventListener("keydown", e => {
  if (e.key === "Escape") {
    if (importModal.classList.contains("show")) { closeImportModal(); return; }
    if (helpModal.classList.contains("show")) { helpModal.classList.remove("show"); return; }
    if (abStart !== null) { clearABRegion(); return; }
  }
  if (importModal.classList.contains("show")) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (e.key === "?") { helpModal.classList.toggle("show"); return; }
  if (e.code === "Space") { e.preventDefault(); ensureWebAudio(); audioEl.paused ? audioEl.play() : audioEl.pause(); }
  else if (e.code === "ArrowRight") { e.preventDefault(); seekBy(5); }
  else if (e.code === "ArrowLeft") { e.preventDefault(); seekBy(-5); }
  else if (e.key.toLowerCase() === "l") toggleLoop();
  else if (e.key === "1") setDecision("Confirm");
  else if (e.key === "2") setDecision("Correct");
  else if (e.key === "3") setDecision("Unsure");
});

loadState();
</script>
</body>
</html>
"""


def make_handler(
    data_dir: Path = DATA_DIR,
    manifest_path: Path = MANIFEST_PATH,
    review_path: Path = REVIEW_CSV_PATH,
) -> type[BaseHTTPRequestHandler]:
    class FieldWorkbenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                raw = HTML_UI.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/state":
                manifest = load_manifest(manifest_path)
                reviews = load_reviews(review_path)
                clips_ui = []
                for cid, row in manifest.items():
                    meta = None
                    try:
                        meta = get_wav_meta(resolve_audio_path(row, data_dir))
                    except Exception:
                        meta = None
                    clips_ui.append(sanitize_clip_for_ui(row, meta))
                self._send_json({
                    "clips": clips_ui,
                    "reviews": reviews,
                    "validation": compute_validation(manifest, reviews),
                })
                return

            if path.startswith("/api/specdata/"):
                cid = urllib.parse.unquote(path.removeprefix("/api/specdata/"))
                manifest = load_manifest(manifest_path)
                if cid not in manifest:
                    self._send_json({"error": "Clip not found."}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    data = get_spec_canvas_data(resolve_audio_path(manifest[cid], data_dir))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(data)
                return

            if path.startswith("/api/specgrid/"):
                cid = urllib.parse.unquote(path.removeprefix("/api/specgrid/"))
                manifest = load_manifest(manifest_path)
                if cid not in manifest:
                    self._send_json({"error": "Clip not found."}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    grid = get_spec_db_grid(resolve_audio_path(manifest[cid], data_dir))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_json(grid)
                return

            if path.startswith("/api/audio/"):
                cid = urllib.parse.unquote(path.removeprefix("/api/audio/"))
                manifest = load_manifest(manifest_path)
                if cid not in manifest:
                    self._send_json({"error": "Clip not found."}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    raw = resolve_audio_path(manifest[cid], data_dir).read_bytes()
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                total = len(raw)
                range_hdr = (self.headers.get("Range") or "").strip()
                if range_hdr.startswith("bytes="):
                    try:
                        spec = range_hdr[6:].split(",")[0].strip()
                        s_str, e_str = spec.split("-", 1)
                        if s_str:
                            start = int(s_str)
                            end = int(e_str) if e_str else total - 1
                        else:
                            start = max(0, total - int(e_str))
                            end = total - 1
                        end = min(end, total - 1)
                        if start < 0 or start > end or start >= total:
                            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                            self.send_header("Content-Range", f"bytes */{total}")
                            self.end_headers()
                            return
                        chunk = raw[start : end + 1]
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", "audio/wav")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    except Exception:
                        pass
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
                return

            if path.startswith("/api/spectrogram/"):
                cid = urllib.parse.unquote(path.removeprefix("/api/spectrogram/"))
                manifest = load_manifest(manifest_path)
                if cid not in manifest:
                    self._send_json({"error": "Clip not found."}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    png = render_spectrogram_png(resolve_audio_path(manifest[cid], data_dir), cid, manifest[cid].get("audio_type", ""))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.end_headers()
                self.wfile.write(png)
                return

            if path == "/api/export_csv":
                raw = review_path.read_bytes() if review_path.exists() else (",".join(REVIEW_FIELDS) + "\n").encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="review_records_redacted.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/export_methods":
                manifest = load_manifest(manifest_path)
                reviews = load_reviews(review_path)
                raw = build_methods_note_md(compute_validation(manifest, reviews)).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="methods_and_results.md"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            try:
                parsed = urllib.parse.urlparse(self.path)
                route = parsed.path
                if route not in {"/api/review", "/api/import", "/api/import_file"}:
                    self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self._send_json({"error": "Empty request body."}, HTTPStatus.BAD_REQUEST)
                    return
                if length > MAX_IMPORT_BYTES:
                    self.close_connection = True
                    self._send_json({"error": "File exceeds 100 MB local limit."}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return

                raw_body = self.rfile.read(length)

                if route == "/api/import_file":
                    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                    q = lambda k, d="": (qs.get(k, [d])[0] or "").strip()
                    try:
                        imported = import_clips(
                            files=[raw_body],
                            id_prefix=q("id_prefix", "CLIP"),
                            audio_type=q("audio_type", "Public_Sample"),
                            source_redacted=q("source_redacted", ""),
                            permission_basis=q("permission_basis", ""),
                            reference_label=q("reference_label", ""),
                            reference_label_status=q("reference_label_status", "Unavailable"),
                            classifier_prediction=q("classifier_prediction", ""),
                            classifier_confidence=q("classifier_confidence", ""),
                            data_dir=data_dir,
                            manifest_path=manifest_path,
                        )
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json({"imported": imported, "count": len(imported)}, HTTPStatus.OK)
                    return

                try:
                    payload = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json({"error": "Invalid JSON."}, HTTPStatus.BAD_REQUEST)
                    return

                if route == "/api/import":
                    try:
                        imported = import_clips(
                            files=payload.get("files") or [],
                            id_prefix=payload.get("id_prefix", "CLIP"),
                            audio_type=payload.get("audio_type", "Public_Sample"),
                            source_redacted=payload.get("source_redacted", ""),
                            permission_basis=payload.get("permission_basis", ""),
                            reference_label=payload.get("reference_label", ""),
                            reference_label_status=payload.get("reference_label_status", "Unavailable"),
                            classifier_prediction=payload.get("classifier_prediction", ""),
                            classifier_confidence=payload.get("classifier_confidence", ""),
                            data_dir=data_dir,
                            manifest_path=manifest_path,
                        )
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json({"imported": imported, "count": len(imported)}, HTTPStatus.OK)
                    return

                cid = (payload.get("clip_id") or "").strip()
                manifest = load_manifest(manifest_path)
                if cid not in manifest:
                    self._send_json({"error": "Clip ID not in permitted manifest."}, HTTPStatus.NOT_FOUND)
                    return
                try:
                    record = save_review(
                        clip_row=manifest[cid],
                        reviewer_decision=payload.get("reviewer_decision", ""),
                        category=payload.get("category", ""),
                        final_label=payload.get("final_label", ""),
                        reviewer_id=payload.get("reviewer_id", ""),
                        notes_redacted=payload.get("notes_redacted", ""),
                        review_path=review_path,
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"record": record}, HTTPStatus.OK)
            except Exception as exc:
                self._send_json({"error": f"Server error: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return FieldWorkbenchHandler


def bind_server(host: str, start_port: int) -> tuple[ThreadingHTTPServer, int]:
    handler = make_handler()
    for port in range(start_port, start_port + 15):
        try:
            return ThreadingHTTPServer((host, port), handler), port
        except OSError:
            continue
    server = ThreadingHTTPServer((host, 0), handler)
    return server, server.server_address[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CWS Bioacoustics Field Workbench v4.4.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    if not MANIFEST_PATH.exists():
        print("Manifest missing. Run `python generate_simulated_clips.py` first.")
        return

    server, port = bind_server(args.host, args.port)
    url = f"http://{args.host}:{port}/"
    print(f"CWS Bioacoustics Field Workbench v4.4 running offline at {url} (Press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
