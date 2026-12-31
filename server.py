"""
Tatva Bioacoustics Studio v6.7 (FINAL) — 100% Offline BirdNET+ V3.0 Server
Team Tatva (T-052) · Atria Institute of Technology · CWS Bioacoustics

- Zero web-framework dependencies (uses Python built-in ThreadingHTTPServer)
- Runs Cornell's BirdNET+ V3.0 ONNX (11,709 real wildlife species: birds, frogs, insects, mammals)
- High-pass wind/rumble pre-filter (< 220 Hz) + Empty/Silence auto-trimmer before inference
- Multi-window overlap + temporal consensus scoring to maximize AI prediction accuracy & minimize human review
- 100% Offline on http://127.0.0.1:8080 (0 bytes uploaded to cloud)
"""
import inspect
import json
import os
import re
import time
import wave
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np

APP_DIR = Path(__file__).resolve().parent
MODEL = None
MODEL_STATUS = "loading"
MODEL_ERROR = ""
MODEL_LOCK = threading.Lock()


def load_birdnet_model():
    global MODEL, MODEL_STATUS, MODEL_ERROR
    try:
        import birdnet
        print("[Tatva Studio] Loading BirdNET+ V3.0 ONNX model (11,709 species)...")
        print("[Tatva Studio] First run downloads ~350 MB into local offline cache. Please wait...")
        m = birdnet.load("acoustic", "3.0", "onnx")
        with MODEL_LOCK:
            MODEL = m
            MODEL_STATUS = "ready"
        print("[Tatva Studio] BirdNET+ V3.0 READY at http://127.0.0.1:8080")
    except Exception as exc:
        with MODEL_LOCK:
            MODEL_STATUS = "error"
            MODEL_ERROR = str(exc)
        print(f"[Tatva Studio] BirdNET load error: {exc}")


def decode_to_mono_32k(src_path: str):
    """Decode any audio format (MP3/M4A/OGG/WebM/WAV/FLAC) to float32 mono 32kHz numpy array."""
    # 1. Try PyAV (bundles FFmpeg natively on Windows)
    try:
        import av
        container = av.open(src_path)
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=32000)
        chunks = []
        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                chunks.append(rframe.to_ndarray().reshape(-1))
        container.close()
        if chunks:
            return np.concatenate(chunks).astype(np.float32) / 32768.0, 32000
    except Exception:
        pass

    # 2. Try soundfile
    try:
        import soundfile as sf
        data, sr = sf.read(src_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != 32000 and len(mono) > 1:
            n_new = int(round(len(mono) * 32000 / sr))
            x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
            mono = np.interp(x_new, x_old, mono).astype(np.float32)
        return mono, 32000
    except Exception:
        pass

    # 3. Built-in stdlib wave fallback (handles uncompressed WAV with zero extra libs)
    try:
        with wave.open(src_path, "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return None, 32000
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            if sr != 32000 and len(arr) > 1:
                n_new = int(round(len(arr) * 32000 / sr))
                x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                x_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
                arr = np.interp(x_new, x_old, arr).astype(np.float32)
            return arr, 32000
    except Exception:
        return None, 32000


def highpass_clean_32k(mono: np.ndarray, sr: int = 32000, cutoff_hz: float = 220.0) -> np.ndarray:
    """Gentle FFT high-pass wind/rumble filter (<220 Hz) + peak normalization for cleaner BirdNET inference."""
    if len(mono) < 512:
        return mono
    spec = np.fft.rfft(mono)
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    # Smooth transition ramp 120 Hz -> cutoff_hz so no ringing artifacts occur
    gain = np.ones_like(freqs, dtype=np.float32)
    gain[freqs < 120.0] = 0.05
    ramp = (freqs >= 120.0) & (freqs < cutoff_hz)
    gain[ramp] = 0.05 + 0.95 * ((freqs[ramp] - 120.0) / max(1.0, cutoff_hz - 120.0))
    cleaned = np.fft.irfft(spec * gain, n=len(mono)).astype(np.float32)
    peak = float(np.max(np.abs(cleaned)) + 1e-9)
    if 0.01 < peak < 0.75:
        cleaned = cleaned * (0.82 / peak)
    return np.clip(cleaned, -0.99, 0.99)


def write_wav_16bit(path: str, mono: np.ndarray, sr: int = 32000):
    pcm = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def detect_and_trim_empty(mono: np.ndarray, sr: int = 32000, auto_trim: bool = True):
    """
    Scan 0.5s windows for real wildlife bio-band energy (650 Hz - 9500 Hz) & RMS amplitude.
    Returns (trimmed_mono, stats_dict).
    If the entire file is silent / empty / low-freq rumble only, stats['isEmpty'] = True.
    """
    total_sec = len(mono) / float(sr)
    if len(mono) < sr // 4:
        return mono, {"isEmpty": True, "totalSec": round(total_sec, 2), "activeSec": 0.0, "skippedSec": round(total_sec, 2), "emptyPct": 100}

    win = sr // 2  # 0.5s window
    n_wins = max(1, len(mono) // win)
    active_mask = np.zeros(n_wins, dtype=bool)
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    bio_idx = (freqs >= 650) & (freqs <= 9500)

    for i in range(n_wins):
        seg = mono[i * win : (i + 1) * win]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms < 0.0045:  # Near silence
            continue
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        total_e = float(np.sum(spec) + 1e-12)
        bio_e = float(np.sum(spec[bio_idx]))
        bio_ratio = bio_e / total_e
        if bio_ratio >= 0.08 or (rms >= 0.015 and bio_ratio >= 0.04):
            active_mask[i] = True

    active_wins = int(np.sum(active_mask))
    active_sec = round(active_wins * 0.5, 2)
    skipped_sec = round(max(0.0, total_sec - active_sec), 2)
    empty_pct = int(round((skipped_sec / max(0.01, total_sec)) * 100))

    if active_wins == 0:
        return mono, {
            "isEmpty": True,
            "totalSec": round(total_sec, 2),
            "activeSec": 0.0,
            "skippedSec": round(total_sec, 2),
            "emptyPct": 100,
        }

    # If long recording has >= 30% empty silence and auto_trim is ON, pad active windows by 0.5s and stitch
    if auto_trim and skipped_sec >= 1.5 and empty_pct >= 30:
        padded = active_mask.copy()
        for i in range(n_wins):
            if active_mask[i]:
                if i > 0:
                    padded[i - 1] = True
                if i + 1 < n_wins:
                    padded[i + 1] = True
        kept = [mono[i * win : (i + 1) * win] for i in range(n_wins) if padded[i]]
        trimmed = np.concatenate(kept) if kept else mono
        if len(trimmed) < sr * 3 and len(mono) >= sr * 3:
            trimmed = mono[: max(len(trimmed), sr * 3)]
        return trimmed, {
            "isEmpty": False,
            "trimmed": True,
            "totalSec": round(total_sec, 2),
            "activeSec": active_sec,
            "skippedSec": skipped_sec,
            "emptyPct": empty_pct,
        }

    return mono, {
        "isEmpty": False,
        "trimmed": False,
        "totalSec": round(total_sec, 2),
        "activeSec": active_sec,
        "skippedSec": skipped_sec,
        "emptyPct": empty_pct,
    }


def split_species_name(raw_name: str):
    s = str(raw_name).strip()
    if "_" in s:
        sci, common = s.split("_", 1)
        return common.strip(), sci.strip()
    return s, ""


def run_birdnet_predict(model, target_path: str):
    """Run BirdNET with 1.5s sliding-window overlap when supported for maximum detection accuracy."""
    kwargs = {"top_k": 5, "default_confidence_threshold": 0.06}
    try:
        sig = inspect.signature(model.predict)
        if "overlap_duration_s" in sig.parameters:
            kwargs["overlap_duration_s"] = 1.5
        elif "overlap" in sig.parameters:
            kwargs["overlap"] = 1.5
    except Exception:
        pass
    try:
        return model.predict(target_path, **kwargs)
    except TypeError:
        return model.predict(target_path, top_k=5, default_confidence_threshold=0.06)


def parse_multipart_form(content_type: str, body: bytes):
    """Lightweight stdlib multipart/form-data parser (Python 3.11-3.14 safe)."""
    m = re.search(r'boundary=([^;\s]+)', content_type or "")
    if not m:
        return None, None, {}
    boundary = m.group(1).strip('"').encode("latin1")
    parts = body.split(b"--" + boundary)
    filename, file_bytes = None, None
    fields = {}
    for part in parts:
        if b"Content-Disposition" not in part:
            continue
        header_end = part.find(b"\r\n\r\n")
        if header_end == -1:
            continue
        headers_raw = part[:header_end].decode("latin1", errors="ignore")
        payload = part[header_end + 4:]
        if payload.endswith(b"\r\n"):
            payload = payload[:-2]
        fn_m = re.search(r'filename="([^"]*)"', headers_raw)
        name_m = re.search(r'name="([^"]*)"', headers_raw)
        if fn_m:
            filename = fn_m.group(1) or "clip.wav"
            file_bytes = payload
        elif name_m:
            fields[name_m.group(1)] = payload.decode("utf-8", errors="ignore")
    return filename, file_bytes, fields


class TatvaHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send_cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, code: int, obj: dict):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self._send_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html_bytes = (APP_DIR / "index.html").read_bytes()
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if self.path.startswith("/api/status") or self.path.startswith("/ping"):
            with MODEL_LOCK:
                self._send_json(200, {
                    "status": MODEL_STATUS,
                    "engine": "BirdNET+ V3.0 ONNX (11,709 Species · Autonomous Offline)",
                    "error": MODEL_ERROR,
                    "offline": True,
                })
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self.path.startswith("/api/analyze"):
            self._send_json(404, {"error": "Not found"})
            return

        with MODEL_LOCK:
            st = MODEL_STATUS
            err = MODEL_ERROR
            model = MODEL

        if st == "loading":
            self._send_json(503, {"error": "BirdNET 3.0 is still loading (~20-40s on first run). Wait for the green banner and retry."})
            return
        if st != "ready" or model is None:
            self._send_json(500, {"error": f"BirdNET 3.0 unavailable: {err}"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        filename, file_bytes, fields = parse_multipart_form(self.headers.get("Content-Type", ""), body)
        if not file_bytes:
            self._send_json(400, {"error": "No audio file received."})
            return

        auto_trim = fields.get("auto_trim", "1") != "0"
        ext = Path(filename).suffix.lower() or ".wav"
        tmp_path = None
        clean_wav = None
        t0 = time.perf_counter()

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            mono, sr = decode_to_mono_32k(tmp_path)
            activity = {"isEmpty": False, "trimmed": False, "totalSec": 0.0, "activeSec": 0.0, "skippedSec": 0.0, "emptyPct": 0}
            target_path = tmp_path

            if mono is not None:
                trimmed_mono, activity = detect_and_trim_empty(mono, sr, auto_trim=auto_trim)
                if activity["isEmpty"]:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    print(f"[Empty Detector] Skipped empty/silent file ({activity['totalSec']}s, 0.0s animal activity)")
                    self._send_json(200, {
                        "isEmpty": True,
                        "activity": activity,
                        "label": "Empty_No_Animal",
                        "sciName": "Silent / Wind-Only Recording (Auto-Skipped)",
                        "confidence": 0.99,
                        "margin": 0.99,
                        "autoVerified": True,
                        "top3": [{"label": "Empty_No_Animal", "sciName": "No animal sound detected", "prob": 0.99}],
                        "segments": [],
                        "elapsed_ms": elapsed_ms,
                        "engine": "EMPTY GATE (SKIPPED)",
                        "summary": f"Empty recording detected ({activity['totalSec']}s total, 0.0s wildlife activity). Auto-skipped before BirdNET."
                    })
                    return
                cleaned_mono = highpass_clean_32k(trimmed_mono, sr)
                clean_wav = tmp_path + "_active32k.wav"
                write_wav_16bit(clean_wav, cleaned_mono, sr)
                target_path = clean_wav

            result = run_birdnet_predict(model, target_path)
            df = result.to_dataframe()
            elapsed_ms = int((time.perf_counter() - t0) * 1000)

            trim_note = f" Auto-trimmed {activity['skippedSec']}s of empty silence." if activity.get("trimmed") else ""

            if df is None or len(df) == 0:
                self._send_json(200, {
                    "isEmpty": True,
                    "activity": activity,
                    "label": "Empty_No_Animal",
                    "sciName": "No animal call above threshold",
                    "confidence": 0.90,
                    "margin": 0.90,
                    "autoVerified": True,
                    "top3": [{"label": "Empty_No_Animal", "sciName": "Ambient / Wind / Silence", "prob": 0.90}],
                    "segments": [],
                    "elapsed_ms": elapsed_ms,
                    "engine": "BIRDNET 3.0 (EMPTY)",
                    "summary": f"BirdNET 3.0 scanned this recording in {elapsed_ms} ms and found no animal calls.{trim_note}"
                })
                return

            col_species = "species_name" if "species_name" in df.columns else df.columns[2]
            col_conf = "confidence" if "confidence" in df.columns else df.columns[-1]
            col_start = "start_time" if "start_time" in df.columns else None
            col_end = "end_time" if "end_time" in df.columns else None

            # Temporal consensus aggregation: peak confidence + small multi-window consistency boost
            df = df.sort_values(col_conf, ascending=False)
            grouped = df.groupby(col_species, as_index=False).agg(
                max_conf=(col_conf, "max"),
                hits=(col_conf, "count"),
            )
            grouped["consensus"] = np.minimum(0.999, grouped["max_conf"] + np.minimum(0.06, (grouped["hits"] - 1) * 0.015))
            agg = grouped.sort_values(["consensus", "max_conf"], ascending=False)

            top_sp_raw = agg.iloc[0][col_species]
            top_common, top_sci = split_species_name(top_sp_raw)
            top_conf = round(float(agg.iloc[0]["max_conf"]), 3)
            second_conf = round(float(agg.iloc[1]["max_conf"]), 3) if len(agg) > 1 else 0.0
            margin = round(max(0.0, top_conf - second_conf), 3)
            auto_verified = bool(top_conf >= 0.65 and (margin >= 0.12 or top_conf >= 0.80))

            top3 = []
            for _, r in agg.head(5).iterrows():
                c_name, s_name = split_species_name(r[col_species])
                top3.append({"label": c_name.replace(" ", "_"), "sciName": s_name, "prob": round(float(r["max_conf"]), 3)})

            segments = []
            for _, r in df.head(25).iterrows():
                c_name, s_name = split_species_name(r[col_species])
                segments.append({
                    "tStart": round(float(r[col_start]), 2) if col_start else 0.0,
                    "tEnd": round(float(r[col_end]), 2) if col_end else 3.0,
                    "label": c_name.replace(" ", "_"),
                    "sciName": s_name,
                    "confidence": round(float(r[col_conf]), 3),
                })

            top_rows = df[df[col_species] == top_sp_raw]
            st_top = float(top_rows.iloc[0][col_start]) if col_start and len(top_rows) else 0.0
            en_top = float(top_rows.iloc[0][col_end]) if col_end and len(top_rows) else 3.0
            auto_note = " Auto-verified by AI (no human action needed)." if auto_verified else " Flagged for quick human check."
            print(f"[BirdNET 3.0] Top: {top_common} ({top_sci}) {top_conf*100:.1f}% (margin {margin*100:.0f}%) in {elapsed_ms}ms{trim_note}")

            self._send_json(200, {
                "isEmpty": False,
                "activity": activity,
                "label": top_common.replace(" ", "_"),
                "sciName": top_sci,
                "confidence": top_conf,
                "margin": margin,
                "autoVerified": auto_verified,
                "top3": top3,
                "segments": segments,
                "elapsed_ms": elapsed_ms,
                "engine": "BIRDNET 3.0 (OFFLINE)",
                "summary": (
                    f"Offline BirdNET 3.0 identified {top_common}"
                    + (f" ({top_sci})" if top_sci else "")
                    + f" at {st_top:.1f}s-{en_top:.1f}s with {top_conf * 100:.1f}% confidence "
                    + f"({len(segments)} call segment(s) in {elapsed_ms} ms).{trim_note}{auto_note}"
                ),
            })
        except Exception as exc:
            print(f"[BirdNET 3.0 ERROR] {exc}")
            self._send_json(500, {"error": f"Audio analysis failed: {exc}"})
        finally:
            for p in (tmp_path, clean_wav):
                if p and os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass


if __name__ == "__main__":
    threading.Thread(target=load_birdnet_model, daemon=True).start()
    threading.Timer(1.6, lambda: webbrowser.open("http://127.0.0.1:8080")).start()
    print("[Tatva Studio] Starting server at http://127.0.0.1:8080 ...")
    ThreadingHTTPServer(("127.0.0.1", 8080), TatvaHandler).serve_forever()
