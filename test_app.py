"""Comprehensive end-to-end verification suite for CWS Field Workbench (v4.4)."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from app import DATA_DIR, HTML_UI, MANIFEST_PATH, REVIEW_FIELDS, load_manifest, load_reviews, make_handler


def post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def post_raw(url: str, raw: bytes) -> tuple[int, dict]:
    req = urllib.request.Request(
        url, data=raw, headers={"Content-Type": "application/octet-stream"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def run_tests() -> None:
    # 0. JavaScript syntax verification via Node (if installed)
    m = re.search(r"<script>(.*?)</script>", HTML_UI, re.S)
    assert m, "Missing <script> block"
    if shutil.which("node"):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(m.group(1))
            js_path = tf.name
        try:
            res = subprocess.run(["node", "--check", js_path], capture_output=True, text=True)
            assert res.returncode == 0, f"JS syntax error: {res.stderr}"
        finally:
            Path(js_path).unlink(missing_ok=True)

    manifest = load_manifest(MANIFEST_PATH)
    assert len(manifest) == 6

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_data = Path(tmpdir) / "data"
        shutil.copytree(DATA_DIR, tmp_data)
        tmp_manifest = tmp_data / "sample_manifest.csv"
        tmp_csv = tmp_data / "review_records.csv"
        if tmp_csv.exists():
            tmp_csv.unlink()

        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_data, tmp_manifest, tmp_csv))
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()

        try:
            base = f"http://127.0.0.1:{port}"

            # 1. HTML UI markers, headers, colorbar & single-line select fix
            with urllib.request.urlopen(f"{base}/") as r:
                html = r.read().decode("utf-8")
                assert r.headers.get("Cache-Control") == "no-store"
            for marker in (
                "v4.4", "Viridis (OG)", "specCanvas", "waveCanvas", "dBFS",
                "width: auto; background: #182630", "Wind Cut", "Bird Band",
                'data-rate="2.0"', "loopBtn", "+ Add WAV", "helpModal", "themeBtn",
            ):
                assert marker in html, f"Missing UI marker: {marker}"

            # 2. State redaction + metadata
            with urllib.request.urlopen(f"{base}/api/state") as r:
                state = json.loads(r.read().decode("utf-8"))
            assert len(state["clips"]) == 6
            for c in state["clips"]:
                assert "audio_relpath" not in c
                assert c["duration_sec"] > 0 and c["max_freq_khz"] > 0

            # 3. Audio (200 OK + 206 Partial Content Range + 416 Out of Range) & Specdata for all 6 clips
            for cid in manifest:
                with urllib.request.urlopen(f"{base}/api/audio/{cid}") as r:
                    assert r.status == 200
                    assert r.headers.get("Accept-Ranges") == "bytes"
                    assert r.read()[:4] == b"RIFF"

                rng_req = urllib.request.Request(f"{base}/api/audio/{cid}", headers={"Range": "bytes=0-127"})
                with urllib.request.urlopen(rng_req) as r:
                    assert r.status == 206
                    assert r.headers.get("Content-Range", "").startswith("bytes 0-127/")
                    assert len(r.read()) == 128

                with urllib.request.urlopen(f"{base}/api/specdata/{cid}") as r:
                    sd = json.loads(r.read().decode("utf-8"))
                raw_spec = base64.b64decode(sd["spec_b64"])
                assert len(raw_spec) == sd["rows"] * sd["cols"]
                assert sd["db_min"] < sd["db_floor"] < sd["db_max"]
                assert len(sd["wave"]) == 240

            # 416 range error check
            try:
                urllib.request.urlopen(urllib.request.Request(f"{base}/api/audio/SIM-001", headers={"Range": "bytes=99999999-"}))
                raise AssertionError("Expected HTTP 416")
            except urllib.error.HTTPError as err:
                assert err.code == 416

            # 4. Raw binary /api/import_file: 32-bit float stereo WAV + blank default metadata + safeguards
            sr = 22050
            t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
            stereo_f32 = np.column_stack([0.4 * np.sin(2 * np.pi * 3200 * t)] * 2).astype(np.float32)
            f32_buf = io.BytesIO()
            wavfile.write(f32_buf, sr, stereo_f32)

            qs_ok = urllib.parse.urlencode({"id_prefix": "PUB", "audio_type": "Public_Sample", "source_redacted": "", "permission_basis": ""})
            code, imp = post_raw(f"{base}/api/import_file?{qs_ok}", f32_buf.getvalue())
            assert code == 200 and imp["count"] == 1
            new_cid = imp["imported"][0]["clip_id"]
            assert new_cid == "PUB-001"
            assert "audio_relpath" not in imp["imported"][0]
            assert imp["imported"][0]["source_redacted"] == "Public wildlife audio (redacted)"
            assert (tmp_data / "imported_audio" / "PUB-001.wav").exists()

            # Non-WAV rejected cleanly
            code, bad_wav = post_raw(f"{base}/api/import_file?{qs_ok}", b"not a wav file")
            assert code == 400 and "wav" in bad_wav["error"].lower()

            # GPS in import metadata blocked
            qs_gps = urllib.parse.urlencode({"id_prefix": "PUB", "audio_type": "Public_Sample", "source_redacted": "12.9716, 77.5946"})
            code, bad_gps = post_raw(f"{base}/api/import_file?{qs_gps}", f32_buf.getvalue())
            assert code == 400 and "GPS" in bad_gps["error"]

            # 5. Review validation & GPS safeguard
            code, err = post_json(f"{base}/api/review", {
                "clip_id": "SIM-001", "reviewer_decision": "Confirm", "category": "Bird",
                "final_label": "Simulated_Bird", "reviewer_id": "REV-01", "notes_redacted": "Near 12.9716, 77.5946",
            })
            assert code == 400 and "GPS" in err["error"]

            code, err = post_json(f"{base}/api/review", {
                "clip_id": "SIM-001", "reviewer_decision": "Correct", "category": "Bird",
                "final_label": "", "reviewer_id": "REV-01", "notes_redacted": "Missing label",
            })
            assert code == 400

            for cid, dec, cat, lbl, note in [
                ("SIM-001", "Confirm", "Bird", "Simulated_Bird", "Clear bird call [Wind]"),
                ("SIM-004", "Correct", "Background", "Background_Wind", "Wind whistle false positive [Wind]"),
                ("SIM-006", "Unsure", "Amphibian", "", "Unclear frog call [Rain]"),
            ]:
                code, _ = post_json(f"{base}/api/review", {
                    "clip_id": cid, "reviewer_decision": dec, "category": cat,
                    "final_label": lbl, "reviewer_id": "REV-01", "notes_redacted": note,
                })
                assert code == 200

            reloaded = load_reviews(tmp_csv)
            assert len(reloaded) == 3 and set(reloaded["SIM-001"].keys()) == set(REVIEW_FIELDS)

            with urllib.request.urlopen(f"{base}/api/state") as r:
                v = json.loads(r.read().decode("utf-8"))["validation"]
            assert v["total_clips"] == 7 and v["evaluated_clips"] == 2 and v["error_count"] == 1 and v["excluded_count"] == 5

            # 6. Export CSV & Methods Note checks
            with urllib.request.urlopen(f"{base}/api/export_csv") as r:
                csv_txt = r.read().decode("utf-8")
            assert "audio_relpath" not in csv_txt and "SIM-001" in csv_txt

            with urllib.request.urlopen(f"{base}/api/export_methods") as r:
                md = r.read().decode("utf-8")
            assert "Per-Species Precision & Recall" in md and "Simulated Data Notice" in md

        finally:
            server.shutdown()
            server.server_close()

    print("ALL v4.4 THOROUGH END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
