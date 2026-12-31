# TS3428: End-to-End Offline Clip-Review Workflow & Test Note

**Team:** Team Tatva (T-052), Atria Institute of Technology | **Partner:** Centre for Wildlife Studies (CWS), Bengaluru

## 1. End-to-End Workflow Connected
1. **Clip Viewer (`index.html` + `server.py`):** Launches locally on `http://127.0.0.1:8080` (zero Flask, zero cloud upload), loads permitted clips (`SIM-001` to `SIM-006` or Offline Hard Disk WAVs), plays audio, renders FFT spectrogram and detection boxes, filters `<220 Hz` wind (`highpass_clean_32k`), and trims silence (`detect_and_trim_empty`).
2. **Label Decisions (`index.html` + `review_decisions.py`):** Reviewer applies `Confirm`, `Correct/Rectify` (preserves `original_ai_label`), or `Unsure` (leaves `final_label` blank); high-confidence calls (`>= 65%`) auto-verify while uncertain clips route to human review.
3. **Save & Retrieve Review Record (`tatva_cws_redacted_validation.csv`):** Exports and retrieves `clip_id`, `reference_label`, `reference_status`, `original_ai_label`, `ai_confidence`, `reviewer_decision`, `final_label`, `provenance_source`, `zone` (`REDACTED_ZONE`), and `reviewed_at_utc`.

## 2. End-to-End Verification Results (Permitted Synthetic Set)
- **Automated Checks:** `py_compile server.py` PASS; JS syntax PASS; 109 DOM IDs verified (0 missing); 80 Hz wind cut >88%; 5 s silent WAV flagged `isEmpty=True`.
- **Full Flow Check (`SIM-001` to `SIM-006`):** Opened clip, played audio, inspected spectrogram, tested Confirm/Rectify/Unsure, exported CSV, and retrieved saved records cleanly.
- **Safeguards:** Permitted synthetic inputs only (zero restricted CWS recordings); **0 GPS coordinates, 0 park names, and 0 raw file paths** in UI or exported CSV.
  
## 3. How a Reviewer Retrieves a Saved Review Record
1. **In-Studio Archive:** Open the **Redacted Provenance & Export Archive** tab in `index.html` to view any saved decision by `clip_id` (`SIM-001` to `SIM-006`).
2. **From Exported CSV:** Open `tatva_cws_redacted_validation.csv` from the local Downloads folder (or approved Offline Hard Disk) in Excel/Notepad, or filter by `clip_id` using Python `csv.DictReader` to retrieve `reference_label`, `original_ai_label`, `reviewer_decision`, `final_label`, and `provenance_source`.
