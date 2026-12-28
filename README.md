# CWS Bioacoustics — Clip-Review & Validation Studio (Master Prototype v3.0)

An offline, reproducible Python clip-review and validation workbench built for the **Centre for Wildlife Studies (CWS) "Identifying Species by Sound" (B11)** brief and **ProjeX Tasks 1–3**.

## Key Capabilities
- **100% Offline & Location-Safe (`127.0.0.1`):** Zero cloud uploads or external CDNs; raw file paths are stripped from UI APIs, imported filenames are replaced with non-identifying Clip IDs, and GPS coordinates are blocked in metadata and notes.
- **Offline `+ Add Clip` Importer:** Drag-and-drop single or batch `.wav` files (8/16/24/32-bit or 32-bit float, up to 100 MB each) with auto-defaulted redacted provenance.
- **Audio & Spectrogram Inspector:** HTTP 206 byte-range seeking, `-5s / +5s` skip buttons, `0.5x – 2.0x` playback speeds, full-clip **Loop** (`L`), **Drag-to-Loop A–B call region** on the spectrogram, pinned live `kHz @ s · dBFS` hover readout, and **Live Listening Aids** (`Wind Cut >800 Hz`, `Bird Band 1–8 kHz`, `1x/2x/3x` Gain Boost—playback only, never modifying the original audio or fixed spectrogram).
- **Fast Reviewer Controls:** Queue filter pills (`All`, `Pending`, `Unsure`, `Low Conf`), `Confirm / Correct / Unsure` (`1/2/3`), Category pills, Species Autocomplete + Quick-Pick chips on Correct, one-click Noise/Quality chips, Light/Dark mode toggle, and `?` shortcut sheet.
- **Class-Imbalance Validation (`Tab 2`):** Per-species Precision, Recall, TP, FP, FN (intentionally omitting misleading overall accuracy), clickable Classifier Error List, Excluded/Pending audit table, redacted CSV export, and reproducible Methods Note (`.md`).

## How to Run
Unzip this folder, open Command Prompt inside `cws_clip_review_master_v3`, and run:
```bash
python app.py
```
It opens automatically at `http://127.0.0.1:8766/` (or the next free local port).

To run the automated end-to-end verification suite:
```bash
python test_app.py
```
