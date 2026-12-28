"""TS3427: Label decision controls and redacted provenance storage.

Handles reviewer decisions (Confirm / Correct / Unsure), sound category
validation, GPS coordinate blocking, and redacted CSV persistence without
exposing raw audio file paths or confidential recording locations.
"""

from __future__ import annotations

import csv
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

VALID_DECISIONS = ("Confirm", "Correct", "Unsure")
VALID_CATEGORIES = ("Bird", "Amphibian", "Mammal", "Insect", "Background")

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


def load_reviews(review_path: Path) -> dict[str, dict[str, str]]:
    reviews: dict[str, dict[str, str]] = {}
    if not review_path.exists():
        return reviews
    with open(review_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = (row.get("clip_id") or "").strip()
            if cid:
                reviews[cid] = {k: (v or "").strip() for k, v in row.items()}
    return reviews


def save_review(
    clip_row: dict[str, str],
    reviewer_decision: str,
    category: str,
    final_label: str,
    reviewer_id: str,
    notes_redacted: str,
    review_path: Path,
) -> dict[str, str]:
    decision = reviewer_decision.strip()
    if decision not in VALID_DECISIONS:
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
