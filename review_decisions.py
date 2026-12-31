# Verified on SIM-001 to SIM-006
"""TS3427: Label decision controls, provenance tracking, and redacted CSV saver."""

import csv
import re
from datetime import datetime, timezone

PROHIBITED_LOCATION_RE = re.compile(
    r"(\d{1,2}\.\d{3,}\s*,\s*\d{1,2}\.\d{3,}|[A-Za-z]:\\|/Users/|/home/)",
    re.IGNORECASE,
)

CSV_FIELDS = [
    "clip_id",
    "reference_label",
    "reference_status",
    "original_ai_label",
    "ai_confidence",
    "reviewer_decision",
    "final_label",
    "provenance_source",
    "zone",
    "reviewed_at_utc",
]


def confirm_label(record: dict) -> dict:
    """Confirm control: agrees with the AI label and preserves provenance."""
    record["reviewer_decision"] = "Confirmed"
    record["final_label"] = record["original_ai_label"]
    record["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return record


def correct_label(record: dict, corrected_species: str) -> dict:
    """Correct/Rectify control: updates final_label while preserving original_ai_label."""
    if PROHIBITED_LOCATION_RE.search(corrected_species):
        raise ValueError("Confidential location or raw file path blocked.")
    record["reviewer_decision"] = "Rectified"
    record["final_label"] = corrected_species.strip()
    record["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return record


def mark_unsure(record: dict) -> dict:
    """Unsure control: flags clip for research follow-up with blank final_label."""
    record["reviewer_decision"] = "Unsure"
    record["final_label"] = ""
    record["reviewed_at_utc"] = datetime.now(timezone.utc).isoformat()
    return record


def save_redacted_review_csv(records: list[dict], out_path: str) -> None:
    """Save review records with clip_id, reference_label, decision, and provenance (zero GPS/paths)."""
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            safe_row = {
                "clip_id": r["clip_id"],
                "reference_label": r.get("reference_label", ""),
                "reference_status": r.get("reference_status", "Unavailable"),
                "original_ai_label": r["original_ai_label"],
                "ai_confidence": r["ai_confidence"],
                "reviewer_decision": r["reviewer_decision"],
                "final_label": r.get("final_label", ""),
                "provenance_source": r.get("provenance_source", "Permitted_Synthetic"),
                "zone": "REDACTED_ZONE",
                "reviewed_at_utc": r.get("reviewed_at_utc", ""),
            }
            for val in safe_row.values():
                if PROHIBITED_LOCATION_RE.search(str(val)):
                    raise ValueError("Blocked sensitive location or path in export.")
            writer.writerow(safe_row)
