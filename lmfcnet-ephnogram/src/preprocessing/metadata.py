"""Real-metadata-driven labeling for EPHNOGRAM, replacing filename heuristics.

EPHNOGRAM ships ``ECGPCGSpreadsheet.csv`` with a ``Recording Scenario``
column describing what the subject was doing during each recording (e.g.
``"Rest: sitting on armchair"``, ``"Exercise: Bruce protocol treadmill
stress test"``). This module turns that into:

- a **binary** label: Rest (0) vs. Exercise (1)
- a **4-class** label: rest / walk / bike / treadmill_bruce

and flags records whose notes indicate serious signal problems
(disconnected leads, etc.) so they can be excluded before windowing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_MULTICLASS_NAMES = ["rest", "walk", "bike", "treadmill_bruce"]

# Note substrings strong enough on their own to exclude a whole record.
_HARD_BAD_NOTE_KEYWORDS = ("disconnected", "very noisy")


@dataclass
class RecordLabel:
    record: str
    subject_id: str
    scenario: str
    label_binary: int
    label_multiclass: int
    usable: bool


def _scenario_to_binary(scenario: str) -> int:
    """Map a free-text scenario string to Rest(0)/Exercise(1)."""
    s = scenario.strip().lower()
    return 0 if s.startswith("rest") else 1


def _scenario_to_multiclass(scenario: str) -> int:
    """Map a free-text scenario string to one of the 4 activity classes."""
    s = scenario.strip().lower()
    if s.startswith("rest"):
        return _MULTICLASS_NAMES.index("rest")
    if "bruce" in s or "treadmill" in s:
        return _MULTICLASS_NAMES.index("treadmill_bruce")
    if "bicycle" in s or "pedaling" in s:
        return _MULTICLASS_NAMES.index("bike")
    if "walk" in s:
        return _MULTICLASS_NAMES.index("walk")
    logger.warning("Unrecognized scenario '%s'; defaulting to 'walk' class.", scenario)
    return _MULTICLASS_NAMES.index("walk")


def _notes_indicate_bad_signal(row: pd.Series) -> bool:
    """Check ECG/PCG note fields for hard-exclusion keywords."""
    note_cols = ["ECG Notes", "PCG Notes", "PCG2 Notes", "AUX1 Notes", "AUX2 Notes"]
    for col in note_cols:
        val = str(row.get(col, "") or "").lower()
        if any(kw in val for kw in _HARD_BAD_NOTE_KEYWORDS):
            return True
    return False


def load_record_labels(metadata_csv: str | Path) -> dict[str, RecordLabel]:
    """Parse the EPHNOGRAM metadata CSV into a per-record label lookup.

    Args:
        metadata_csv: Path to ``ECGPCGSpreadsheet.csv``.

    Returns:
        Dict mapping record name (e.g. ``"ECGPCG0035"``) to a
        :class:`RecordLabel`.

    Raises:
        FileNotFoundError: If the metadata CSV does not exist.
    """
    path = Path(metadata_csv)
    if not path.exists():
        raise FileNotFoundError(
            f"EPHNOGRAM metadata CSV not found at {path}. Download it from "
            "https://physionet.org/files/ephnogram/1.0.0/ECGPCGSpreadsheet.csv "
            "and place it there (a copy is already bundled with this project)."
        )
    df = pd.read_csv(path)
    df = df.dropna(subset=["Record Name", "Recording Scenario"])

    labels: dict[str, RecordLabel] = {}
    for _, row in df.iterrows():
        record = str(row["Record Name"]).strip()
        scenario = str(row["Recording Scenario"]).strip()
        usable = not _notes_indicate_bad_signal(row)
        labels[record] = RecordLabel(
            record=record,
            subject_id=str(row.get("Subject ID", "")).strip(),
            scenario=scenario,
            label_binary=_scenario_to_binary(scenario),
            label_multiclass=_scenario_to_multiclass(scenario),
            usable=usable,
        )

    n_bad = sum(not r.usable for r in labels.values())
    n_pos = sum(r.label_binary for r in labels.values())
    logger.info(
        "Loaded metadata for %d records (%d flagged unusable by notes); binary class balance: %d exercise / %d rest",
        len(labels), n_bad, n_pos, len(labels) - n_pos,
    )
    return labels


def get_label(
    record_labels: dict[str, RecordLabel], record_name: str, mode: str = "binary"
) -> tuple[int, bool]:
    """Look up a record's label and usability flag.

    Args:
        record_labels: Output of :func:`load_record_labels`.
        record_name: WFDB record base name (e.g. ``"ECGPCG0035"``).
        mode: ``"binary"`` (Rest/Exercise) or ``"multiclass"`` (4-way activity).

    Returns:
        Tuple ``(label, usable)``. If the record is missing from the
        metadata entirely, returns ``(0, False)`` so it gets skipped.
    """
    entry = record_labels.get(record_name)
    if entry is None:
        logger.warning("No metadata found for %s; marking unusable.", record_name)
        return 0, False
    label = entry.label_binary if mode == "binary" else entry.label_multiclass
    return label, entry.usable


def num_classes_for_mode(mode: str) -> int:
    """Return the number of classes implied by a label mode."""
    return 2 if mode == "binary" else len(_MULTICLASS_NAMES)


def class_names_for_mode(mode: str) -> list[str]:
    """Return human-readable class names for a label mode."""
    return ["rest", "exercise"] if mode == "binary" else list(_MULTICLASS_NAMES)
