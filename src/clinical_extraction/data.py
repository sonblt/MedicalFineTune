"""Conservative adapter for the public Glaucoma Medication Dataset."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .schema import Medication, MedicationExtraction

MASKED_ID_RE = re.compile(r'("id"\s*:\s*)\*+(\s*,)')


@dataclass(frozen=True)
class SourceRow:
    line_number: int
    text: str
    labels: tuple[tuple[int, int, str], ...]
    note_id: str


@dataclass(frozen=True)
class PreparedRecord:
    record_id: str
    group_id: str
    text: str
    gold: MedicationExtraction
    source: str = "glaucoma"


def _norm_text(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()


def _parse_jsonl(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    invalid = 0
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        safe = MASKED_ID_RE.sub(r"\1null\2", line, count=1)
        try:
            rows.append(json.loads(safe))
        except json.JSONDecodeError:
            invalid += 1
    return rows, invalid


def inspect_glaucoma(root: str | Path) -> dict:
    root = Path(root)
    notes = sorted((root / "Deidentified_Notes").glob("*.txt"))
    annotation_path = root / "Annotations" / "Combined_annotations.jsonl"
    rows, invalid = _parse_jsonl(annotation_path)
    note_texts = {path.stem: path.read_text(errors="replace") for path in notes}
    normalized_notes = {key: _norm_text(value) for key, value in note_texts.items()}
    histogram: dict[str, int] = {"unique": 0, "ambiguous": 0, "unmatched": 0}
    matched_notes: set[str] = set()
    labeled_rows = 0
    supported_rows = 0
    label_counts: dict[str, int] = {}
    for row in rows:
        text = str(row.get("text") or "")
        if row.get("labels"):
            labeled_rows += 1
        hits = [key for key, value in normalized_notes.items() if text and _norm_text(text) in value]
        if len(hits) == 1:
            histogram["unique"] += 1
            matched_notes.add(hits[0])
            supported_rows += bool(row.get("labels"))
        elif hits:
            histogram["ambiguous"] += 1
        else:
            histogram["unmatched"] += 1
        for label in row.get("labels") or []:
            if len(label) == 3:
                label_counts[str(label[2])] = label_counts.get(str(label[2]), 0) + 1
    return {
        "source": "glaucoma",
        "note_files": len(notes),
        "annotation_lines": sum(1 for _ in annotation_path.open(errors="replace")),
        "parsed_annotation_rows": len(rows),
        "invalid_annotation_rows": invalid,
        "matched_note_groups": len(matched_notes),
        "labeled_rows": labeled_rows,
        "unique_matched_labeled_rows": int(supported_rows),
        "match_histogram": histogram,
        "label_counts": dict(sorted(label_counts.items())),
        "annotation_sha256": hashlib.sha256(annotation_path.read_bytes()).hexdigest(),
    }


def _find_unique_note(text: str, normalized_notes: dict[str, str]) -> str | None:
    hits = [key for key, value in normalized_notes.items() if text and _norm_text(text) in value]
    return hits[0] if len(hits) == 1 else None


def _span_text(text: str, span: list) -> str:
    start, end = int(span[0]), int(span[1])
    return text[start:end]


def _row_to_gold(row: dict) -> MedicationExtraction | None:
    text = str(row.get("text") or "")
    labels = [label for label in (row.get("labels") or []) if len(label) == 3]
    drug_spans = [label for label in labels if label[2] == "DRUG"]
    if len(drug_spans) > 1:
        # The public snapshot contains spans but no explicit attribute relation IDs.
        # Do not fabricate which attribute belongs to which drug.
        return None
    if not drug_spans:
        return MedicationExtraction(medications=[])
    drug = _span_text(text, drug_spans[0])
    attrs: dict[str, str] = {"dose": "", "route": "", "frequency": ""}
    for label in labels:
        kind = str(label[2])
        if kind in {"DOSAGE", "STRENGTH"} and not attrs["dose"]:
            attrs["dose"] = _span_text(text, label)
        elif kind == "ROUTE" and not attrs["route"]:
            attrs["route"] = _span_text(text, label)
        elif kind == "FREQUENCY" and not attrs["frequency"]:
            attrs["frequency"] = _span_text(text, label)
    medication = Medication(
        name=drug,
        dose=attrs["dose"] or None,
        route=attrs["route"] or None,
        frequency=attrs["frequency"] or None,
        evidence=text,
    )
    return MedicationExtraction(medications=[medication])


def load_glaucoma_records(root: str | Path) -> tuple[list[PreparedRecord], dict]:
    root = Path(root)
    annotation_path = root / "Annotations" / "Combined_annotations.jsonl"
    rows, invalid = _parse_jsonl(annotation_path)
    note_paths = sorted((root / "Deidentified_Notes").glob("*.txt"))
    normalized_notes = {path.stem: _norm_text(path.read_text(errors="replace")) for path in note_paths}
    records: list[PreparedRecord] = []
    skipped = {"invalid_json": invalid, "unmatched_or_ambiguous": 0, "multi_drug_no_relation": 0}
    for line_number, row in enumerate(rows, 1):
        text = str(row.get("text") or "").strip()
        note_id = _find_unique_note(text, normalized_notes)
        if note_id is None:
            skipped["unmatched_or_ambiguous"] += 1
            continue
        labels = [label for label in (row.get("labels") or []) if len(label) == 3]
        if sum(label[2] == "DRUG" for label in labels) > 1:
            skipped["multi_drug_no_relation"] += 1
            continue
        gold = _row_to_gold(row)
        if gold is None:
            continue
        records.append(
            PreparedRecord(
                record_id=f"glaucoma-line-{line_number:05d}",
                group_id=note_id,
                text=text,
                gold=gold,
            )
        )
    records.sort(key=lambda record: record.record_id)
    return records, {"skipped": skipped, "usable_records": len(records), "usable_groups": len({r.group_id for r in records})}


def split_records(records: Iterable[PreparedRecord], seed: int = 42) -> dict[str, list[PreparedRecord]]:
    groups = sorted({record.group_id for record in records})
    # Stable hash split avoids a dependency on Python's randomized hash seed.
    ranked = sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode()).hexdigest())
    n = len(ranked)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)
    assignment = {
        group: "train" if i < train_end else "validation" if i < valid_end else "test"
        for i, group in enumerate(ranked)
    }
    result = {"train": [], "validation": [], "test": []}
    for record in records:
        result[assignment[record.group_id]].append(record)
    return result


def write_splits(records: list[PreparedRecord], output_dir: str | Path, seed: int = 42) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    splits = split_records(records, seed=seed)
    counts = {}
    for split, rows in splits.items():
        path = output / f"glaucoma_{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in rows:
                handle.write(
                    json.dumps(
                        {
                            "record_id": record.record_id,
                            "group_id": record.group_id,
                            "source": record.source,
                            "text": record.text,
                            "gold": record.gold.model_dump(mode="json"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        counts[split] = {"records": len(rows), "groups": len({r.group_id for r in rows})}
    return counts


def read_split(path: str | Path) -> list[PreparedRecord]:
    result: list[PreparedRecord] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result.append(
            PreparedRecord(
                record_id=row["record_id"],
                group_id=row["group_id"],
                text=row["text"],
                gold=MedicationExtraction.model_validate(row["gold"]),
                source=row.get("source", "glaucoma"),
            )
        )
    return result

