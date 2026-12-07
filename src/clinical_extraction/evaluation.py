from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from .schema import MedicationExtraction, grounding_errors, normalize, parse_extraction


@dataclass
class Prediction:
    record_id: str
    raw_text: str
    parsed: MedicationExtraction | None
    schema_error: str | None
    grounding_errors: list[str]
    finish_reason: str = "stop"


def _item_key(item) -> tuple:
    return (
        normalize(item.name),
        normalize(item.dose) if item.dose else None,
        normalize(item.route) if item.route else None,
        normalize(item.frequency) if item.frequency else None,
    )


def _prf(gold_values: set[tuple], predicted_values: set[tuple]) -> dict:
    tp = len(gold_values & predicted_values)
    fp = len(predicted_values - gold_values)
    fn = len(gold_values - predicted_values)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"support": len(gold_values), "precision": precision, "recall": recall, "f1": f1}


def _evaluate_core(records, predictions: list[Prediction]) -> dict:
    predictions = list(predictions)
    gold_by_id = {record.record_id: record.gold for record in records}
    tp = fp = fn = 0
    exact = 0
    valid = 0
    grounded = 0
    empty_gold = 0
    empty_fp = 0
    for prediction in predictions:
        gold = gold_by_id[prediction.record_id]
        gold_set = {_item_key(item) for item in gold.medications}
        if not gold_set:
            empty_gold += 1
        if prediction.parsed is None:
            pred_set = set()
        else:
            valid += 1
            pred_set = {_item_key(item) for item in prediction.parsed.medications}
            if not prediction.grounding_errors:
                grounded += 1
            if not gold_set and pred_set:
                empty_fp += 1
        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
        if prediction.parsed is not None and not prediction.grounding_errors and pred_set == gold_set:
            exact += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    result = {
        "records": len(predictions),
        "support": tp + fn,
        "json_schema_validity": valid / len(predictions) if predictions else None,
        "grounding_validity": grounded / valid if valid else None,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "record_exact_match": exact / len(predictions) if predictions else None,
        "empty_gold_records": empty_gold,
        "empty_gold_false_positive_rate": empty_fp / empty_gold if empty_gold else None,
        "invalid_output_records": len(predictions) - valid,
    }
    field_metrics = {}
    for field in ("name", "dose", "route", "frequency"):
        gold_values = set()
        predicted_values = set()
        for record in records:
            for item in record.gold.medications:
                value = getattr(item, field)
                if value:
                    gold_values.add((record.record_id, normalize(value)))
        for prediction in predictions:
            if prediction.parsed is None:
                continue
            for item in prediction.parsed.medications:
                value = getattr(item, field)
                if value:
                    predicted_values.add((prediction.record_id, normalize(value)))
        field_metrics[field] = _prf(gold_values, predicted_values)
    result["field_metrics"] = field_metrics
    return result


def evaluate_predictions(records, predictions: Iterable[Prediction]) -> dict:
    predictions = list(predictions)
    result = _evaluate_core(records, predictions)
    by_source = {}
    for source in sorted({record.source for record in records}):
        source_records = [record for record in records if record.source == source]
        source_ids = {record.record_id for record in source_records}
        source_predictions = [prediction for prediction in predictions if prediction.record_id in source_ids]
        by_source[source] = _evaluate_core(source_records, source_predictions)
    result["by_source"] = by_source
    return result


def parse_prediction(record_id: str, note: str, raw_text: str) -> Prediction:
    try:
        parsed = parse_extraction(raw_text)
    except Exception as exc:  # noqa: BLE001 - malformed generations are evaluation outcomes.
        return Prediction(record_id, raw_text, None, str(exc), [])
    return Prediction(record_id, raw_text, parsed, None, grounding_errors(note, parsed))


def rule_based_extract(note: str, medication_vocabulary: Iterable[str]) -> MedicationExtraction:
    medications = []
    seen = set()
    for name in sorted(set(medication_vocabulary), key=len, reverse=True):
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", note, flags=re.IGNORECASE)
        if not match:
            continue
        normalized = normalize(name)
        if normalized in seen:
            continue
        seen.add(normalized)
        evidence = note[max(0, match.start() - 80) : min(len(note), match.end() + 100)].strip()
        medications.append({"name": match.group(0), "dose": None, "route": None, "frequency": None, "evidence": evidence})
    return MedicationExtraction.model_validate({"medications": medications})


def predictions_from_function(records, function: Callable[[str], MedicationExtraction]) -> list[Prediction]:
    result = []
    for record in records:
        parsed = function(record.text)
        result.append(Prediction(record.record_id, json.dumps(parsed.model_dump()), parsed, None, grounding_errors(record.text, parsed)))
    return result

