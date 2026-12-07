"""Strict output schema, duplicate-safe parsing, and runtime grounding checks."""

from __future__ import annotations

import json
import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Medication(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(min_length=1, max_length=200)
    dose: str | None = Field(default=None, max_length=100)
    route: str | None = Field(default=None, max_length=100)
    frequency: str | None = Field(default=None, max_length=100)
    evidence: str = Field(min_length=1, max_length=2000)

    @field_validator("name", "evidence")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("dose", "route", "frequency")
    @classmethod
    def null_or_non_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("must be null or non-blank")
        return value


class MedicationExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    medications: list[Medication] = Field(default_factory=list, max_length=50)


class DuplicateKeyError(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def parse_extraction(raw: str | bytes) -> MedicationExtraction:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="strict")
    if not isinstance(raw, str):
        raise TypeError("model output must be text")
    if "```" in raw:
        raise ValueError("Markdown fences are not valid output")
    value = json.loads(
        raw,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
    )
    if not isinstance(value, dict):
        raise TypeError("top-level JSON value must be an object")
    return MedicationExtraction.model_validate(value)


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _contains(haystack: str, needle: str) -> bool:
    return normalize(needle) in normalize(haystack)


def grounding_errors(note: str, result: MedicationExtraction) -> list[str]:
    errors: list[str] = []
    seen: set[tuple[str, str | None, str | None, str | None]] = set()
    for index, medication in enumerate(result.medications):
        key = (
            normalize(medication.name),
            normalize(medication.dose) if medication.dose else None,
            normalize(medication.route) if medication.route else None,
            normalize(medication.frequency) if medication.frequency else None,
        )
        if key in seen:
            errors.append(f"medications[{index}] duplicates a normalized fact")
        seen.add(key)
        if medication.evidence not in note:
            errors.append(f"medications[{index}].evidence is not a literal note substring")
        for field in ("name", "dose", "route", "frequency"):
            value = getattr(medication, field)
            if value and not _contains(medication.evidence, value):
                errors.append(f"medications[{index}].evidence does not contain {field}")
    return errors


def deterministic_json(value: BaseModel) -> str:
    return json.dumps(value.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))

