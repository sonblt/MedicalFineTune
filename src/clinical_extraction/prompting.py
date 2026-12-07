from __future__ import annotations

import json
from pathlib import Path

from .schema import deterministic_json


def load_system_prompt(path: str | Path = "prompts/extraction_v1.txt") -> str:
    return Path(path).read_text(encoding="utf-8").strip()


def messages_for_note(note: str, system_prompt: str, demonstrations: list[dict] | None = None) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for example in demonstrations or []:
        messages.append({"role": "user", "content": json.dumps({"clinical_note": example["text"]})})
        messages.append({"role": "assistant", "content": deterministic_json(example["gold"])})
    messages.append({"role": "user", "content": json.dumps({"clinical_note": note}, ensure_ascii=False)})
    return messages


def completion_for_gold(gold) -> str:
    return deterministic_json(gold)

