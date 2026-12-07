from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .schema import MedicationExtraction, grounding_errors


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    note: str = Field(min_length=1, max_length=4000)


@dataclass
class InferenceEngine:
    extractor: Callable[[str], MedicationExtraction]
    model_id: str = "rule-based-development-engine"
    adapter_id: str | None = None
    ready: bool = True

    def extract(self, note: str) -> MedicationExtraction:
        result = self.extractor(note)
        errors = grounding_errors(note, result)
        if errors:
            raise ValueError("model output failed grounding validation")
        return result


def create_app(engine: InferenceEngine | None = None) -> FastAPI:
    app = FastAPI(title="Clinical Medication Extraction", version="0.1.0")
    state = {"engine": engine, "requests": 0, "successes": 0, "errors": 0}

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if not state["engine"] or not state["engine"].ready:
            raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE"})
        return {"status": "ready"}

    @app.get("/v1/model")
    def model_info():
        current = state["engine"]
        return {
            "model_id": current.model_id if current else None,
            "adapter_id": current.adapter_id if current else None,
            "task_profile": "medication_attributes_v1",
            "schema_version": "1.0",
        }

    @app.get("/metrics")
    def metrics():
        return dict(state)

    @app.post("/v1/extract")
    def extract(request: ExtractRequest):
        request_id = str(uuid.uuid4())
        state["requests"] += 1
        if not state["engine"] or not state["engine"].ready:
            state["errors"] += 1
            raise HTTPException(status_code=503, detail={"code": "MODEL_UNAVAILABLE", "request_id": request_id})
        start = time.perf_counter()
        try:
            result = state["engine"].extract(request.note)
        except ValueError as exc:
            state["errors"] += 1
            raise HTTPException(status_code=502, detail={"code": "INVALID_MODEL_OUTPUT", "message": str(exc), "request_id": request_id}) from exc
        state["successes"] += 1
        return {
            "result": result.model_dump(mode="json"),
            "metadata": {
                "request_id": request_id,
                "model_id": state["engine"].model_id,
                "adapter_id": state["engine"].adapter_id,
                "schema_version": "1.0",
                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
            },
        }

    return app

