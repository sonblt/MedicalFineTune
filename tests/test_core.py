
import pytest
from fastapi.testclient import TestClient

from clinical_extraction.api import InferenceEngine, create_app
from clinical_extraction.schema import MedicationExtraction, grounding_errors, parse_extraction


def test_parse_and_grounding():
    raw = '{"medications":[{"name":"timolol","dose":null,"route":"OU","frequency":"qAM","evidence":"Timolol qAM OU"}]}'
    result = parse_extraction(raw)
    assert result.medications[0].name == "timolol"
    assert not grounding_errors("Timolol qAM OU", result)


def test_duplicate_keys_rejected():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        parse_extraction('{"medications":[],"medications":[]}')


def test_nonstandard_constants_rejected():
    with pytest.raises(ValueError, match="non-standard"):
        parse_extraction('{"medications":[{"name":"x","dose":NaN,"route":null,"frequency":null,"evidence":"x"}]}')


def test_extra_keys_rejected():
    with pytest.raises(ValueError):
        parse_extraction('{"medications":[],"reasoning":"secret"}')


def test_api_valid_and_not_ready():
    result = MedicationExtraction(medications=[])
    app = create_app(InferenceEngine(lambda _: result, model_id="test", adapter_id="adapter"))
    client = TestClient(app)
    assert client.get("/readyz").status_code == 200
    response = client.post("/v1/extract", json={"note": "No medication documented."})
    assert response.status_code == 200
    assert response.json()["result"] == {"medications": []}


def test_api_rejects_blank_note():
    app = create_app(InferenceEngine(lambda _: MedicationExtraction(medications=[])))
    assert TestClient(app).post("/v1/extract", json={"note": ""}).status_code == 422

