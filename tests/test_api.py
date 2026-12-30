"""API contract: Pydantic request bodies, TicketOut filtering, 422s and model routes."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

OUT_KEYS = {"id", "title", "description", "priority", "status", "assignee", "created_at"}
VALID = {
    "title": "Checkout button unresponsive",
    "description": "On Safari 18 the Pay now button does nothing after the address step.",
    "priority": "High",
    "assignee": "ana",
}
JSON_HEADERS = {"Content-Type": "application/json"}


def _locations(response) -> set[tuple]:
    body = response.json()
    assert "detail" in body
    return {tuple(item["loc"]) for item in body["detail"]}


def _detail_for(response, location: tuple) -> dict:
    for item in response.json()["detail"]:
        if tuple(item["loc"]) == location:
            return item
    raise AssertionError(f"no error at {location}: {response.json()['detail']}")


# --------------------------------------------------------------------------- #
# Health and read endpoints
# --------------------------------------------------------------------------- #
def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "day17-transformers-attention-lab"}


def test_list_all_tickets_returns_only_ticketout_fields(api_client):
    response = api_client.get("/tickets")
    assert response.status_code == 200
    body = response.json()
    assert len(body) == 7
    assert [t["id"] for t in body] == [101, 102, 103, 104, 105, 106, 107]
    for ticket in body:
        assert set(ticket) == OUT_KEYS
        assert "internal_notes" not in ticket


def test_filter_by_priority_and_status_and_limit(api_client):
    high = api_client.get("/tickets?priority=High").json()
    assert {t["priority"] for t in high} == {"High"}
    assert [t["id"] for t in high] == [101, 104, 107]

    open_tickets = api_client.get("/tickets?status=open").json()
    assert {t["status"] for t in open_tickets} == {"open"}
    assert [t["id"] for t in open_tickets] == [101, 103, 104, 106]

    both = api_client.get("/tickets?priority=High&status=open").json()
    assert [t["id"] for t in both] == [101, 104]

    limited = api_client.get("/tickets?limit=2").json()
    assert [t["id"] for t in limited] == [101, 102]
    assert len(api_client.get("/tickets?priority=High&limit=2").json()) == 2
    assert api_client.get("/tickets?status=closed&limit=50").json()[0]["id"] == 105


@pytest.mark.parametrize("query,location", [
    ("priority=Urgent", ("query", "priority")),
    ("priority=high", ("query", "priority")),
    ("status=pending", ("query", "status")),
    ("status=Open", ("query", "status")),
    ("limit=0", ("query", "limit")),
    ("limit=51", ("query", "limit")),
    ("limit=-1", ("query", "limit")),
    ("limit=many", ("query", "limit")),
])
def test_invalid_ticket_query_parameters_return_422(api_client, query, location):
    response = api_client.get(f"/tickets?{query}")
    assert response.status_code == 422
    assert _locations(response) == {location}


def test_get_ticket_by_path_omits_internal_notes(api_client):
    response = api_client.get("/tickets/101")
    assert response.status_code == 200
    body = response.json()
    assert set(body) == OUT_KEYS
    assert body["id"] == 101 and body["priority"] == "High"
    assert body["created_at"].startswith("2026-12-20T09:00:00")


def test_unknown_ticket_returns_404(api_client):
    response = api_client.get("/tickets/9999")
    assert response.status_code == 404
    assert response.json()["detail"] == "ticket 9999 not found"


@pytest.mark.parametrize("bad", ["abc", "0", "-4", "1.5"])
def test_invalid_ticket_path_parameter_returns_422(api_client, bad):
    response = api_client.get(f"/tickets/{bad}")
    assert response.status_code == 422
    assert ("path", "ticket_id") in _locations(response)


# --------------------------------------------------------------------------- #
# POST /tickets - the Day 17 request body
# --------------------------------------------------------------------------- #
def test_create_ticket_returns_201_location_and_filtered_ticketout(api_client):
    response = api_client.post("/tickets", json=VALID)
    assert response.status_code == 201
    body = response.json()
    assert body["id"] == 108
    assert body["title"] == VALID["title"]
    assert body["description"] == VALID["description"]
    assert body["priority"] == "High"
    assert body["status"] == "open"
    assert body["assignee"] == "ana"
    assert set(body) == OUT_KEYS
    assert "internal_notes" not in body
    assert response.headers["location"] == "/tickets/108"
    created = datetime.fromisoformat(body["created_at"])
    assert created.tzinfo is not None
    assert created.year >= 2026

    fetched = api_client.get("/tickets/108")
    assert fetched.status_code == 200 and fetched.json() == body
    assert api_client.get("/tickets/9999").status_code == 404


def test_create_ticket_with_only_required_fields_defaults_assignee_to_none(api_client):
    payload = {"title": "Printer offline", "description": "Floor 2 printer is unreachable.", "priority": "Low"}
    response = api_client.post("/tickets", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert body["assignee"] is None and body["status"] == "open" and body["id"] == 108


def test_create_ticket_strips_surrounding_whitespace_from_text_fields(api_client):
    payload = {
        "title": "  New title  ",
        "description": "  Line one.\nLine two.  ",
        "priority": "Medium",
        "assignee": "  bo  ",
    }
    body = api_client.post("/tickets", json=payload).json()
    assert body["title"] == "New title"
    assert body["description"] == "Line one.\nLine two."
    assert body["assignee"] == "bo"


def test_whitespace_only_assignee_is_normalised_to_none(api_client):
    payload = dict(VALID, assignee="   ")
    response = api_client.post("/tickets", json=payload)
    assert response.status_code == 201 and response.json()["assignee"] is None


def test_created_tickets_persist_and_get_incrementing_ids(api_client):
    first = api_client.post("/tickets", json=VALID).json()
    second = api_client.post("/tickets", json=dict(VALID, priority="Low", title="Second")).json()
    assert (first["id"], second["id"]) == (108, 109)
    all_tickets = api_client.get("/tickets?limit=50").json()
    assert [t["id"] for t in all_tickets][-2:] == [108, 109]
    assert len(all_tickets) == 9


def test_response_model_strips_internal_notes_that_are_actually_stored(api_client):
    from attn_lab.api import _tickets

    internal = _tickets[101]["internal_notes"]
    assert isinstance(internal, str) and internal
    response = api_client.get("/tickets/101")
    assert "internal_notes" not in response.json()
    assert internal not in response.text

    created = api_client.post("/tickets", json=VALID).json()
    assert _tickets[created["id"]]["internal_notes"] == "created via POST /tickets; not for clients"
    assert "internal_notes" not in created


def test_ticket_schemas_are_distinct_and_direction_specific(api_client):
    from attn_lab.api import TicketIn, TicketOut

    spec = api_client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    tin, tout = schemas["TicketIn"], schemas["TicketOut"]

    assert set(tin["properties"]) == {"title", "description", "priority", "assignee"}
    assert set(tin["required"]) == {"title", "description", "priority"}
    assert tin["additionalProperties"] is False
    assert {"id", "status", "created_at"}.isdisjoint(tin["properties"])

    assert set(tout["properties"]) == OUT_KEYS
    assert set(tout["required"]) == OUT_KEYS
    assert "internal_notes" not in tout["properties"]

    assert set(TicketIn.model_fields) == {"title", "description", "priority", "assignee"}
    assert set(TicketOut.model_fields) == OUT_KEYS
    assert "internal_notes" not in TicketOut.model_fields

    operation = spec["paths"]["/tickets"]["post"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"] == "#/components/schemas/TicketIn"
    assert operation["responses"]["201"]["content"]["application/json"]["schema"]["$ref"] == "#/components/schemas/TicketOut"
    assert "422" in operation["responses"]


def test_request_schema_rejects_extra_fields_and_server_managed_fields_at_model_level():
    from attn_lab.api import TicketIn

    parsed = TicketIn(**VALID)
    assert parsed.priority.value == "High"
    with pytest.raises(ValidationError):
        TicketIn(**VALID, status="closed")
    with pytest.raises(ValidationError):
        TicketIn(**VALID, id=5)
    with pytest.raises(ValidationError):
        TicketIn(**VALID, internal_notes="mine")


@pytest.mark.parametrize("field", ["title", "description", "priority"])
def test_missing_required_body_field_returns_422(api_client, field):
    payload = dict(VALID)
    payload.pop(field)
    response = api_client.post("/tickets", json=payload)
    assert response.status_code == 422
    detail = _detail_for(response, ("body", field))
    assert detail["type"] == "missing"
    assert "required" in detail["msg"].lower()


@pytest.mark.parametrize("priority", ["Urgent", "high", "", 1, None, ["High"]])
def test_invalid_priority_returns_422_naming_the_field(api_client, priority):
    response = api_client.post("/tickets", json=dict(VALID, priority=priority))
    assert response.status_code == 422
    detail = _detail_for(response, ("body", "priority"))
    assert detail["type"] == "enum"
    assert detail["input"] == priority
    assert "Low" in detail["msg"] and "Medium" in detail["msg"] and "High" in detail["msg"]


@pytest.mark.parametrize("description", ["", " ", "   ", "\n\t ", "\u00a0"])
def test_empty_or_whitespace_description_returns_422_with_a_clear_message(api_client, description):
    response = api_client.post("/tickets", json=dict(VALID, description=description))
    assert response.status_code == 422
    detail = _detail_for(response, ("body", "description"))
    assert detail["type"] == "value_error"
    assert "empty or whitespace" in detail["msg"]
    assert detail["input"] == description


@pytest.mark.parametrize("title", ["", "   ", "\n\t"])
def test_empty_or_whitespace_title_returns_422(api_client, title):
    response = api_client.post("/tickets", json=dict(VALID, title=title))
    assert response.status_code == 422
    assert ("body", "title") in _locations(response)
    assert "empty or whitespace" in _detail_for(response, ("body", "title"))["msg"]


@pytest.mark.parametrize("field,bad_value", [
    ("title", 42), ("title", None), ("title", ["x"]),
    ("description", 42), ("description", None), ("description", {"text": "x"}),
    ("assignee", 42), ("assignee", ["ana"]),
])
def test_wrong_field_types_return_422(api_client, field, bad_value):
    response = api_client.post("/tickets", json=dict(VALID, **{field: bad_value}))
    assert response.status_code == 422
    assert ("body", field) in _locations(response)


@pytest.mark.parametrize("field,value,error_type", [
    ("title", "x" * 121, "string_too_long"),
    ("description", "x" * 2001, "string_too_long"),
    ("assignee", "a" * 61, "string_too_long"),
])
def test_length_upper_bounds_return_422(api_client, field, value, error_type):
    response = api_client.post("/tickets", json=dict(VALID, **{field: value}))
    assert response.status_code == 422
    detail = _detail_for(response, ("body", field))
    assert detail["type"] == error_type
    assert detail["ctx"]["max_length"] in {60, 120, 2000}


def test_length_upper_bounds_are_inclusive_and_accepted(api_client):
    payload = {"title": "t" * 120, "description": "d" * 2000, "priority": "Low", "assignee": "a" * 60}
    response = api_client.post("/tickets", json=payload)
    assert response.status_code == 201
    body = response.json()
    assert len(body["title"]) == 120 and len(body["description"]) == 2000 and len(body["assignee"]) == 60


@pytest.mark.parametrize("extra_field,value", [
    ("id", 500), ("status", "closed"), ("created_at", "2020-01-01T00:00:00Z"),
    ("internal_notes", "hacked"), ("priority_score", 10),
])
def test_client_cannot_supply_server_managed_or_unknown_fields(api_client, extra_field, value):
    response = api_client.post("/tickets", json=dict(VALID, **{extra_field: value}))
    assert response.status_code == 422
    detail = _detail_for(response, ("body", extra_field))
    assert detail["type"] == "extra_forbidden"
    assert "Extra inputs" in detail["msg"]


def test_validation_happens_before_the_handler_so_rejected_requests_do_not_create_tickets(api_client):
    before = len(api_client.get("/tickets?limit=50").json())
    api_client.post("/tickets", json=dict(VALID, priority="Urgent"))
    api_client.post("/tickets", json=dict(VALID, description="  "))
    api_client.post("/tickets", json=dict(VALID, id=999))
    after = len(api_client.get("/tickets?limit=50").json())
    assert before == after == 7
    assert api_client.post("/tickets", json=VALID).json()["id"] == 108


def test_missing_malformed_or_non_object_body_returns_422(api_client):
    no_body = api_client.post("/tickets")
    assert no_body.status_code == 422
    assert ("body",) in _locations(no_body)

    malformed = api_client.post("/tickets", content="{not json", headers=JSON_HEADERS)
    assert malformed.status_code == 422
    assert malformed.json()["detail"]

    wrong_shape = api_client.post("/tickets", json=["not", "an", "object"])
    assert wrong_shape.status_code == 422
    assert wrong_shape.json()["detail"]


def test_422_detail_is_machine_readable(api_client):
    response = api_client.post("/tickets", json=dict(VALID, description=""))
    item = response.json()["detail"][0]
    assert item["loc"] == ["body", "description"]
    assert item["type"] == "value_error"
    assert item["msg"]
    assert item["input"] == ""
    assert "url" not in item  # FastAPI v0.110+ style body; loc/type/msg are stable


# --------------------------------------------------------------------------- #
# Model endpoints
# --------------------------------------------------------------------------- #
def test_model_info_reports_unavailable_without_an_artifact(api_client, monkeypatch, tmp_path):
    import attn_lab.api as api

    monkeypatch.setattr(api, "ARTIFACT", tmp_path / "missing.npz")
    monkeypatch.delenv("ATTN_LAB_MODEL_PATH", raising=False)
    response = api_client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False and "run scripts/run_experiment.py" in body["hint"]


def test_generate_returns_503_without_an_artifact(api_client, monkeypatch, tmp_path):
    import attn_lab.api as api

    monkeypatch.setattr(api, "ARTIFACT", tmp_path / "missing.npz")
    monkeypatch.delenv("ATTN_LAB_MODEL_PATH", raising=False)
    response = api_client.post("/generate", json={"prompt": "ab"})
    assert response.status_code == 503
    assert "no trained model artifact" in response.json()["detail"]


def test_model_info_after_injection(api_model_client):
    response = api_model_client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["source"] == "injected"
    assert body["config"]["vocab_size"] == 3
    assert body["config"]["causal"] is True
    assert body["vocabulary"] == ["a", "b", "c"]
    assert body["param_count"] > 0
    assert body["weight_shapes"]["tok_emb"] == [3, 8]
    assert body["weight_shapes"]["blocks.0.attn.Wq"] == [8, 8]
    assert body["training"]["val_perplexity"] == 1.01


def test_set_model_requires_a_vocabulary_when_tokenizer_is_missing():
    from attn_lab.api import set_model

    with pytest.raises(ValueError, match="itos"):
        set_model(object(), {})


def test_generate_returns_a_continuation(api_model_client):
    response = api_model_client.post(
        "/generate",
        json={"prompt": "ab", "max_new_tokens": 5, "seed": 0, "top_k": 2, "temperature": 0.8},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prompt"] == "ab"
    assert body["text"].startswith("ab")
    assert len(body["completion"]) == 5
    assert body["text"] == body["prompt"] + body["completion"]
    assert body["seed"] == 0 and body["temperature"] == 0.8 and body["top_k"] == 2
    assert body["model_source"] == "injected"


def test_generate_is_reproducible_for_a_seed(api_model_client):
    payload = {"prompt": "ab", "max_new_tokens": 8, "seed": 4, "temperature": 1.0, "top_k": 2}
    first = api_model_client.post("/generate", json=payload).json()
    second = api_model_client.post("/generate", json=payload).json()
    assert first["text"] == second["text"]


def test_generate_greedy_follows_the_learned_periodic_pattern(api_model_client):
    response = api_model_client.post(
        "/generate",
        json={"prompt": "a", "max_new_tokens": 8, "temperature": 0.0, "top_k": None, "seed": 0},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "abcabcabc"


def test_generate_rejects_unknown_prompt_characters(api_model_client):
    response = api_model_client.post("/generate", json={"prompt": "az"})
    assert response.status_code == 422
    assert "vocabulary" in response.json()["detail"].lower()


def test_generate_rejects_top_k_larger_than_vocabulary(api_model_client):
    response = api_model_client.post("/generate", json={"prompt": "ab", "top_k": 10})
    assert response.status_code == 422
    assert "vocab_size" in response.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "ab", "max_new_tokens": 0},
        {"prompt": "ab", "max_new_tokens": 201},
        {"prompt": "ab", "max_new_tokens": 1.5},
        {"prompt": "ab", "temperature": -0.1},
        {"prompt": "ab", "temperature": 2.1},
        {"prompt": "ab", "top_k": 0},
        {"prompt": "ab", "top_k": 65},
        {"prompt": "ab", "seed": -1},
        {"prompt": "ab", "extra": "nope"},
    ],
)
def test_generate_validates_request_bodies(api_model_client, payload):
    response = api_model_client.post("/generate", json=payload)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_generate_requires_a_json_body(api_model_client):
    response = api_model_client.post("/generate")
    assert response.status_code == 422
    assert ("body",) in _locations(response)


def test_generate_schema_in_openapi(api_model_client):
    spec = api_model_client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert schemas["GenerateRequest"]["additionalProperties"] is False
    assert set(schemas["GenerateRequest"]["required"]) == {"prompt"}
    response_schema = spec["paths"]["/generate"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert response_schema["$ref"] == "#/components/schemas/GenerateResponse"
    assert {"prompt", "completion", "text", "model_source"} <= set(schemas["GenerateResponse"]["properties"])
