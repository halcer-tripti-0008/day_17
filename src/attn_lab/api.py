"""FastAPI track, part 3/16: Pydantic request and response models.

The day's API addition is ``POST /tickets``::

    TicketIn   -> validates the request body (priority enum, non-empty description, bounds)
    TicketOut  -> controls exactly what is returned (no internal fields)

``response_model=TicketOut`` is not decoration.  It filters the stored record,
which contains ``internal_notes`` that must never reach a client, and it adds
server-managed fields (``id``, ``status``, ``created_at``) that a client is not
allowed to supply.  Using one model for both directions would either leak the
internal note or let the client choose its own id/status.

Run with::

    uvicorn attn_lab.api:app --reload --port 8000 --app-dir src
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from fastapi import FastAPI, HTTPException, Path as PathParam, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .data import CharTokenizer
from .generate import generate
from .model import TinyTransformer

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "results" / "model_transformer.npz"


class Priority(str, Enum):
    low = "Low"
    medium = "Medium"
    high = "High"


class TicketStatus(str, Enum):
    open = "open"
    in_progress = "in_progress"
    closed = "closed"


class TicketIn(BaseModel):
    """Request schema for ``POST /tickets``.

    Only client-controlled fields are accepted.  ``extra="forbid"`` turns an
    attempt to set ``id``, ``status`` or ``created_at`` into a 422 instead of
    silently ignoring it.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=120, examples=["Login fails on mobile"])
    description: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["Tapping Sign in on a Pixel 8 shows a blank screen."],
    )
    priority: Priority = Field(..., examples=["High"])
    assignee: str | None = Field(default=None, min_length=1, max_length=60, examples=["ana"])

    @field_validator("title", "description", mode="before")
    @classmethod
    def reject_blank_text(cls, value):
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("must not be empty or whitespace")
            return stripped
        return value

    @field_validator("assignee", mode="before")
    @classmethod
    def strip_assignee(cls, value):
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class TicketOut(BaseModel):
    """Response schema for ticket endpoints.

    It contains server-controlled identity/state fields and deliberately omits
    the stored ``internal_notes`` field.  Extra fields in a returned record are
    ignored by validation, so ``response_model`` strips them from the response.
    """

    id: int = Field(..., ge=1, examples=[101])
    title: str
    description: str
    priority: Priority
    status: TicketStatus
    assignee: str | None
    created_at: datetime


class GenerateRequest(BaseModel):
    """Request body for the tiny Transformer language model endpoint."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(..., min_length=1, max_length=200, examples=["the cat "])
    max_new_tokens: int = Field(24, ge=1, le=200)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(6, ge=1, le=64)
    seed: int = Field(0, ge=0, le=2**31 - 1)


class GenerateResponse(BaseModel):
    prompt: str
    completion: str
    text: str
    seed: int
    temperature: float
    top_k: int | None
    model_source: str


app = FastAPI(
    title="Day 17 - Transformers & Attention Lab",
    version="1.0.0",
    description=(
        "Scaled dot-product attention walkthrough, a tiny causal Transformer, and "
        "the Day 17 FastAPI ticket endpoint demonstrating Pydantic request bodies "
        "and response-model filtering."
    ),
)

_lock = threading.Lock()
_tickets: dict[int, dict] = {}
_next_id: int = 101
_model_state: dict = {}


def _seed_tickets() -> dict[int, dict]:
    def ts(day: int) -> datetime:
        return datetime(2026, 12, day, 9, 0, tzinfo=timezone.utc)

    rows = [
        (101, "Login fails on mobile", "Tapping Sign in on a Pixel 8 shows a blank screen.", Priority.high, TicketStatus.open, "ana", ts(20), "repro logged; auth team paged"),
        (102, "Export button is slow", "CSV export of a 50k-row ticket list takes about 40 seconds.", Priority.medium, TicketStatus.in_progress, "bo", ts(21), "profiling query plan"),
        (103, "Typo in invoice footer", "The footer reads 'Pleae pay within 30 days'.", Priority.low, TicketStatus.open, None, ts(21), "trivial copy fix"),
        (104, "Password reset email missing", "Reset emails to example.org addresses never arrive.", Priority.high, TicketStatus.open, "chen", ts(22), "check SPF/DKIM for example.org"),
        (105, "Dark mode contrast issue", "Muted helper text is hard to read on the settings page.", Priority.medium, TicketStatus.closed, "ana", ts(23), "fixed in 2.4.1"),
        (106, "Add CSV import", "Allow bulk ticket import with a title, description and priority column.", Priority.low, TicketStatus.open, None, ts(24), "needs product scoping"),
        (107, "Session expires too early", "Users are signed out after 15 minutes even while active.", Priority.high, TicketStatus.in_progress, "bo", ts(26), "security review required"),
    ]
    return {
        row[0]: {
            "id": row[0], "title": row[1], "description": row[2], "priority": row[3],
            "status": row[4], "assignee": row[5], "created_at": row[6],
            "internal_notes": row[7],
        }
        for row in rows
    }


def reset_state() -> None:
    """Reset tickets and cached model; tests call this between cases."""
    global _next_id
    with _lock:
        _tickets.clear()
        _tickets.update(_seed_tickets())
        _next_id = 101 + len(_tickets)
        _model_state.clear()


reset_state()


def set_model(model: TinyTransformer, meta: dict, tokenizer: CharTokenizer | None = None,
              source: str = "injected") -> None:
    """Inject a model so API tests do not depend on a large artifact."""
    if tokenizer is None:
        itos = meta.get("itos")
        if not itos:
            raise ValueError("meta must contain itos when tokenizer is not supplied")
        tokenizer = CharTokenizer.from_itos(itos)
    _model_state.update(model=model, meta=dict(meta), tokenizer=tokenizer, source=source)


def get_model():
    if "model" not in _model_state:
        path = Path(os.environ.get("ATTN_LAB_MODEL_PATH", ARTIFACT))
        if not path.exists():
            raise HTTPException(
                status_code=503,
                detail=(
                    "no trained model artifact; run `python scripts/run_experiment.py` "
                    "or set ATTN_LAB_MODEL_PATH"
                ),
            )
        try:
            model, meta = TinyTransformer.load(path)
            if "itos" not in meta:
                raise ValueError("artifact has no vocabulary")
            tokenizer = CharTokenizer.from_itos(meta["itos"])
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(status_code=500, detail=f"could not load model artifact: {exc}") from exc
        _model_state.update(model=model, meta=meta, tokenizer=tokenizer, source=f"artifact:{path.name}")
    return _model_state["model"], _model_state["meta"], _model_state["tokenizer"], _model_state["source"]


# --------------------------------------------------------------------------- #
# Ops
# --------------------------------------------------------------------------- #
@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "service": "day17-transformers-attention-lab"}


# --------------------------------------------------------------------------- #
# Tickets: validated request body + response model
# --------------------------------------------------------------------------- #
@app.get("/tickets", response_model=list[TicketOut], tags=["tickets"])
def list_tickets(
    priority: Priority | None = Query(None, description="Filter by priority: Low, Medium or High."),
    ticket_status: TicketStatus | None = Query(
        None, alias="status", description="Filter by status: open, in_progress or closed."
    ),
    limit: int = Query(10, ge=1, le=50, description="Maximum tickets to return."),
) -> list[TicketOut]:
    with _lock:
        rows = sorted(_tickets.values(), key=lambda r: r["id"])
    if priority is not None:
        rows = [r for r in rows if r["priority"] == priority]
    if ticket_status is not None:
        rows = [r for r in rows if r["status"] == ticket_status]
    # The stored records include internal_notes; response_model=TicketOut filters it.
    return rows[:limit]


@app.post(
    "/tickets",
    response_model=TicketOut,
    status_code=status.HTTP_201_CREATED,
    tags=["tickets"],
    summary="Create a ticket from a validated JSON body",
)
def create_ticket(ticket: TicketIn, response: Response) -> TicketOut:
    """Validate ``TicketIn``, store the record, return only ``TicketOut`` fields.

    A valid body gets **201** plus a ``Location`` header.  Missing fields, an
    invalid priority, a blank description, out-of-range strings or extra fields
    are rejected by FastAPI/Pydantic with **422** before this function runs.
    """
    global _next_id
    with _lock:
        new_id = _next_id
        _next_id += 1
        record = {
            "id": new_id,
            "title": ticket.title,
            "description": ticket.description,
            "priority": ticket.priority,
            "status": TicketStatus.open,
            "assignee": ticket.assignee,
            "created_at": datetime.now(timezone.utc),
            "internal_notes": "created via POST /tickets; not for clients",
        }
        _tickets[new_id] = record
    response.headers["Location"] = f"/tickets/{new_id}"
    return record


@app.get("/tickets/{ticket_id}", response_model=TicketOut, tags=["tickets"])
def get_ticket(
    ticket_id: int = PathParam(..., ge=1, description="Numeric ticket id, e.g. 101."),
) -> TicketOut:
    with _lock:
        record = _tickets.get(ticket_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"ticket {ticket_id} not found")
    return record


# --------------------------------------------------------------------------- #
# Tiny Transformer
# --------------------------------------------------------------------------- #
@app.get("/model-info", tags=["model"])
def model_info() -> dict:
    try:
        model, meta, tokenizer, source = get_model()
    except HTTPException:
        return {
            "available": False,
            "hint": "run scripts/run_experiment.py or set ATTN_LAB_MODEL_PATH",
        }
    return {
        "available": True,
        "source": source,
        "config": model.config.to_dict(),
        "param_count": model.param_count,
        "weight_shapes": {k: list(v) for k, v in model.weight_shapes.items()},
        "vocabulary": list(tokenizer.itos),
        "training": {
            "val_loss": meta.get("val_loss"),
            "val_perplexity": meta.get("val_perplexity"),
            "val_token_accuracy": meta.get("val_token_accuracy"),
        },
    }


@app.post("/generate", response_model=GenerateResponse, tags=["model"])
def generate_text(request: GenerateRequest) -> GenerateResponse:
    model, meta, tokenizer, source = get_model()
    try:
        tokenizer.encode(request.prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if request.top_k is not None and request.top_k > model.vocab_size:
        raise HTTPException(
            status_code=422,
            detail=f"top_k must be <= vocab_size ({model.vocab_size})",
        )
    text = generate(
        model, tokenizer, request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
        top_k=request.top_k,
        seed=request.seed,
    )
    return GenerateResponse(
        prompt=request.prompt,
        completion=text[len(request.prompt):],
        text=text,
        seed=request.seed,
        temperature=request.temperature,
        top_k=request.top_k,
        model_source=source,
    )
