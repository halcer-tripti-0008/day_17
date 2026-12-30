# FastAPI track, part 3/16 — request bodies with Pydantic

Day 17 adds `POST /tickets`. The endpoint itself is deliberately small; the
lesson is the **two-schema boundary**:

```text
client JSON ──► TicketIn (validate & normalise) ──► handler/storage
                                                        │
client JSON ◄── TicketOut (filter & serialise) ◄───────┘
```

Run the API from the project root:

```bash
uvicorn attn_lab.api:app --reload --port 8000 --app-dir src
# Swagger UI: http://127.0.0.1:8000/docs
```

## 1. `TicketIn` — the request body contract

`src/attn_lab/api.py`:

```python
class Priority(str, Enum):
    low = "Low"
    medium = "Medium"
    high = "High"

class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    title: str = Field(..., min_length=1, max_length=120)
    description: str = Field(..., min_length=1, max_length=2000)
    priority: Priority
    assignee: str | None = Field(default=None, min_length=1, max_length=60)

    @field_validator("title", "description", mode="before")
    @classmethod
    def reject_blank_text(cls, value):
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("must not be empty or whitespace")
            return stripped
        return value
```

| Field | Required | Constraint | Why |
| --- | --- | --- | --- |
| `title` | yes | non-blank, 1..120 characters after stripping | a ticket needs a short label; blank-only whitespace is not a title |
| `description` | yes | non-blank, 1..2000 characters after stripping | the practice requirement: an empty or whitespace-only description must fail |
| `priority` | yes | enum `"Low"`, `"Medium"`, `"High"` (case-sensitive) | bounded set; `"Urgent"` is invalid, not silently accepted |
| `assignee` | no | `None` or 1..60 characters; whitespace-only becomes `None` | optional; blank input is normalised rather than stored as `"   "` |

`extra="forbid"` matters: the request schema does **not** accept `id`,
`status`, `created_at` or `internal_notes`. Sending `status: "closed"` on
create is a 422 (`extra_forbidden`) instead of a silently ignored field that a
client might believe took effect. Fields are stripped on input, so
`"  New title  "` is stored as `"New title"`.

`Field` gives both validation and OpenAPI documentation (`minLength`,
`maxLength`, enum values). The custom before-validator is needed because
`min_length=1` alone accepts `"   "` and `"\n\t"`; it runs before the bound
checks and raises the readable "must not be empty or whitespace" message.

## 2. `TicketOut` — the response contract

```python
class TicketOut(BaseModel):
    id: int = Field(..., ge=1)
    title: str
    description: str
    priority: Priority
    status: TicketStatus          # "open" | "in_progress" | "closed"
    assignee: str | None
    created_at: datetime
```

The stored record is a plain dict containing everything in `TicketOut` **plus**
`internal_notes` (`"created via POST /tickets; not for clients"` for new
tickets, or triage notes on seeded tickets). `TicketOut` has no
`internal_notes` field and uses Pydantic's default extra-field handling
(`ignore`), so FastAPI's response validation strips that key. A test checks
that the key exists in the internal store and is absent from the HTTP response
body — the filtering is done by `response_model`, not by a manual `pop`.

`GET /tickets` uses `response_model=list[TicketOut]` and `GET /tickets/{id}`
uses `response_model=TicketOut`, so every read route gets the same protection.

### Check question: why not return the input model?

1. **Server-managed fields are missing from input.** `TicketIn` must not let a
   client choose its own `id`, `status` or `created_at`; `TicketOut` must
   return them so the client can fetch or reference the created ticket.
2. **Internal fields must not leak.** The stored record contains
   `internal_notes`. Returning it would expose internal triage data. Declaring
   the output model is an allow-list: only fields on `TicketOut` can reach the
   wire.
3. **Input and output schemas change for different reasons.** A new validation
   rule on input, or a new server field in output, should not force the other
   side to change. The OpenAPI document has two distinct component schemas,
   `TicketIn` and `TicketOut`; a test asserts they are not the same schema and
   that the POST operation references `TicketIn` for the request and
   `TicketOut` for the 201 response.

## 3. Endpoint behaviour

| Method | Path | Result |
| --- | --- | --- |
| `GET` | `/health` | `{"status": "ok", "service": "day17-transformers-attention-lab"}` |
| `GET` | `/tickets?priority=High&status=open&limit=10` | 200, list of `TicketOut`; `priority` and `status` optional filters, `limit` 1..50 |
| `GET` | `/tickets/{ticket_id}` | 200 `TicketOut`; 404 if unknown; 422 for non-integer or `< 1` path values |
| `POST` | `/tickets` | **201** `TicketOut` + `Location: /tickets/{id}`; 422 for invalid body |
| `GET` | `/model-info` | 200 metadata for the trained tiny Transformer, or `available: false` |
| `POST` | `/generate` | 200 completion from the trained causal Transformer; 503 if no artifact; 422 for bad request/prompt |
| `GET` | `/docs`, `/openapi.json` | Swagger UI and machine-readable schema |

A newly created ticket gets the next id after the seeded 101–107, `status =
"open"`, `created_at` in UTC, and is persisted in the in-process store for the
lifetime of the server. `scripts/smoke_api.py` shows the first POST returns
`108` and `Location: /tickets/108`.

### curl examples

```bash
# Valid create -> 201, Location: /tickets/108
curl -i -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"title":"Checkout button unresponsive","description":"On Safari 18 the Pay now button does nothing after the address step.","priority":"High","assignee":"ana"}'

# Invalid priority -> 422
curl -s -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"title":"x","description":"details","priority":"Urgent"}'

# Blank description -> 422
curl -s -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"title":"x","description":"   \n\t ","priority":"Low"}'

# Client tries to set server state -> 422 extra_forbidden
curl -s -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"title":"x","description":"details","priority":"Low","status":"closed"}'

# Read back and filter
curl -s http://127.0.0.1:8000/tickets/108
curl -s "http://127.0.0.1:8000/tickets?priority=High&status=open&limit=2"
```

## 4. What a 422 looks like and why it is useful

FastAPI validates path/query/body models **before** calling the handler, so a
rejected request cannot create a ticket or partially mutate state. The 422
body is machine-readable: `loc` says where, `type` says what kind of error,
`msg` explains it, `input` echoes what was received.

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "description"],
      "msg": "Value error, must not be empty or whitespace",
      "input": "   \n\t ",
      "ctx": {"error": {}}
    }
  ]
}
```

Invalid priority:

```json
{
  "detail": [
    {
      "type": "enum",
      "loc": ["body", "priority"],
      "msg": "Input should be 'Low', 'Medium' or 'High'",
      "input": "Urgent",
      "ctx": {"expected": "'Low', 'Medium' or 'High'"}
    }
  ]
}
```

Missing description:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "description"],
      "msg": "Field required",
      "input": {"title": "x", "priority": "Low"}
    }
  ]
}
```

Client-supplied server field:

```json
{
  "detail": [
    {
      "type": "extra_forbidden",
      "loc": ["body", "status"],
      "msg": "Extra inputs are not permitted",
      "input": "closed"
    }
  ]
}
```

`POST /tickets` with no body at all gives `loc: ["body"]`, `type: "missing"`;
malformed JSON is a JSON-decode validation error with status 422. In contrast,
a well-formed `/tickets/9999` gives 404 `{"detail": "ticket 9999 not found"}`.

## 5. OpenAPI contract (checked by tests)

`tests/test_api.py` inspects `/openapi.json` and asserts:

* `components.schemas.TicketIn.properties` is exactly
  `{title, description, priority, assignee}`, required is
  `{title, description, priority}`, and `additionalProperties` is `false`.
* `components.schemas.TicketOut.properties` is exactly
  `{id, title, description, priority, status, assignee, created_at}`, all
  required, with no `internal_notes`.
* `POST /tickets` has request schema `$ref: #/components/schemas/TicketIn`,
  201 response schema `$ref: #/components/schemas/TicketOut`, and a 422
  validation response.
* `GET /tickets` documents `priority`, `status`, `limit` as query parameters;
  `GET /tickets/{ticket_id}` documents `ticket_id` as a path parameter.

`tests/test_api.py` also exercises every validation failure above, length
boundaries at exactly 120/2000/60 characters (accepted) and one over
(rejected), all three priority enum values, whitespace normalisation,
incrementing ids, persistence, and the `/model-info` and `/generate` routes.

## 6. Model routes

`GET /model-info` lazily loads `results/model_transformer.npz` (override with
`ATTN_LAB_MODEL_PATH`), returning config, parameter count, weight shapes,
vocabulary, source, and training metrics; if the file is absent it returns
`{"available": false, "hint": "run scripts/run_experiment.py or set
ATTN_LAB_MODEL_PATH"}` rather than crashing. `POST /generate` validates its
Pydantic body (`prompt` 1..200 chars, `max_new_tokens` 1..200, `temperature`
0..2, `top_k` 1..64 or null, `seed` non-negative), returns 503 if no artifact
exists, 422 for an unknown prompt character or `top_k > vocab_size`, and 200
with `{prompt, completion, text, seed, temperature, top_k, model_source}`.
Generation is reproducible for a given seed; tests inject the toy Transformer
so they do not depend on the saved artifact.
