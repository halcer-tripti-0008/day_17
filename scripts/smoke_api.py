"""Exercise the FastAPI app in-process and save a short transcript.

Run after ``scripts/run_experiment.py`` so the model endpoints can load the
saved artifact::

    python scripts/smoke_api.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from attn_lab.api import app, reset_state  # noqa: E402

RESULTS = ROOT / "results"


def main() -> list[str]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def record(method: str, path: str, response, note: str = "") -> None:
        line = f"{method} {path} -> {response.status_code}"
        if note:
            line += f"  [{note}]"
        print(line)
        lines.append(line)

    reset_state()
    with TestClient(app) as client:
        record("GET", "/health", client.get("/health"))
        record("GET", "/tickets", client.get("/tickets"))
        record("GET", "/tickets?priority=High&limit=2", client.get("/tickets?priority=High&limit=2"))

        good = {
            "title": "Checkout button unresponsive",
            "description": "On Safari 18 the Pay now button does nothing after the address step.",
            "priority": "High",
            "assignee": "ana",
        }
        response = client.post("/tickets", json=good)
        record("POST", "/tickets", response, "valid TicketIn")
        created = response.json()
        lines.append("  response keys: " + ", ".join(sorted(created)))
        lines.append("  Location: " + response.headers.get("location", "<missing>"))
        if "internal_notes" in created:  # pragma: no cover - defensive
            raise AssertionError("TicketOut leaked internal_notes")
        record("GET", f"/tickets/{created['id']}", client.get(f"/tickets/{created['id']}"))

        bad_priority = dict(good, priority="Urgent")
        record("POST", "/tickets", client.post("/tickets", json=bad_priority), "invalid priority")
        blank = dict(good, description="   \n\t ")
        record("POST", "/tickets", client.post("/tickets", json=blank), "whitespace-only description")
        missing = {"title": "No description", "priority": "Low"}
        response = client.post("/tickets", json=missing)
        record("POST", "/tickets", response, "missing description")
        lines.append("  detail[0]: " + json.dumps(response.json()["detail"][0], sort_keys=True))
        extra = dict(good, status="closed")
        record("POST", "/tickets", client.post("/tickets", json=extra), "client tries to set status")
        record("GET", "/tickets/9999", client.get("/tickets/9999"))

        info = client.get("/model-info")
        record("GET", "/model-info", info)
        if info.status_code == 200 and info.json().get("available"):
            payload = {"prompt": "the cat ", "max_new_tokens": 16, "temperature": 0.8, "top_k": 6, "seed": 0}
            generation = client.post("/generate", json=payload)
            record("POST", "/generate", generation, "trained tiny Transformer")
            if generation.status_code == 200:
                lines.append("  text: " + repr(generation.json()["text"]))
        record("POST", "/generate", client.post("/generate", json={"prompt": ""}), "empty prompt")
    reset_state()

    (RESULTS / "api_smoke.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


if __name__ == "__main__":
    main()
