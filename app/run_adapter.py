from __future__ import annotations

import json
import os
import socket
import tempfile
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Dict
from urllib.parse import urlparse
from uuid import uuid4

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel

from app.agent import run_agent_graph
from app.schemas import AgentOutput

# Load environment variables before any other setup.
load_dotenv(find_dotenv("service.env"))

try:  # Prefer the packaged adapter when available.
    from nanda_adapter import NandaAdapter  # type: ignore
except (ImportError, AttributeError):  # pragma: no cover - fallback path
    NandaAdapter = None  # type: ignore

ALLOWED_OUTPUT_FORMATS = {"json", "markdown", "both", "summary"}
SCHEMA_VERSION = "1.0.0"
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"


class _HTTPAdapter:
    """Simple HTTP adapter used when the upstream package lacks NandaAdapter."""

    chat_path = "/v1/chat"

    def __init__(
        self,
        agent_name: str,
        domain: str | None,
        handler: Any,
        host: str,
        port: int,
    ) -> None:
        self.agent_name = agent_name
        self.domain = domain or f"{host}:{port}"
        self._handler = handler
        self._host = host
        self._port = port
        self._thread: Thread | None = None
        self._server: ThreadingHTTPServer | None = None

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_OPTIONS(self) -> None:  # noqa: N802
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.end_headers()

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path == "/health":
                    self._send(200, {"ok": True, "agent": outer.agent_name})
                elif parsed.path == outer.chat_path:
                    self._send(
                        200,
                        {
                            "ok": True,
                            "message": "POST JSON to this endpoint with {\"input\": {...}} to reach the agent.",
                        },
                    )
                else:
                    self._send(404, {"ok": False, "error": "Not found."})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                if parsed.path != outer.chat_path:
                    self._send(404, {"ok": False, "error": "Unknown endpoint."})
                    return

                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    payload = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send(400, {"ok": False, "error": "Invalid JSON payload."})
                    return

                try:
                    response = outer._handler(payload)
                except Exception as exc:  # noqa: BLE001
                    response = {"ok": False, "error": str(exc)}

                response = _to_json_safe(response)
                status = 200 if isinstance(response, dict) and response.get("ok", False) else 400
                if not isinstance(response, dict):
                    response = {"ok": False, "error": "Invalid handler response."}

                self._send(status, response)

        return Handler

    def run(self) -> str:
        if self._server is None:
            handler_cls = self._make_handler()
            self._server = ThreadingHTTPServer((self._host, self._port), handler_cls)
            self._thread = Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
        return f"http://{self._host}:{self._port}{self.chat_path}"

    def wait_forever(self) -> None:
        if self._thread is not None:
            try:
                self._thread.join()
            except KeyboardInterrupt:  # pragma: no cover - graceful shutdown
                pass


if NandaAdapter is None:  # pragma: no cover - only used when upstream missing class
    NandaAdapter = _HTTPAdapter  # type: ignore[assignment]


def _to_json_safe(value: Any) -> Any:
    """Convert Pydantic models (and nested structures) into JSON-safe data."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    return value


def _apply_output_format(result: Dict[str, Any], output_format: str, detail: bool) -> Dict[str, Any]:
    if output_format == "summary" and isinstance(result, dict):
        summary = {
            "org_name": result.get("org_name"),
            "org_summary": result.get("org_summary"),
            "fit_assessment": result.get("fit_assessment"),
        }
        drafts = result.get("email_drafts") or {}
        if isinstance(drafts, dict) and drafts:
            first_key = next(iter(drafts))
            summary["email_drafts"] = {first_key: drafts[first_key]}
        else:
            summary["email_drafts"] = {}
        contacts = result.get("org_contacts") or {}
        if contacts:
            contacts_copy = {k: v for k, v in contacts.items() if v}
            if isinstance(contacts_copy.get("social"), list) and not contacts_copy["social"]:
                contacts_copy.pop("social", None)
            summary["org_contacts"] = contacts_copy
        sources = result.get("sources") or []
        summary["sources"] = sources[:3] if isinstance(sources, list) else sources
        return summary
    if not detail and isinstance(result, dict):
        trimmed = dict(result)
        contacts = trimmed.get("org_contacts")
        if isinstance(contacts, dict) and isinstance(contacts.get("social"), list) and not contacts["social"]:
            contacts.pop("social", None)
        return trimmed
    return result


def _build_response_metadata(duration_ms: float | None = None) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "request_id": str(uuid4()),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "agent_version": os.getenv("AGENT_VERSION", "v1.0.0"),
        "schema_version": SCHEMA_VERSION,
    }
    if duration_ms is not None:
        metadata["duration_ms"] = round(duration_ms, 2)
    return metadata


def handle_message(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Schema-driven handler wired into the Nanda adapter."""
    data = payload.get("input") or {}
    if not isinstance(data, dict):
        return {"ok": False, "error": "Input must be an object.", "metadata": _build_response_metadata()}

    target_url = data.get("target_url")
    if not isinstance(target_url, str) or not target_url.strip():
        return {"ok": False, "error": "Missing required field 'target_url'.", "metadata": _build_response_metadata()}

    student_profile = data.get("student_profile") or {}
    if not isinstance(student_profile, dict):
        return {"ok": False, "error": "'student_profile' must be an object if provided.", "metadata": _build_response_metadata()}

    provided_format = data.get("output_format")
    if provided_format is not None and provided_format not in ALLOWED_OUTPUT_FORMATS:
        return {
            "ok": False,
            "error": "'output_format' must be one of 'json', 'markdown', 'both', or 'summary'.",
            "metadata": _build_response_metadata(),
        }

    detail = data.get("detail", False)
    if not isinstance(detail, bool):
        return {"ok": False, "error": "'detail' must be a boolean if provided.", "metadata": _build_response_metadata()}

    output_format = provided_format or ("summary" if not detail else "both")

    paste_text = data.get("paste_text")
    if paste_text is not None and not isinstance(paste_text, str):
        return {"ok": False, "error": "'paste_text' must be a string if provided.", "metadata": _build_response_metadata()}

    start_ts = time.perf_counter()

    try:
        result = run_agent_graph(
            target_url=target_url,
            student_profile=student_profile,
            output_format=output_format,
            text_input=paste_text,
        )
    except Exception as exc:  # noqa: BLE001
        duration_ms = (time.perf_counter() - start_ts) * 1000
        return {"ok": False, "error": str(exc), "metadata": _build_response_metadata(duration_ms)}

    if isinstance(result, AgentOutput):
        serialized = result.model_dump(mode="json")
    else:
        serialized = _to_json_safe(result)

    formatted = _apply_output_format(serialized, output_format, detail)

    duration_ms = (time.perf_counter() - start_ts) * 1000

    return {"ok": True, "result": formatted, "metadata": _build_response_metadata(duration_ms)}


def _ensure_health() -> None:
    """Validate required runtime prerequisites before starting the adapter."""
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    domain = os.getenv("DOMAIN_NAME", "localhost")
    try:
        socket.gethostbyname(domain)
    except OSError as exc:
        raise RuntimeError(f"DNS resolution failed for domain '{domain}': {exc}") from exc

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(dir=OUTPUTS_DIR, prefix="health_", delete=True, mode="w") as tmp:
            tmp.write("ok")
            tmp.flush()
    except OSError as exc:
        raise RuntimeError(f"Unable to write to outputs directory '{OUTPUTS_DIR}': {exc}") from exc

    print("[HEALTH] OK (OPENAI key present, DNS ok, fs writable)")


def main() -> None:
    _ensure_health()

    adapter = NandaAdapter(
        agent_name=os.getenv("AGENT_NAME", "VolunteerScout"),
        domain=os.getenv("DOMAIN_NAME"),
        handler=handle_message,
        host="127.0.0.1",
        port=int(os.getenv("PORT", 8080)),
    )

    chat_url = adapter.run()

    enrollment_path = BASE_DIR / "enrollment.json"
    with open(enrollment_path, "w", encoding="utf-8") as enrollment_file:
        json.dump({"chat_url": chat_url}, enrollment_file, indent=2)

    print(f"[ENROLLED] Chat at: {chat_url}")

    waiter = getattr(adapter, "wait_forever", None)
    if callable(waiter):
        waiter()
    else:  # pragma: no cover - fallback for unknown adapter implementations
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass


def handle(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Adapter-compatible alias for testing."""
    return handle_message(payload)


if __name__ == "__main__":
    main()
