import argparse
import json
import logging
import mimetypes
import queue
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from webapp.engine import ClinicalEngine


DIST_DIR = Path("webapp/frontend/dist")
ALLOWED_DEV_ORIGINS = {"http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:4173"}
_STREAM_SEMAPHORE = threading.BoundedSemaphore(16)
logger = logging.getLogger(__name__)


class _StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _send_cors(handler):
    origin = handler.headers.get("Origin")
    host = handler.headers.get("Host", "")
    if origin and (origin in ALLOWED_DEV_ORIGINS or origin == f"http://{host}"):
        handler.send_header("Access-Control-Allow-Origin", origin)
        handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        handler.send_header("Access-Control-Allow-Headers", "Content-Type")


def make_handler(engine, dist_dir=DIST_DIR, stream_semaphore=None, keepalive_seconds=10.0):
    dist = Path(dist_dir)
    sem = stream_semaphore if stream_semaphore is not None else _STREAM_SEMAPHORE

    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.request.settimeout(15.0)

        def log_message(self, format, *args):
            return

        def send_json(self, payload, status=200):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            _send_cors(self)
            self.end_headers()
            self.wfile.write(data)

        def send_bytes(self, data, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            _send_cors(self)
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Content-Length", "0")
            _send_cors(self)
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            path = unquote(url.path)
            q = parse_qs(url.query)

            try:
                if path == "/api/patients":
                    split = q.get("split", ["all"])[0]
                    search = q.get("q", [""])[0]
                    return self.send_json({"patients": engine.list_patients(split=split, q=search)})

                if path == "/api/ontology":
                    return self.send_json(engine.build_ontology())

                if path == "/api/benchmarks":
                    return self.send_json(engine.get_benchmarks())

                if path == "/api/runs":
                    arm = q.get("arm", [None])[0]
                    subtype = q.get("subtype", [None])[0]
                    search = q.get("q", [None])[0]
                    limit = int(q.get("limit", ["60"])[0])
                    return self.send_json(engine.get_saved_runs(arm=arm, subtype=subtype, q=search, limit=limit))

                if path == "/api/sessions":
                    return self.send_json({"sessions": engine.list_sessions()})

                if path == "/api/system":
                    return self.send_json(engine.get_system_status())

                m_patient = path.startswith("/api/patients/")
                if m_patient:
                    rest = path[len("/api/patients/") :].split("/")
                    pid = rest[0]
                    sub = rest[1] if len(rest) > 1 else ""
                    if sub == "overview":
                        return self.send_json(engine.get_patient_overview(pid))
                    if sub == "snapshot":
                        return self.send_json(engine.get_patient_snapshot(pid))
                    if sub == "resources":
                        rtype = q.get("type", [None])[0]
                        search = q.get("q", [None])[0]
                        offset = int(q.get("offset", ["0"])[0])
                        limit = int(q.get("limit", ["50"])[0])
                        return self.send_json(engine.list_patient_resources(pid, rtype, search, offset, limit))
                    if sub == "source":
                        entry = int(q["entry"][0])
                        pointer = q.get("pointer", [None])[0]
                        return self.send_json(engine.get_source_entry(pid, entry, pointer=pointer))
                    if sub == "timeline":
                        return self.send_json(engine.build_patient_timeline(pid))
                    if sub == "graph":
                        raw_types = q.get("types", [None])[0]
                        rtypes = [t.strip() for t in raw_types.split(",") if t.strip()] if raw_types else None
                        focus = q.get("focus", [None])[0]
                        limit = int(q.get("limit", ["110"])[0])
                        return self.send_json(
                            engine.build_patient_graph(
                                pid,
                                resource_types=rtypes,
                                focus_entry=int(focus) if focus is not None else None,
                                limit=limit,
                            )
                        )
            except KeyError as err:
                return self.send_json({"error": str(err)}, 404)
            except (ValueError, IndexError) as err:
                return self.send_json({"error": str(err)}, 400)
            except Exception:
                req_id = uuid.uuid4().hex[:10]
                logger.exception("api_error request_id=%s path=%s", req_id, path)
                return self.send_json({"error": "Internal server error", "request_id": req_id}, 500)

            if path.startswith("/api/"):
                return self.send_json({"error": "Unknown API endpoint"}, 404)

            # Static frontend SPA serving
            if dist.exists():
                rel = path.lstrip("/") or "index.html"
                candidate = (dist / rel).resolve()
                if dist.resolve() in candidate.parents and candidate.is_file():
                    ctype, _ = mimetypes.guess_type(str(candidate))
                    return self.send_bytes(candidate.read_bytes(), ctype or "application/octet-stream")
                index_file = dist / "index.html"
                if index_file.exists():
                    return self.send_bytes(index_file.read_bytes(), "text/html; charset=utf-8")

            return self.send_json(
                {"status": "backend_ready", "message": "Frontend not built yet. Run npm run build in webapp/frontend."},
                200,
            )

        def do_POST(self):
            url = urlparse(self.path)
            path = unquote(url.path)

            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return self.send_json({"error": "Invalid Content-Length"}, 400)

            if path == "/api/upload":
                if size <= 0 or size > 35 * 1024 * 1024:
                    return self.send_json({"error": "Payload missing or exceeds upload limit"}, 400)
                body = self.rfile.read(size)
                try:
                    data = json.loads(body.decode("utf-8"))
                    if isinstance(data, dict) and data.get("resourceType") == "Bundle":
                        filename = self.headers.get("X-Filename", "uploaded_bundle.json")
                        raw_bytes = body
                    elif isinstance(data, dict) and isinstance(data.get("content"), str):
                        filename = data.get("filename") or "uploaded_bundle.json"
                        raw_bytes = data["content"].encode("utf-8")
                    else:
                        return self.send_json({"error": "Provide `{filename, content}` or a raw FHIR Bundle JSON."}, 400)
                    created = engine.upload_bundle(filename, raw_bytes)
                    return self.send_json({"patient": created}, 201)
                except ValueError as err:
                    return self.send_json({"error": str(err)}, 400)
                except Exception:
                    req_id = uuid.uuid4().hex[:10]
                    logger.exception("api_error request_id=%s path=%s", req_id, path)
                    return self.send_json({"error": "Internal server error", "request_id": req_id}, 500)

            if path == "/api/chat/stream":
                if size <= 0 or size > 131072:
                    return self.send_json({"error": "Invalid request size"}, 400)
                try:
                    payload = json.loads(self.rfile.read(size).decode("utf-8"))
                    patient_id = payload["patient_id"]
                    question = payload["question"]
                    mode = payload.get("mode", "router_preview")
                    budget = payload.get("budget", "4096")
                    thread_id = payload.get("thread_id")
                    if thread_id is not None and not isinstance(thread_id, str):
                        raise ValueError("thread_id must be a string")
                    history = payload.get("history") or []
                    if not isinstance(history, list):
                        raise ValueError("history must be a list")
                    history = history[-10:]
                except (KeyError, ValueError, TypeError) as err:
                    return self.send_json({"error": f"Invalid chat payload: {err}"}, 400)

                if not sem.acquire(blocking=False):
                    return self.send_json({"error": "Too many concurrent chat streams; retry shortly."}, 503)

                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    _send_cors(self)
                    self.end_headers()

                    ev_q = queue.Queue()
                    disconnected = threading.Event()

                    def emit(ev_type, ev_data):
                        if not disconnected.is_set():
                            ev_q.put((ev_type, ev_data))

                    def worker():
                        try:
                            engine.stream_query(
                                patient_id,
                                question,
                                mode=mode,
                                budget=budget,
                                emit=emit,
                                history=history,
                                thread_id=thread_id,
                            )
                        finally:
                            ev_q.put(None)

                    t = threading.Thread(target=worker, daemon=True)
                    t.start()
                    while True:
                        try:
                            item = ev_q.get(timeout=keepalive_seconds)
                        except queue.Empty:
                            try:
                                self.wfile.write(b": keepalive\n\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                disconnected.set()
                                break
                            continue
                        if item is None:
                            break
                        ev_type, ev_data = item
                        frame = f"event: {ev_type}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n".encode("utf-8")
                        try:
                            self.wfile.write(frame)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            disconnected.set()
                            break
                    disconnected.set()
                    t.join(timeout=2.0)
                    self.close_connection = True
                    return
                finally:
                    sem.release()

            return self.send_json({"error": "Unknown POST endpoint"}, 404)

    return StudioHandler


def main():
    parser = argparse.ArgumentParser(description="Launch ICR Studio Clinical Digital-Thread Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--preload-encoder", action="store_true")
    args = parser.parse_args()

    engine = ClinicalEngine(preload_encoder=args.preload_encoder)
    server = _StudioHTTPServer((args.host, args.port), make_handler(engine))
    print(f"ICR Studio running at http://{args.host}:{args.port} ({len(engine._catalog)} patients indexed)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
