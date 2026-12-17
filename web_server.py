"""Serve the translation editor on a loopback address."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

from translate import TranslationError, document_languages, redact_translation_inputs
from web_translation import StreamingClient


WEB = Path(__file__).resolve().parent / "web"
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/app.css": ("app.css", "text/css")}
MAX_BYTES = 512 * 1024


def parse_document(body):
    if not isinstance(body, dict):
        raise ValueError("Invalid document.")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter text to translate.")
    source, target = document_languages(body.get("source", ""), body.get("target", ""))
    glossary = body.get("glossary", {})
    if (not isinstance(glossary, dict) or any(not isinstance(k, str) or not k.strip() or
            not isinstance(v, str) or not v.strip() for k, v in glossary.items())):
        raise ValueError("Enter a JSON object mapping source terms to translations.")
    terms = body.get("terms", "")
    if not isinstance(terms, str):
        raise ValueError("Enter one term per line.")
    if terms.strip() or body.get("redact"):
        text, glossary, _ = redact_translation_inputs(text, terms.splitlines(), glossary)
    return dict(text=text, source=source, target=target, glossary=glossary,
                strict_glossary=bool(body.get("strict")), match_sentences=bool(body.get("align")))


class Editor(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        pass

    def headers_for(self, status, mime):
        self.send_response_only(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; base-uri 'none'; "
                         "frame-ancestors 'none'; form-action 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()

    def reject(self, code, reason):
        self.headers_for(code, "text/plain")
        self.wfile.write(reason.encode())

    def valid_origin(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host:
            return False
        return not post or self.headers.get("Origin") == f"http://{host}"

    def do_GET(self):
        if not self.valid_origin():
            return self.reject(403, "Use the loopback URL.")
        if self.path not in ASSETS:
            return self.reject(404, "Unknown file.")
        name, mime = ASSETS[self.path]
        self.headers_for(200, mime)
        self.wfile.write((WEB / name).read_bytes())

    def do_POST(self):
        if not self.valid_origin(post=True):
            return self.reject(403, "Use the local editor.")
        if self.path != "/translate":
            return self.reject(404, "Unknown endpoint.")
        if self.headers.get_content_type() != "application/json":
            return self.reject(415, "Send JSON.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                return self.reject(413, "Use a document smaller than 512 KiB.")
            document = parse_document(json.loads(self.rfile.read(length).decode("utf-8")))
        except (ValueError, TranslationError, RecursionError):
            return self.reject(400, "Check the text, language fields and glossary.")
        if not self.server.inference.acquire(blocking=False):
            return self.reject(409, "Finish the current translation before starting another.")
        try:
            self.headers_for(200, "application/x-ndjson")
            self.previous = ""
            try:
                with closing(StreamingClient(**self.server.settings)) as client:
                    result = client.stream_translate(document, self.emit, threading.Event())
                    self.emit("result", {"text": result, "source": document["text"],
                                         "alignment": client.alignment})
            except TranslationError as exc:
                self.emit("error", {"message": str(exc)})
            except (TypeError, KeyError, ValueError, AttributeError):
                self.emit("error", {"message": "Check the local model server response format."})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.server.inference.release()

    def emit(self, event, data):
        if event == "snapshot":
            text = data["text"]
            if text.startswith(self.previous):
                event, data = "append", {"text": text[len(self.previous):]}
            self.previous = text
        line = json.dumps({"event": event, **data}, ensure_ascii=False)
        self.wfile.write((line + "\n").encode("utf-8"))


def make_server(model_port, port=0, workers=1, generation_tokens=512):
    server = ThreadingHTTPServer(("127.0.0.1", port), Editor)
    server.settings = dict(model_port=model_port, workers=workers, generation_tokens=generation_tokens)
    server.inference = threading.Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-port", required=True, type=int)
    parser.add_argument("--port", type=int, default=0, help="Editor port. Omit to use a free port.")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--generation-tokens", type=int, default=512)
    args = parser.parse_args()
    if not (1 <= args.model_port <= 65535 and 0 <= args.port <= 65535
            and args.port != args.model_port and args.generation_tokens > 0):
        parser.error("Use distinct, valid ports and a positive output token budget.")
    with make_server(**vars(args)) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
