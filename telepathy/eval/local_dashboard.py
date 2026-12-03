"""Serve a read-only dashboard and JSON snapshot on loopback."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import urlsplit


def serve_page(page: str, load_snapshot, port: int, label: str) -> None:
    page_body = page.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Reject arbitrary Host headers so a remote site cannot rebind to this service.
            valid_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in valid_hosts:
                self.send_error(403)
                return

            path = urlsplit(self.path).path
            if path == "/":
                body = page_body
                content_type = "text/html; charset=utf-8"
            elif path == "/api/run":
                body = json.dumps(load_snapshot()).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"{label} · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
