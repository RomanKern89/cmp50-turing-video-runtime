"""Fake ComfyUI main.py for the devcomfy_rt3.sh CPU mock test: answers GET /system_stats on --port, nothing else.
No torch, no CUDA. Started by devcomfy_rt3.sh exactly like the real one (prod argv, cwd = the mock dev tree)."""
import http.server
import sys

port = int(sys.argv[sys.argv.index("--port") + 1])


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.path.startswith("/system_stats")
        body = b'{"system": {"fake_comfyui": true}}' if ok else b"{}"
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
