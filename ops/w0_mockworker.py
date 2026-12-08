"""W0 negative controls: stand-in for a ComfyUI worker. POST /free -> 200 and the body is logged; GET /system_stats -> 200.
usage: python3 w0_mockworker.py PORT LOGFILE"""
import http.server
import sys
import time

PORT = int(sys.argv[1])
LOG = sys.argv[2]


class Handler(http.server.BaseHTTPRequestHandler):
    def _reply(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n).decode("utf-8", "replace")
        with open(LOG, "a", encoding="utf-8") as f:
            f.write("%s POST %s %s\n" % (time.strftime("%H:%M:%S", time.gmtime()), self.path, body))
        self._reply(200 if self.path == "/free" else 404)

    def do_GET(self):  # noqa: N802
        self._reply(200 if self.path == "/system_stats" else 404, b"{}" if self.path == "/system_stats" else b"")

    def log_message(self, *args):
        pass


http.server.HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
