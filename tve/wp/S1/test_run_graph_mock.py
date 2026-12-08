# -*- coding: utf-8 -*-
"""S1.1 offline test: cmp50_video.run_graph against a mock ComfyUI on localhost (CPU only, no GPU, no server).

The mock models execution.PromptQueue of the server copy (src/execution.py:1325-1363): /prompt puts the prompt in the
running set, and at completion task_done moves it to the history under one mutex (atomic for /queue and /history).
Scenarios (elapsed time from the POST /prompt):
  ok D        runs D s, then atomic move running -> history (success, one output file)
  gap D G     leaves the running set at D, appears in history at D+G (NON-atomic: stress beyond what ComfyUI does)
  lost D      leaves the running set at D and never appears in history (worker restarted by systemd)
  error D     finishes at D with status error + execution_error
  down D      the server stops answering at D (worker stopped, not restarted)
usage: python test_run_graph_mock.py MODULE.py SCENARIO ARGS... [--timeout S] [--patch OLD=>NEW ...]
Prints one line: RESULT <scenario> outcome=<ok|lost|down|error|timeout|other> wall=.. latency=.. queue_calls=..
history_calls=.. msg=...
--patch replaces text in the module source before loading (used only for negative controls).
"""
import importlib.util
import json
import os
import sys
import threading
import time
import types
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["NO_PROXY"] = "*"          # localhost only; the Windows system proxy must not be used
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)

PORT = 9300
GPU = PORT - 8188


class State:
    def __init__(self, scenario, args):
        self.scenario, self.args = scenario, args
        self.lock = threading.Lock()
        self.pid, self.t0 = None, None
        self.calls = {"queue": 0, "history": 0, "prompt": 0, "free": 0}

    def phase(self):
        """('running'|'none'|'history', status) at the current time."""
        el = time.time() - self.t0
        d = float(self.args[0])
        if el < d:
            return "running"
        if self.scenario == "ok" or self.scenario == "error":
            return "history"
        if self.scenario == "gap":
            return "history" if el >= d + float(self.args[1]) else "none"
        if self.scenario == "lost":
            return "none"
        return "running"


def make_handler(st):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(n)
            if self.path == "/prompt":
                with st.lock:
                    st.calls["prompt"] += 1
                    st.pid, st.t0 = str(uuid.uuid4()), time.time()
                self._json({"prompt_id": st.pid, "number": 1, "node_errors": {}})
            elif self.path == "/free":
                st.calls["free"] += 1
                self._json({})
            else:
                self._json({}, 404)

        def do_GET(self):
            with st.lock:
                ph = st.phase() if st.pid else "none"
                if self.path == "/queue":
                    st.calls["queue"] += 1
                    run = [[1, st.pid, {}, {}, ["9"]]] if ph == "running" else []
                    self._json({"queue_running": run, "queue_pending": []})
                    return
                if self.path.startswith("/history/"):
                    st.calls["history"] += 1
                    pid = self.path.split("/")[-1]
                    if ph != "history" or pid != st.pid:
                        self._json({})
                        return
                    if st.scenario == "error":
                        status = {"status_str": "error", "completed": False,
                                  "messages": [["execution_error", {"node_type": "MockNode",
                                                                    "exception_message": "mock failure"}]]}
                        self._json({pid: {"status": status, "outputs": {}}})
                    else:
                        status = {"status_str": "success", "completed": True, "messages": []}
                        out = {"9": {"images": [{"filename": "001_sr7b_g0_00001_.mov", "subfolder": "ep01sr",
                                                 "type": "output"}]}}
                        self._json({pid: {"status": status, "outputs": out}})
                    return
            self._json({}, 404)
    return H


def load(path, patches):
    src = open(path, encoding="utf-8").read()
    for p in patches:
        old, new = p.split("=>", 1)
        if old not in src:
            raise SystemExit("patch text not found: %r" % old)
        src = src.replace(old, new)
    mod = types.ModuleType("cv_under_test")
    mod.__file__ = path
    exec(compile(src, path, "exec"), mod.__dict__)
    mod.free_worker = lambda srv: None      # as sr4k.py in prod (SR4K_FREE unset)
    return mod


def main():
    argv = sys.argv[1:]
    timeout, patches = 120, []
    if "--timeout" in argv:
        i = argv.index("--timeout")
        timeout = int(argv[i + 1])
        del argv[i:i + 2]
    while "--patch" in argv:
        i = argv.index("--patch")
        patches.append(argv[i + 1])
        del argv[i:i + 2]
    path, scenario, args = argv[0], argv[1], argv[2:]
    cv = load(path, patches)
    st = State(scenario, args)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), make_handler(st))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    if scenario == "down":
        def stopper():
            while st.t0 is None:
                time.sleep(0.01)
            time.sleep(max(0.0, st.t0 + float(args[0]) - time.time()))
            srv.shutdown()
            srv.server_close()
        threading.Thread(target=stopper, daemon=True).start()
    t_start = time.time()
    outcome, msg, files = "ok", "", None
    try:
        files, _ = cv.run_graph(GPU, {"1": {"class_type": "Mock", "inputs": {}}}, timeout=timeout)
    except SystemExit as e:
        msg = str(e)
        if "lost prompt" in msg:
            outcome = "lost"
        elif "has not answered" in msg:
            outcome = "down"
        elif "ComfyUI error" in msg:
            outcome = "error"
        elif "timeout after" in msg:
            outcome = "timeout"
        else:
            outcome = "other"
    t_end = time.time()
    lat = ""
    if outcome == "ok" and st.t0 is not None:
        done_at = st.t0 + float(args[0]) + (float(args[1]) if scenario == "gap" else 0.0)
        lat = "%.3f" % (t_end - done_at)
    if scenario != "down":
        srv.shutdown()
        srv.server_close()
    print("RESULT %s %s outcome=%s wall=%.2f latency=%s queue_calls=%d history_calls=%d files=%s msg=%s" % (
        scenario, " ".join(args), outcome, t_end - t_start, lat, st.calls["queue"], st.calls["history"],
        files, msg[:160]), flush=True)


if __name__ == "__main__":
    main()
