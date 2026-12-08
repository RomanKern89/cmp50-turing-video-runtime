#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 passive per-node profile of the EP01 4K pass (PERF-PROGRAM-2026-12-08, package P0). READ-ONLY.

listen:  websocket listeners on the prod ComfyUI workers (no clientId, nothing sent), GET /history/<pid> once a prompt
         is over (read-only), nvidia-smi --query-gpu once a second, /proc sampler (sr4k.py / ffprobe / ffmpeg process
         lifetimes, CPU of the comfyui processes and of the whole host). No torch, no CUDA, no POST.
Why progress_state: ComfyUI 0.43 sends executing/executed/execution_* only when the prompt has a client_id
         (execution.py:503, 582, 689); sr4k.py posts without one. progress_state is sent with sid=None -> to every
         socket, on start_progress (node running), every progress update and finish_progress (node finished;
         a cached node only gets finished) - progress.py:162-236, execution.py:455-460, 501, 664.

usage: passive_prof.py listen --out DIR [--ports 8188,8189] [--duration SEC]
       (analysis: p0_analyze.py)
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
assert "torch" not in sys.modules

CLK = os.sysconf("SC_CLK_TCK")
STOP = threading.Event()


class JL:
    """Append-only jsonl writer (thread safe, flushed per line)."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8", buffering=1)
        self.lock = threading.Lock()

    def w(self, obj):
        line = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            self.f.write(line + "\n")


def log(*a):
    print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)


# ------------------------------------------------------------------ websocket + history (asyncio)

CONNS = {}


async def ws_port(port, out, hist_dir, session, aiohttp):
    url = "ws://127.0.0.1:%d/ws" % port
    seen = {}          # prompt_id -> first seen t
    fetched = set()
    pending = set()

    async def fetch_history(pid, delay):
        if pid in fetched or pid in pending:
            return
        pending.add(pid)
        try:
            await asyncio.sleep(delay)
            for attempt in range(8):
                try:
                    async with session.get("http://127.0.0.1:%d/history/%s" % (port, pid),
                                           timeout=aiohttp.ClientTimeout(total=20)) as r:
                        h = await r.json(content_type=None)
                except Exception as e:  # noqa: BLE001
                    out.w({"t": time.time(), "port": port, "type": "_hist_err", "pid": pid, "err": repr(e)[:200]})
                    h = {}
                if pid in h and h[pid].get("status", {}).get("completed") is not None \
                        and h[pid].get("status", {}).get("status_str"):
                    with open(os.path.join(hist_dir, "%d_%s.json" % (port, pid)), "w", encoding="utf-8") as f:
                        json.dump(h[pid], f)
                    fetched.add(pid)
                    out.w({"t": time.time(), "port": port, "type": "_hist_saved", "pid": pid,
                           "status": h[pid]["status"].get("status_str")})
                    return
                await asyncio.sleep(5)
            out.w({"t": time.time(), "port": port, "type": "_hist_missing", "pid": pid})
        finally:
            pending.discard(pid)

    while not STOP.is_set():
        try:
            async with session.ws_connect(url, heartbeat=None, max_msg_size=0, autoping=True) as ws:
                CONNS[port] = ws
                out.w({"t": time.time(), "port": port, "type": "_connected"})
                log("ws connected", port)
                async for msg in ws:
                    t = time.time()
                    if msg.type == aiohttp.WSMsgType.TEXT:
                        try:
                            m = json.loads(msg.data)
                        except ValueError:
                            out.w({"t": t, "port": port, "type": "_badjson", "len": len(msg.data)})
                            continue
                        typ = m.get("type")
                        data = m.get("data") or {}
                        out.w({"t": t, "port": port, "type": typ, "data": data})
                        pid = data.get("prompt_id") if isinstance(data, dict) else None
                        if pid and pid not in seen:
                            seen[pid] = t
                            for old in list(seen):
                                if old != pid and old not in fetched:
                                    asyncio.ensure_future(fetch_history(old, 3))
                        if typ == "status":
                            q = (data.get("status") or {}).get("exec_info", {}).get("queue_remaining")
                            if q == 0:
                                for old in list(seen):
                                    if old not in fetched:
                                        asyncio.ensure_future(fetch_history(old, 2))
                    elif msg.type == aiohttp.WSMsgType.BINARY:
                        out.w({"t": t, "port": port, "type": "_binary", "len": len(msg.data)})
                    elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    if STOP.is_set():
                        break
            out.w({"t": time.time(), "port": port, "type": "_disconnected"})
        except Exception as e:  # noqa: BLE001
            out.w({"t": time.time(), "port": port, "type": "_connect_error", "err": repr(e)[:300]})
            log("ws error", port, repr(e)[:200])
        if not STOP.is_set():
            await asyncio.sleep(2)
    for pid in list(seen):
        if pid not in fetched:
            await fetch_history(pid, 0)


async def ws_main(ports, out, hist_dir, duration):
    import aiohttp
    out.w({"t": time.time(), "type": "_start", "aiohttp": aiohttp.__version__, "ports": ports, "pid": os.getpid()})
    async with aiohttp.ClientSession() as session:
        tasks = [asyncio.ensure_future(ws_port(p, out, hist_dir, session, aiohttp)) for p in ports]
        t_end = time.time() + duration
        while time.time() < t_end and not STOP.is_set():
            await asyncio.sleep(1)
        STOP.set()
        for ws in list(CONNS.values()):
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
        done, pend = await asyncio.wait(tasks, timeout=90)   # final /history sweep happens inside ws_port
        for t in pend:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


# ------------------------------------------------------------------ samplers (threads)

# v2 (2026-12-08 17:58Z, lead request): + graphics clock, temperature, power limits, clock-event (throttle) reasons
# as flags and as cumulative counters (us) -> exact throttled fraction per interval. Names checked on driver 610.43.
NVQ = [("i", "index"), ("util", "utilization.gpu"), ("mem", "memory.used"), ("pw", "power.draw"),
       ("sm", "clocks.sm"), ("gr", "clocks.gr"), ("temp", "temperature.gpu"), ("pl", "power.limit"),
       ("epl", "enforced.power.limit"), ("rsn", "clocks_event_reasons.active"),
       ("r_pcap", "clocks_event_reasons.sw_power_cap"), ("r_swth", "clocks_event_reasons.sw_thermal_slowdown"),
       ("r_hwth", "clocks_event_reasons.hw_thermal_slowdown"), ("r_hw", "clocks_event_reasons.hw_slowdown"),
       ("r_brake", "clocks_event_reasons.hw_power_brake_slowdown"),
       ("c_pcap", "clocks_event_reasons_counters.sw_power_cap"),
       ("c_swth", "clocks_event_reasons_counters.sw_thermal_slowdown"),
       ("c_hwth", "clocks_event_reasons_counters.hw_thermal_slowdown"),
       ("c_brake", "clocks_event_reasons_counters.hw_power_brake_slowdown")]


def _nv(v):
    v = v.strip()
    if v == "Active":
        return 1
    if v == "Not Active":
        return 0
    if v.startswith("0x"):
        return int(v, 16)
    try:
        return float(v)
    except ValueError:
        return v[:40]


def nvsmi_sampler(out, period=1.0):
    q = ["nvidia-smi", "--query-gpu=" + ",".join(f for _, f in NVQ), "--format=csv,noheader,nounits"]
    bad_run = 0
    nxt = time.time()
    while not STOP.is_set():
        t0 = time.time()
        try:
            r = subprocess.run(q, capture_output=True, text=True, timeout=10)
            rows = []
            for line in r.stdout.strip().splitlines():
                p = line.split(",")
                if len(p) != len(NVQ):
                    rows.append({"bad": line[:200]})
                    continue
                d = {k: _nv(v) for (k, _), v in zip(NVQ, p)}
                if not all(isinstance(d[k], (int, float)) for k in ("i", "util", "mem", "pw", "sm")):
                    rows.append({"bad": line[:200]})
                    continue
                d["i"] = int(d["i"])
                rows.append(d)
            ok = len(rows) == 2 and all("bad" not in x for x in rows)
            bad_run = 0 if ok else bad_run + 1
            out.w({"t": t0, "t1": time.time(), "rc": r.returncode, "ok": ok, "g": rows})
        except Exception as e:  # noqa: BLE001
            bad_run += 1
            out.w({"t": t0, "err": repr(e)[:200]})
        if bad_run >= 3:
            log("nvidia-smi: 3 bad samples in a row")
            bad_run = 0
        nxt += period
        STOP.wait(max(0.0, nxt - time.time()))


def _stat(pid):
    with open("/proc/%s/stat" % pid, "rb") as f:
        s = f.read().decode("ascii", "replace")
    rest = s[s.rindex(")") + 2:].split()
    # fields after comm: state(3) ... utime(14) stime(15) ... starttime(22) -> rest index = field - 3
    return int(rest[11]), int(rest[12]), int(rest[19])


def proc_sampler(pev, cpu, period=0.25, cpu_every=4):
    # sub-second boot time (the integer btime of /proc/stat made start times early by frac(boot), up to 1 s)
    with open("/proc/uptime") as f:
        btime = time.time() - float(f.read().split()[0])
    live = {}      # (pid, starttime) -> info
    comfy = {}     # port -> pid
    prev_cpu = {}
    prev_sys = None
    n = 0
    watch = ("sr4k.py", "ffprobe", "ffmpeg", "prod4k.sh", "vfset.py", "studio-cards")
    while not STOP.is_set():
        t = time.time()
        now = {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % d, "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                continue
            if not cmd:
                continue
            if "main.py --listen" in cmd and "--port" in cmd:
                for port in (8188, 8189):
                    if "--port %d" % port in cmd:
                        comfy[port] = d
                continue
            if any(w in cmd for w in watch) and "passive_prof" not in cmd:
                try:
                    _, _, st = _stat(d)
                except (OSError, ValueError, IndexError):
                    continue
                now[(d, st)] = cmd
        for k, cmd in now.items():
            if k not in live:
                live[k] = cmd
                pev.w({"t": t, "ev": "start", "pid": int(k[0]), "start": btime + k[1] / CLK, "cmd": cmd[:400]})
        for k in list(live):
            if k not in now:
                pev.w({"t": t, "ev": "end", "pid": int(k[0]), "start": btime + k[1] / CLK, "cmd": live[k][:400]})
                del live[k]
        n += 1
        if n % cpu_every == 0:
            row = {"t": t}
            for port, pid in comfy.items():
                try:
                    u, s, _ = _stat(pid)
                except (OSError, ValueError, IndexError):
                    continue
                tot = (u + s) / CLK
                if pid in prev_cpu:
                    pt, ptot = prev_cpu[pid]
                    row["c%d" % port] = round(100.0 * (tot - ptot) / max(1e-6, t - pt), 1)
                prev_cpu[pid] = (t, tot)
            with open("/proc/stat") as f:
                v = [int(x) for x in f.readline().split()[1:]]
            idle, total = v[3] + v[4], sum(v)
            if prev_sys:
                di, dt = idle - prev_sys[0], total - prev_sys[1]
                row["sys_busy"] = round(100.0 * (1 - di / max(1, dt)), 1)
            prev_sys = (idle, total)
            cpu.w(row)
        STOP.wait(max(0.0, period - (time.time() - t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["listen"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ports", default="8188,8189")
    ap.add_argument("--duration", type=float, default=2700)
    ap.add_argument("--no-samplers", action="store_true")
    a = ap.parse_args()
    ports = [int(x) for x in a.ports.split(",")]
    os.makedirs(a.out, exist_ok=True)
    hist = os.path.join(a.out, "history")
    os.makedirs(hist, exist_ok=True)
    out = JL(os.path.join(a.out, "ws_events.jsonl"))
    log("P0 listen", ports, a.out, "duration", a.duration, "CUDA_VISIBLE_DEVICES=%r" % os.environ.get(
        "CUDA_VISIBLE_DEVICES"), "pid", os.getpid())
    th = []
    if not a.no_samplers:
        th.append(threading.Thread(target=nvsmi_sampler, args=(JL(os.path.join(a.out, "gpu.jsonl")),), daemon=True))
        th.append(threading.Thread(target=proc_sampler, args=(JL(os.path.join(a.out, "proc_events.jsonl")),
                                                               JL(os.path.join(a.out, "cpu.jsonl"))), daemon=True))
    for t in th:
        t.start()
    try:
        asyncio.run(ws_main(ports, out, hist, a.duration))
    finally:
        STOP.set()
        for t in th:
            t.join(timeout=5)
        assert "torch" not in sys.modules
        log("P0 listen end; torch imported:", "torch" in sys.modules)


if __name__ == "__main__":
    main()
