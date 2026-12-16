#!/usr/bin/env python3
"""RT3 gate helper: the env profile of the dev ComfyUI (prod pass C) - read it from prod4k.sh, check a live process.

  rt3_envcheck.py --prod4k /home/lmserver/mf1207/prod4k.sh [--pass C]
      prints the pass block (C_ENV="Environment=K=V ...", may be indented) as one line "K=V K=V ...", rc 0;
      rc 1 if missing/unsafe.
  rt3_envcheck.py --validate K=V [K=V ...]   rc 0 if every entry is an accepted SEEDVR2_*/CMP50_* pair.
  rt3_envcheck.py --pid PID K=V [K=V ...]
      compares /proc/PID/environ (the env the process was started with) with every K=V;
      prints "ENVCHECK PASS|FAIL pid=PID ..." (one line; PASS also lists the other SEEDVR2_/CMP50_/TVE_ vars of the
      process, for the record), rc 0 on PASS, 1 on FAIL.
Stdlib only (system python3 is enough). Only keys SEEDVR2_* / CMP50_* are accepted (the same rule as devcomfy_rt3.sh).
"""
import os
import re
import sys

KV = re.compile(r"^((?:SEEDVR2|CMP50)_[A-Z0-9_]+)=([A-Za-z0-9._:/+-]*)$")


def parse_prod4k(path, name):
    text = open(path, encoding="utf-8").read()
    m = re.search(r"^[ \t]*%s_ENV=\"(.*?)\"" % re.escape(name), text, re.M | re.S)
    if not m:
        raise SystemExit("no %s_ENV=\"...\" block in %s" % (name, path))
    out = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("Environment="):
            raise SystemExit("unexpected line in %s_ENV: %r" % (name, line))
        kv = line[len("Environment="):]
        if not KV.match(kv):
            raise SystemExit("refused %s_ENV entry %r (only SEEDVR2_*/CMP50_* keys, plain values)" % (name, kv))
        out.append(kv)
    if not out:
        raise SystemExit("%s_ENV in %s is empty" % (name, path))
    return out


def environ_of(pid):
    raw = open("/proc/%d/environ" % pid, "rb").read()
    env = {}
    for rec in raw.split(b"\0"):
        if b"=" in rec:
            k, v = rec.split(b"=", 1)
            env[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return env


def main(argv):
    if len(argv) >= 2 and argv[0] == "--prod4k":
        name = "C"
        if len(argv) >= 4 and argv[2] == "--pass":
            name = argv[3]
        print(" ".join(parse_prod4k(argv[1], name)))
        return 0
    if argv and argv[0] == "--validate":
        badkv = [kv for kv in argv[1:] if not KV.match(kv)]
        print("refused: %s" % " ".join(badkv) if badkv else "ok")
        return 1 if badkv else 0
    if len(argv) >= 3 and argv[0] == "--pid":
        pid = int(argv[1])
        want = []
        for kv in argv[2:]:
            m = KV.match(kv)
            if not m:
                print("ENVCHECK FAIL pid=%d bad expectation %r" % (pid, kv))
                return 1
            want.append((m.group(1), m.group(2)))
        try:
            env = environ_of(pid)
        except OSError as e:
            print("ENVCHECK FAIL pid=%d cannot read environ: %s" % (pid, e))
            return 1
        bad = ["%s(want %r, got %r)" % (k, v, env.get(k)) for k, v in want if env.get(k) != v]
        if bad:
            print("ENVCHECK FAIL pid=%d %s" % (pid, " ".join(bad)))
            return 1
        other = sorted("%s=%s" % (k, v) for k, v in env.items()
                       if k.startswith(("SEEDVR2_", "CMP50_", "TVE_")) and k not in dict(want))
        print("ENVCHECK PASS pid=%d %s | other: %s" % (pid, " ".join("%s=%s" % kv for kv in want), " ".join(other) or "-"))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
