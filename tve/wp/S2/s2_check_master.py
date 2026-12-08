#!/usr/bin/env python3
"""S2 consumer-side check of an async ProRes master (what sr4k.py must require before using <path>).

usage: s2_check_master.py PATH EXPECTED_FRAMES [--no-format]
Exit 0 = ready; exit 1 = not ready / broken (reasons printed). Uses only the standard library + ffprobe, so it runs
under the system python3 that runs sr4k.py (no PyAV there).

Ready means ALL of:
  * <PATH>.done.json exists, parses, rc == 0 and frames == EXPECTED (the marker is written last, ERR-143814);
  * <PATH> exists and ffprobe counts EXPECTED video packets in it (ProRes is intra-only: packet = frame);
  * unless --no-format: prores / profile 4444 / yuv444p12le (decoder view of yuv444p10le 4444) / bt709 /
    iec61966-2-1 / bt709 - the stock SaveVideo master parameters (ffprobe of /data/ep01/sr4k/001/sr.mov, 2026-12-08).
"""
import json
import os
import subprocess
import sys

WANT = {"codec_name": "prores", "profile": "4444", "pix_fmt": "yuv444p12le", "color_space": "bt709",
        "color_transfer": "iec61966-2-1", "color_primaries": "bt709"}


def check(path, expected, fmt=True):
    bad = []
    done = path + ".done.json"
    d = None
    if not os.path.exists(done):
        bad.append("no marker %s" % done)
    else:
        try:
            d = json.load(open(done, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            bad.append("marker unreadable: %s" % e)
    if d is not None:
        if d.get("rc") != 0:
            bad.append("marker rc=%r error=%r" % (d.get("rc"), d.get("error")))
        if d.get("frames") != expected:
            bad.append("marker frames=%r, expected %d" % (d.get("frames"), expected))
    if not os.path.exists(path):
        bad.append("no master %s" % path)
        return bad, None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=codec_name,profile,pix_fmt,color_space,color_transfer,color_primaries,nb_read_packets",
                        "-of", "json", path], capture_output=True, text=True)
    if r.returncode != 0:
        bad.append("ffprobe rc=%d: %s" % (r.returncode, r.stderr.strip()[:300]))
        return bad, None
    st = (json.loads(r.stdout).get("streams") or [{}])[0]
    n = int(st.get("nb_read_packets", -1))
    if n != expected:
        bad.append("ffprobe packets=%d, expected %d" % (n, expected))
    if fmt:
        for k, v in WANT.items():
            if str(st.get(k)) != v:
                bad.append("%s=%r, expected %r" % (k, st.get(k), v))
    return bad, st


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        raise SystemExit(__doc__)
    bad, st = check(args[0], int(args[1]), fmt="--no-format" not in sys.argv)
    print(json.dumps({"path": args[0], "expected": int(args[1]), "ok": not bad, "reasons": bad, "stream": st}))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
