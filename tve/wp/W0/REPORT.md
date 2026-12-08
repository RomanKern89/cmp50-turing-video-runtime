<!-- saved by main agent from transcript of wave1-reports, message 2026-12-08T18:58:43.487Z (subagents may not write REPORT files: hook) -->

## W0: GPU window tool (gpuwin.sh + dev ComfyUI)

**Gate 1, controls (`prod/ops4k/w0_controls.out`, mock dir `/data/ep01/gpuwin/mock_20261208T175220Z`):**

| Control | What was checked | Result |
|---|---|---|
| R0 | `--check` | rc0 on g0/g1; bogus UUID rc6 |
| P | normal run | rc0, 0.03 card-min, "hello" line seen |
| A | lock already held | rc2 in 57 ms, owner kept |
| B | RuntimeMaxSec 60 | reason=timeout rc8; sleep process gone, lock free, pause gone, budget charged 1.00 card-min |
| S | SIGTERM | rc11, cleaned up |
| H | command exits 3 | rc8 |
| C | no idle within 20 s | rc5, command never ran |
| D | budget 58 + 5 > 60 | rc3 before the pause; mock worker log stayed at 4 lines |
| E/E2/F | bad arguments | rc10 |
| DV1–DV5 | devcomfy guards | 3/3/3/1/0 as expected |

- No live flags before or after, and no gpuwin-test units left behind.
- **Sync:** the dev tree is 170 MB in 2101 files; an rsync dry-run shows 0 differences, and nothing in prod is newer. `main.py`/`vae.py` md5 match (87b268ec / 22b1da26). Negative control: 2 planted changes were detected and the re-sync restored them.
- **md5, local copy = server copy:**
  - gpuwin.sh b639bff6…
  - devcomfy.sh fea37771…
  - w0_smoke.sh aa8c0be1…
  - w0_controls.sh 3174f888…
  - w0_mockworker.py 750db700…

**Gate 2, live window `W0_g1_20261208T175535Z` on g1 (GPU-ef311e27):**
1. Pause set 17:55:35. The card went idle at 17:57:14, 99 s later, after shot 013 finished (prod log: "17:57:12 g1 paused before 015").
2. POST /free returned 200; the card was at 847 MiB.
3. Dev ComfyUI on :8190 came up in 11 s; its env matches prod and its context was on g1.
4. Job: `SR4K 040 7b tile=1024 src[9,18) 9 frames in 46s` (Prompt executed 45.33 s).
5. Dev stopped at 17:58:19: no process, port closed, no GPU context.
6. Close at 17:58:19: card at 257 MiB, no other processes, pause removed, budget charged 1.08 card-min, Xid 0, lock released, `GPUWIN CLOSE reason=ok rc=0`.
7. Prod: "17:58:22 g1 resumed", `got prompt` at 17:58:23, 7B reloaded from disk ("Found quantization metadata") at 17:59:25, then "18:03:29 g1 015 ok … src[11,77) 66 frames in 306s" (Prompt executed 305.63 s).
8. Kernel log: 0 Xid since 17:50.
9. The other card was not affected: g0 shot 012 ran during the window and took 297.04 s, against 296.49 s for 014 (both 63 frames).

**Cost of the window to prod:**
- **Shot 015 against the models:**
  - your model 13 + 4.5×66 = 310 s gives −4 s;
  - the journal model (23 shots without a disk load, 3.2 + 4.627×f) gives −2.9 s, while the residual noise is 4.6 s;
  - shot 013, with the identical window, took 313.6 s.
- **The 7B/VAE reload after /free has no measurable cost.**
- **Prod loss is 70.6 s of g1 idle time** (013 end → 015 start):
  - about 2 s to detect idle after the pause;
  - 65 s of window;
  - 3 s from close to resume;
  - 1 s from resume to `got prompt`.
- **The budget charged 1.08 card-min (65 s)**, so it under-counts the real loss by about 5.6 s per window.
- **The 99 s drain wait cost prod nothing**, because 013 kept running.
- **The pass end moves by at most 70.6 s**, and only if g1 finishes last: the shot lists are fixed per card.
- **Same accounting for your VF/VF2 windows:**
  - VF lost 270.8 s (budget 4.45 card-min = 267 s);
  - VF2 lost 571.0 s (budget 9.38 card-min = 563 s);
  - shot 024 after VF had a 7B reload and came in 6.7 s under the model;
  - in total, prod on g1 lost 912 s ≈ 15.2 min over the three windows.

**Problems and risks:**
- `devcomfy.sh:50` prints a harmless stderr message (`/proc/PID/cmdline: No such file`). The `<` redirect is processed before `2>/dev/null`, so it races at stop. It has no functional effect.
- In VF2, the card held 975 MiB after /free, only 49 MiB under the 1024 MiB limit. If that leftover grows, the window will refuse to start for no real reason. Options: retry /free once, or raise the limit. This is your call.
- In VF the command returned rc=1, and the close handler cleaned up correctly (rc=8).

**Not verified:**
- a window on g0;
- a dev crash or out-of-memory on a real card (only the mock H/S controls);
- real budget exhaustion (only mock D);
- a /free leaving more than 1024 MiB.

---

