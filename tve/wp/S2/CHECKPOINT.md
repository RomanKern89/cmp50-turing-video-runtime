# S1+S2 session-2 checkpoint (executor Opus 5.5) — 19:36Z 2026-12-08

## State: everything prepared, NOTHING deployed to prod (prod md5 checked 19:16Z: sr4k dd72095f, __init__ 29933469)
- Node+finalizer prores_async.py 68578a49, __init__.py 097f3855 (server 29933469 + s2_init_block.txt), sr4k.py 44ba49a5,
  verify_masters.py 45f553a8 (+ --no-global). Staged: /data/ep01/ops4k/S2/stage/ + MANIFEST.tsv (dc46de58).
- CPU suite s2_cpu_test2.py: 48/48 at 19:02Z (rerun with verify 45f553a8 started 19:27Z, log /data/ep01/ops4k/S2/cpu2.log).
- Gate tooling: s2_gate.sh + s2_verdict.py (+ passive_prof.py copy) in /data/ep01/ops4k/S2/; mock s2_gate_mock.py 25/25.
  Run: /home/lmserver/mf1207/ops4k/gpuwin.sh --bg N 12 S2 -- /data/ep01/ops4k/S2/s2_gate.sh N  (main agent only).
- D1: d1/s2_deploy.sh N [--async] [--tail4n1] [--bg], d1/s2_rollback.sh RBDIR; VFSET_ARGS or VFSET_SKIP=1 mandatory.
  Mock s2_d1_mock.py 17/17 (log /data/ep01/ops4k/S2/d1mock.log). bash -n OK.
- S1.2 offline check_s12.py adapted to the tail switch: PASS (182 shots), NEG copy with tail off by one -> FAIL 93.
- REPORT.md files: harness refuses report .md from a subagent -> report text goes into the final message to the lead.
- Errors logged: ERR-143834 (NEG control that could not fail), ERR-143835 (% with a tuple), ERR-356 +1 (heredoc).

## Next (if resumed)
Final message to team-lead with both reports; nothing else pending on CPU. GPU gate and D1 wait for the main agent.


## 2026-12-08 ~19:40Z short S2 gate (user 19:25Z: one window <= 10-12 min, one short shot, bit-exact vs PROD master + NEG)
- s2_gate.sh 3b38be13: S2_GATE_MODE=short (default; full = old A/C/C2/N). Short: s2_pick.py (3135e62a) picks the shortest
  finished prod shot whose window the candidate sr4k.py reproduces exactly (now 005, src [14,65), 51 src frames,
  151 out frames, prod 240 s) -> ONE async render C on dev (no SR4K_PLAN_A, tail 4, chunk from prod4k_chunk.txt) ->
  dev restart right after the graph (finalizer must survive) -> verdict. LIMIT 600 s.
- s2_verdict.py 63b7f142: short_verdict(): R_C, W_PROD (window = prod), EQ_PROD (framemd5 all frames vs
  /data/ep01/sr4k/NNN/sr.mov), NEG_SHIFT (1-frame offset must differ), NEG_DROP (dropped frame refused), TAGS_P, RESTART, CLEAN.
- CPU checks: s2_short_mock.sh (root) -> S2_SHORT_MOCK PASS: POS (C = prod master 005) 11/11 PASS, NEG (C = master 008,
  same window length) EQ_PROD FAIL 0/151 -> verdict FAIL. Preflight short on mock dev tree: install+restore OK
  (md5 back to 29933469); refusal without GPUWIN_CARD OK.
- Launch (lead, via gpuwin): /home/lmserver/mf1207/ops4k/gpuwin.sh --bg 0 12 S2 -- /data/ep01/ops4k/S2/s2_gate.sh 0
- Not checked: the real GPU run (needs the window). s2_gate_mock.py (25/25) was for full mode, not rerun after the change.
- Next: wait for the window result; then D1 + short reports.


## 2026-12-08 19:46Z S2 GPU gate PASS (short) + fix of the 19:34Z crash
- Window S2_g1_20261208T193816Z (lead, card 1, script 3b38be13): S2_GATE_FINAL PASS 11/11, 4.70 card-min, Xid 0,
  dev tree restored (29933469, no prores_async.py). Dir /data/ep01/ops4k/S2/gate_20261208T193933Z.
  Shot 005 src [14,65): decoded frames 151/151 == prod master; NEG_SHIFT 0/150, NEG_DROP refused; tags equal;
  finalizer survived dev restart; graph 205.6 s vs prod 240.6 s (-35 s, -14.5 %), dump 8.0 s, encode 51.5 s off-graph.
  2nd check (ffmpeg -f md5 of the decoded stream): C 3015f0f5 == prod 005 3015f0f5; NEG prod 008 be0e8a9b.
  Whole-file md5 differs (container metadata), decoded frames identical.
- 19:34Z crash cause: in-place lm.py put of s2_gate.sh while the window ran the old file (bash reads by offset) -> ERR-143838.
  Fix: s2_gate.sh 9c424588 runs from a snapshot copy (run/), S2_GATE_DRY=1 (fake devcomfy/sr4k, real verdict);
  uploads only via .new + mv. s2_dry_all.sh -> S2_DRY_ALL PASS (bash -n + NEG, DRY short PASS, DRY full to last line,
  SNAP_POS finishes after in-place overwrite, SNAP_NEG without snapshot -> syntax error). s2_verdict.py e5915d91.
- Prod untouched (19:46Z): sr4k dd72095f, cmp50_video 7fe4debd, prod __init__ 29933469, no prores_async.py, /dev/shm/cmp50sr empty.
- D1 ready (stage = gate-tested files): VFSET_ARGS="1970 200 200 0" /data/ep01/ops4k/S2/d1/s2_deploy.sh 1 --async
  (lead runs it; --tail4n1 NOT GPU-gated). Next: short reports.

- D1 both cards (lead decides/runs): card 1 then card 0, each `VFSET_ARGS="1970 200 200 0" .../d1/s2_deploy.sh N --async`
  (2nd run sees files already new -> only restart comfyui@0 + switch g0). Rollback: R0 dir FIRST, then R1 dir
  (R1 first would make R0 refuse: md5 no longer the installed one). Only card 1 deployed -> R1 alone.
- 19:50Z lead runs D1 g1 (VFSET_SKIP=1, --bg, unit s2-d1-g1-20261208T194622Z); g0 only after the 1st async g1 shot.
  Post-check prepared: /data/ep01/ops4k/S2/s2_postcheck.py 019e4342 (read-only; RSS trend in postcheck_rss.tsv):
  run `python3 -B /data/ep01/ops4k/S2/s2_postcheck.py --since 2026-12-08T19:46:22Z`. Tested: async path on the gate dir
  -> OK + VERIFY PASS; NEG (ENCODE_FAILED, no sr.mov) -> WARN + VERIFY FAIL; real now -> WARN no async shot yet.
