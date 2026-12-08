<!-- saved by main agent from transcript of s1s2-pipeline, message 2026-12-08T19:46:36.940Z (subagents may not write REPORT files: hook) -->

That window has already finished: `S2_GATE_FINAL PASS` 11/11, 4.70 card-min, no Xid errors. Full report is in my previous message. Below are the deploy (D1) and rollback commands for your decision. I have not run anything.

## Deploy: card 1 first, then card 0 (as root on lmserver)
```
VFSET_ARGS="1970 200 200 0" /data/ep01/ops4k/S2/d1/s2_deploy.sh 1 --async
# wait for exit 0; it prints the rollback dir, R1 = /data/ep01/ops4k/rollback_<TS>_s2
VFSET_ARGS="1970 200 200 0" /data/ep01/ops4k/S2/d1/s2_deploy.sh 0 --async
# prints R0
```
What each run does:
1. Pauses gN and waits for its current shot to finish.
2. Backs up the old files to `rollback_<TS>_s2`.
3. Swaps the files in atomically:
   - `sr4k.py` → `M/sr4k.py`, shared by both workers
   - `prores_async.py` and `__init__.py` → `/opt/ai/ComfyUI/custom_nodes/cmp50_turing`
4. Restarts `comfyui@N` and checks that its environment is unchanged and `Cmp50ProResRaw` is registered.
5. Runs `vfset 1970 200 200 0` on both cards, the same as `prod4k.sh restart()` does.
6. Sets `M/sr4k_master.gN=async`, unpauses, then waits for the first new gN shot and runs `verify_masters` on it.

It blocks until that first shot is checked, so allow one shot's time (about 4–6 min). Exit codes: 7 means the first shot was bad; 6 means it failed and put the old files back.

On the second run (card 0) the files are already the new ones. It reports them as "already deployed" and only restarts `comfyui@0` and sets the g0 switch.

Between the two runs, g0 picks up the new `sr4k.py` on its next shot. With its switch unset it stays sync with tail 4, so its output is the same as before. That is confirmed offline and by the gate's match with the prod master.

Do not set `sr4k_master.g0` by hand before the card 0 deploy. Until `comfyui@0` restarts, it does not have the node loaded, and the shot would fail.

Leave out `--tail4n1`: S1.2 has not been through a GPU gate.

## Rollback
```
VFSET_ARGS="1970 200 200 0" /data/ep01/ops4k/S2/d1/s2_rollback.sh R0
VFSET_ARGS="1970 200 200 0" /data/ep01/ops4k/S2/d1/s2_rollback.sh R1
```
- Order matters: R0 first, then R1. If R1 goes first, R0 refuses, because the files no longer have the md5 that R0's deploy installed.
- If only card 1 was deployed, run R1 alone.

Each rollback does the following:
1. Pauses both cards and waits until no `sr4kfin-*` finalizer is active (up to 900 s). The old `sr4k.py` doesn't know about those files and would render the shot again.
2. Restores the files and the switch values.
3. Restarts both `comfyui` workers and checks the node is no longer registered.
4. Runs vfset and unpauses.
5. Lists shots with `ENCODE_FAILED` or `finalize.json` and any raw dumps left in `/dev/shm/cmp50sr`. It deletes nothing; those are cleaned up by hand.

## How these scripts were checked
- The staged files (sr4k 44ba49a5, node 68578a49, `__init__` 097f3855) are exactly the ones the passed gate tested.
- D1 mock test: `S2_D1_MOCK PASS 17/17`. It covered a deploy on one card, a repeat deploy with the files already new, rollback, and the refusal cases.
- Neither script has been run on the real tree.
