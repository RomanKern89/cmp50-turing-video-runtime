<!-- saved by main agent from transcript of k1v1-kernel, message 2026-12-08T19:37:51.069Z (subagents may not write REPORT files: hook) -->

## V1 — SeedVR2 VAE copies and lifetime stress (updated with the window)

**Stress test, ST4 (current runtime) and ST5 (v5): ALL_PASS, 20/20 each (25.6 / 25.3 s, peak 2.56 GB)**
- Shapes: taps 512→512 128x128, taps 128→128 1024x1024, head 256→256 512x512, buf 256→256 256x256 z4.
- P0 determinism: PASS.
- P1 lifetime ×200: 0 mismatches. Junk landed in a freed input block in 200/200 repetitions on every shape, so buffer reuse really was exercised.
- P3 side stream waits, then overwrites: 0/10 mismatches.
- N1 side stream overwrites before sync: 10/10 detected.
- P2 / P2b ring checks: 0/24.
- N2 owner writes after the push: 23/24 detected; N3 comparator: PASS.

**A/B on 25 frames of shot 040 (2560x1440, tile 1024): V1_AB_CORE ALL_PASS, 8/8, 180.5 s**

| Measure | A (prod) | B (V1) |
|---|---|---|
| encode time | 20.66 s | 20.38 s (B/A 0.986) |
| decode time | 51.08 s | 50.14 s (B/A 0.982) |
| encode peak | 7.220 GB | 7.220 GB |
| decode peak | 11.835 GB | 11.296 GB (−0.54 GB, −4.6 %) |

- G1 / G2: encode latent and decoded image are bit-exact.
- G3: peak memory of B is not higher.
- G4: TVE counters are equal and match `p_ab1024.log` (encode taps 840 / buf 336; decode taps 2400 / buf 312 / shape 150; 0 errors).
- G5: B really used the V1 path (own pushes: 840 encode, 3390 decode).
- C1: A decoded twice computed both times, 10.04 / 10.04 s with equal counters.
- N1: writing a kept buffer after the push is detected (max abs 0.238; 19.5M of 55.3M elements differ).
- The V1 decode of 2 latent frames: 9.78 s against 10.04 s, peak 9.915 against 10.454 GB.

**G6 (check before deploying): PASS**
- V1 with the v5 runtime equals A on encode and decode.
- Counters are equal, and the only kernel launched is `tve5c_conv3x3_e`, 3888 times.
- Time: encode 20.42 s, decode 50.06 s. Whole V1 run 251.6 s, peak 11.30 GB.

**Effect**
- Decode peak is 0.54 GB lower. Time saved is about 1.2 s per 25 frames, roughly 3 s on a median 63-frame shot. That is from a single run; repeat noise on the 2-frame decode was 0.00 s.

**Earlier CPU checks, unchanged**
- `v1_cpu` 25/25; stress `--cpu-dry` 16/16 on both runtimes.
- Patch anchor negative controls: anchor found 0 or 2 times → exit 1.
- The ComfyUI node cache does not affect this gate: modules are called directly.

**Not done:** D1 (installing V1 and v5 on dev, then prod) is your decision.

I wrote the 20-minute checkpoint to `tve/wp/K1/CHECKPOINT.md` and the project memory.

Files are in `G:/PearlCoin/cmp50-studio/tve/wp/K1/` (server copies in `/data/ep01/ops4k/K1/`):
- `gate_win1/` (window logs)
- `k1_hostcost.py`
- `k1_hostcost_abl.py`
- `k1_hostcost_neg.py`
- `k1_vaehdr.py`
- `hostcost_pc.out`, `hostcost_abl_pc.out`, `hostcost_neg_pc.out`
- `vaehdr.out`
- `prod_sr4k.out`
- `CHECKPOINT.md`
