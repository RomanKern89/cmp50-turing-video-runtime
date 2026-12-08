<!-- saved by main agent from transcript of wave1-reports, message 2026-12-08T18:58:43.487Z (subagents may not write REPORT files: hook) -->

## R1a: sharpness pulse from RIFE ×3

**Metric** (`G:/Multfilm/_analysis/rife/sharp_pulse.py`, md5 0c86493f):
- Each frame gets the variance of the 3×3 Laplacian of luma.
- A3 is the period-3 amplitude of that series after local normalization.
- The noise floor is the median amplitude at other frequencies.

**Results** (`tve/wp/R1a/pulse.txt` 3938866f…, `pulse.json` 48e49917…):

| Master | A3 | Floor | Blur 0.7 control | Real-only (floor) | Interpolated/real sharpness | Equivalent σ, px |
|---|---|---|---|---|---|---|
| 029 (720p) | 4.96 % | 0.07 | 73.64 | 0.37 (0.27) | 0.929 | 0.32 |
| 037 (720p) | 7.36 | 0.12 | 68.09 | 0.74 (0.47) | 0.908 | 0.33 |
| 040 (720p) | 11.45 | 0.17 | 64.29 | 0.26 (0.34) | 0.845 | 0.36 |
| 084 (720p) | 9.02 | 0.12 | 60.88 | 0.43 (0.47) | 0.879 | 0.34 |
| 001 (4K) | 13.20 | 0.19 | 63.94 | 1.43 (0.78) | 0.822 | 0.37 |
| 002 (4K) | 13.63 | 0.18 | 71.37 | 0.27 (0.36) | 0.828 | 0.36 |
| 003 (4K) | 19.39 | 0.36 | 61.62 | 2.46 (1.56) | 0.757 | 0.40 |
| 004 (4K) | 21.02 | 0.33 | 62.42 | 1.48 (1.19) | 0.739 | 0.41 |
| 005 (4K) | 11.35 | 0.22 | 68.34 | 1.25 (0.80) | 0.853 | 0.35 |

**Checks:**
- **4K frame counts:** 196/187/154/160/151 = 3(L−1)+1 for windows 66/63/52/54/51, so the 1-real + 2-interpolated pattern holds.
- **Controls:**
  - blurring every 3rd real frame by σ 0.7 gives A3 61–74 %, so the metric sees the effect;
  - real frames alone give 0.26–2.46 %, which is at the noise floor.
- **Blur sweep:** σ 0.3/0.5/0.7/1.0 gives 0.95–2.84 / 35–44 / 61–74 / 78–89 %. A3 without normalization agrees within about 1 point.
- **Phase check:** PSNR against the Wan source confirms that phase 0 frames are the originals.
  - 040: 56.11 dB over 81 pairs (min 54.61), against 24.76 and 20.80 dB for the other phases.
  - 029: 62.93 dB (min 61.88), against 40.82 and 33.77 dB.
- **1:1 crop of 004 frames 90/91/92** (`view/004_f90-92_crop*.png`): the interpolated frames are visibly softer at the curl edges on stills.
- **Possible cause, not tested:** the pulse is stronger in 4K. One possible reason is that at 4K, RIFE has to reproduce the fine detail SeedVR2 adds to the real frames.

**Recommendation on R1b:** all five 4K masters are above the top of the 5–10 % action threshold (11.4–21.0 %). The 720p masters straddle it (5.0–11.5 %). So R1b is worth running. Use A3 as the acceptance metric:
- target below 5 %;
- the real-only control must stay at the floor;
- the blur 0.7 control must still be detected.

Before deciding, watch it at 60 fps 1:1 in motion. That view has not been done.

**Not verified:**
- whether the pulse is visible in motion at 60 fps;
- the perceptual threshold for A3;
- how A3 depends on scene type (only 9 masters measured).

---

