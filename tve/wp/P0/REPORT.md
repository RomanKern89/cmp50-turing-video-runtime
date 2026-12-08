<!-- saved by main agent from transcript of wave1-reports, message 2026-12-08T18:58:43.487Z (subagents may not write REPORT files: hook) -->

## P0: passive per-node profile of the prod run (read-only)

**Data:**

| Collector | Span | Prompts | Complete shots |
|---|---|---|---|
| p0-prof → `raw_174053` | 17:40:53–18:26:34 | 18 | 16 (g0 8, g1 8) |
| p0-prof2 → `raw2_175208` | 17:52:08–18:42:49 | 16 | 14 (g0 8, g1 6) |
| dmon2 | 17:47:01–18:45:28 | 6452 samples | — |

- Both listeners logged `torch imported: False`, so they never touched the GPU. The union of the two runs is 20 shots.
- **VF/VF2:** g1 was paused 18:22:49–18:27:19 (before 024) and 18:32:07–18:41:38 (before 026). These are your test windows, not pipeline idle, and the 270.8 s and 571.0 s gaps are excluded from the between-shot statistics (the >30 s rule).
- Shot 024 is complete, with a 7B reload and a normal time. Shot 026 is not in the data: it started at 18:41:38 and the listener ended at 18:42:49.

**Gates** (`p0_analyze.py` 35e96149…, run via `p0_final.sh` → `tve/wp/P0/final/p0_final_run.txt`):
- **G1** (sum of node times = shot time ±5 %): `raw` PASS, worst deviation −1.28 % (011/g1). `raw2` PASS, −0.13 to −0.76 %.
- **G2** (VAE seconds per frame against 0.80 / 1.95 ±15 %): PASS on both runs.
  - `raw`: encode 0.813 (0.794–0.837), decode 2.069 (2.017–2.133).
  - `raw2`: encode 0.815 (0.800–0.835), decode 2.075 (2.035–2.128).
- **≥5 complete shots per card:** PASS (8/8 and 8/6).
- **Independent cross-checks:**
  - the history span matches ComfyUI's "Prompt executed" to 0.00 %;
  - the decode block from the journal matches the listener to +0.01 s;
  - KSampler start to the first "SeedVR2 prepared" line is 0.40 s;
  - the two listeners agree on 10 common shots to within 0.005 s per node.
- **Negative controls, on both runs:**
  - swapping encode and decode makes G2 FAIL (encode 2.07 / decode 0.81);
  - dropping a node makes G1 FAIL (−43 to −45 %);
  - a listener on the free port 8197 gets 11 connect errors and 0 events.

**Per-node table** (`raw2`, 14 shots, 909 window frames, 4241 s):

| Node | Share of shot | s/frame | GPU % | Power W | SM MHz | Power cap, % of time | ComfyUI CPU % |
|---|---|---|---|---|---|---|---|
| VAEDecodeTiled | 44.5 % | 2.075 | 99 | 216 | 1567 | 98 | 114 |
| VAEEncodeTiled | 17.5 % | 0.815 | 96 | 217 | 1621 | 98 | 120 |
| SaveVideo (ProRes) | 15.9 % | 0.740 | 1 | 85 | 1965 | 0 | 544 |
| KSampler (DiT 7B) | 12.6 % | 0.586 | 97 | 213 | 1700 | 95 | 107 |
| FrameInterpolate | 3.5 % | 0.162 | 66 | 175 | 1953 | 63 (g0 86 / g1 30) | 238 |
| SeedVR2PostProcessing | 2.8 % | 0.133 | 49 | 125 | 1965 | 0 | 547 |
| ImageScaleBy (lanczos, PIL on CPU) | 2.3 % | 0.110 | 0 | 82 | 1965 | 0 | 166 |
| SeedVR2Preprocess | 0.3 % | 0.012 | 0 | 82 | 1965 | 0 | 989 |
| GetVideoComponents | 0.2 % | 0.008 | 0 | 80 | 1965 | 0 | 356 |
| Gaps inside the prompt / client | 0.4 % / 0.1 % | — | — | — | — | — | — |

- **KSampler:** pure DiT steps are 12.2 % of shot time; the per-chunk overhead is 0.33 s per chunk.
- **Union of 20 shots:** decode 44.2 %, encode 17.4 %, SaveVideo 16.2 %, KSampler 12.5 %, interpolation 3.5 %, post-processing 2.9 %, upscale 2.4 %.
- **Power-limited nodes** (cap flag set in ≥50 % of samples): encode, KSampler, decode and interpolation. Together they are 78.0 % of shot time; over all node time the cap is on in 75.3 % of 4222 samples.
- **Median SM clock under the cap, g0 / g1:**
  - encode 1605 / 1650 MHz;
  - KSampler 1620 / 1710 MHz;
  - decode 1530 / 1590 MHz.
- **Uncapped stages and limits:** stages without the cap run at 1965 MHz. Temperatures are 46–66 °C; thermal and hardware slowdown are 0 %.
- **The power-cap counter is unusable:** it shows 0 % on every stage while the flag shows 95–98 %, so only the 1 Hz flag is used.
- **g1 is about 3 % faster than g0** for the same frames: on 63-frame shots g1 takes 288 s and g0 296–297 s. g1 runs about 5 °C cooler and holds a higher clock under the same 225 W cap. Shot 011 on g1 is the exception at 294.7 s.

**PCIe** (dmon, rx = host→GPU, tx = GPU→host):

| Node | rx MB/s | tx MB/s | rx MB per frame | tx MB per frame |
|---|---|---|---|---|
| KSampler | 490 | 80 | 281.3 | 46.3 |
| SeedVR2PostProcessing | 721 | 516 | 95.0 | 69.5 |
| VAEEncodeTiled | 80 | 16 | 63.7 | 11.9 |
| VAEDecodeTiled | 14 | 24 | 29.2 | 51.2 |
| FrameInterpolate | 151 | 662 | 24.9 | 105.0 |

- Whole shot, over 14 shots: rx 472.5 MB/frame, tx 262.1 MB/frame.
- Per shot, rx ranges from 289 to 804 MB/frame. NVML samples a 20 ms window once per second, so per-shot totals are estimates; the 14-shot aggregate is the reliable figure.
- Average rx is 69–189 MB/s with peaks of 7.1 GB/s, so PCIe is not the bottleneck on average. 1 Hz sampling cannot show whether the bursts stall compute.

**What the "~13 s constant per shot" is made of:**
- **Regression intercepts:**
  - the listener union gives 0.4 s (1.1 s without disk-load shots);
  - the journal gives 3.2 s (23 shots without a disk load);
  - prod4k.log gives 5.8 s.
- **Independent recomputation** (`p0_se.py` daa05150… → `final/se_journal.txt`): the intercept has SE 5.9 s and a 95 % confidence interval of −9 to +15 s.
  - Window lengths cluster between 51 and 91 frames, so the regression cannot tell 13 s from 3 s.
  - Your model and ours differ by −3.3 / −1.4 / +1.7 s at 51 / 66 / 91 frames, which is below the 4.6 s noise.
- **Direct breakdown by node, which does not depend on extrapolation:** the truly fixed part is about 3–4 s per shot:
  - gaps between nodes 1.10 s;
  - KSampler start to chunk 1 staging 0.40 s;
  - client 0.37 s;
  - gap between shots 0.67 s;
  - plus KSampler's 0.33 s per chunk (2–4 chunks).
- **"65 s from got prompt to the first DiT chunk" is per-frame work, not a constant.** It averages 62.98 s (range 49.3–89.0):
  - upscale 7.12 s (lanczos ×2 on the CPU, 0.134 s/frame) plus 2.5 s of other pre-encode work;
  - VAE encode 52.89 s (0.817 s/frame);
  - 0.44 s to start the DiT.

  It correlates with window frames at r = 0.90.
- **7B disk reloads against the journal model:** 001 +7.4 s, 002 −1.4 s, 015 −2.9 s, 024 −6.7 s. Only the first shot of the pass is above the noise.

**Between shots:** the gap averages 0.67 s (0.56–0.78) and is 0.22 % of card time. The S1.1 polling change (deployed 17:49:05Z) cut the client lag from 1.67 s (n=4, 3 s polling) to 0.37 s (n=16, 0.5 s polling), saving about 1.3 s per shot (0.4 %).

**Inputs for decisions:**
- S2 (SaveVideo ≥8 %): met, at 15.9–16.4 %.
- D2 (DiT ≥20 %): not met, at 12.4–12.6 %.
- The power cap is the main limit on the GPU nodes, so the V/F work is aimed at the right thing.
- Two smaller CPU-side candidates:
  - moving the upscale to the GPU would save about 7 s per shot (2.3 %);
  - post-processing runs at 547 % CPU against 49 % GPU.
- Not checked as a quality issue: the upscale makes a uint8 round trip before SR.

**Not verified:**
- PCIe bursts at better than 1 s resolution;
- shot 026 and the effect of VF2 on later shots;
- the power picture on shots longer than 91 frames;
- the 1 Hz power-cap flag against a finer source.

---

