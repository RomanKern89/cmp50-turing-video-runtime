# K1+V1 checkpoint (executor k1v1-kernel, session-2) — 2026-12-08 ~19:45Z — GPU window done, post-window CPU analysis done

STATUS (lead STOP, limit): GPU gate done 19:14-19:19Z, K1 corr PASS / speed 37x101 x0.887 / K-2 no gain / V1+G6 PASS, follow-up отложен.

## GPU window K1V1 (run by the main agent): g0, gate_20261208T191405Z, 337 s, 5.65 card-min, Xid 0, K1V1_GATE SOME_FAIL (1)
Logs copied to wp/K1/gate_win1/ (gate, k1, st4, st5, v1, gpuwin).
- K1 correctness all PASS: R1 x3, D0/E1/E2/P1 80/80, E3 10/10, N1-N4 10/10, N5 ValueError + process alive, N6 RuntimeError.
- The one FAIL: S 128->128 kt1 37x101 +res (1.10 GFLOP/call): v4 16.9 TF, v5c 15.0 (x0.887) = 65.2 vs 73.5 us/call, +8.3 us
  host time per call. Other 9 shapes v5c/v4 0.990-1.007. K-2 table x0.94-0.99, x1.02-1.04 only 512->512 kt3.
- ST4/ST5 PASS; V1_AB_CORE ALL_PASS (dec peak 11.296 vs 11.835 GB); G6 PASS (V1 + v5 == A, kernels tve5c_conv3x3_e 3888).

## Post-window CPU analysis (no GPU) — numbers
- Prod tiles (vae.py sha ca1f7fdb == stage vae_a; sr4k.py tile 1024; 2560x1440): 6 tiles, latent 128x128 x2, 128x96, 68x128 x2,
  68x96. Smallest TVE launch: 512->512 at 68x96 latent, z=1 (taps path is per frame): 30.8 GFLOP kt1 / 92.4 GFLOP kt3
  (VAE header: decoder 512-ch convs only at x1/x2, 128-ch only at x8; encoder same mirrored) -> 28x the 37x101 call.
- Window direct: C (V1+v5) vs B (V1+v4 staged): enc 20.42 vs 20.38 s, dec 50.06 vs 50.14 s -> net -0.04 s per 25 frames.
- Launches: 3888 per 25 frames (enc 1176, dec 2712); prod shots 51-97 frames (median 63, 40 shots in logs) -> ~10-15k per shot;
  bound 15k x 8.3 us = 0.13 s per shot (~0.04 %) and hidden (every launch >= 0.5 ms GPU work).
- Host cost per call CPU (k1_hostcost.py, fake no-op launch, no CUDA): PC v4 22.0 / v5 29.3-30.1 / v5f 22.1 us;
  server (E5-2696 v3, prod running, noisy 6-26 %) v4 29.9 / v5 39.7-40.5 / v5f 25.8 us. Ablation: alignment loop 3.0-4.9,
  abspath lookup 1.4-2.7, guard (null ctx) 0.8-2.2, K-2 scoring 0.5-2.3, bias checks 0.5-1.2 us.
- v5f prototype (only in k1_hostcost.py; tve.py NOT changed): OR of pointers, raw-key lookup, no K-2 scoring at budget 0,
  bias cast only if needed, guard only if not current device. k1_hostcost_neg.py PC + server ALL_PASS: 216 launch records
  == v5, 7 misaligned cases same ValueError, self-controls fail as intended.
- md5: k1_hostcost.py 2d0ba97f1fc8c7c0df3c13159ecee50c, k1_hostcost_abl.py ac0f5010bc3ef965c5f9a58a6e58c28a,
  k1_hostcost_neg.py b5c9d9224a1e442415533c6c8253e8d2, k1_vaehdr.py b13de84fce69a1940d50e574789f6b45 (server copies same).

## Earlier (verified, unchanged)
- md5: tve_conv_v5.cu b901ce8a..., tve_conv_v5.cubin 2e4a84a164a2ba94ca1b4cbb9e9a509b, tve.py 187b01dc3aee520f679a2d9863302ab3,
  tve_bench5.py a90d14a30d7fb6b56d54e6a7cb8ba099, k1v1_gate.sh ea76234ee0956e82823d90ddf3a882d3, k1_ladder.sh 409a6933...,
  v1_ab.py f0ebf3c4e1739e950fec91771e4f884b, tve_install5.sh 9f80d47a..., tve_rollback5.sh 5d9e867a...

## Next
- Final message to the lead: K1/V1 reports as text + K-2 off + rt6 recommendation + host-cost answer.
- Ladder R0-R5 after the prod run: /data/ep01/ops4k/K1/k1_ladder.sh N [--take] (main agent). Deploy kit NOT applied.
