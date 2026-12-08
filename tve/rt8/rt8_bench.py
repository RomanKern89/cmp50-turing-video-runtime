# -*- coding: utf-8 -*-
"""RT8 microbench: is an own int8 IMMA kernel worth it for the SeedVR2 7B DiT on CMP 50HX (sm_75)?

Runs INSIDE one gpuwin window (CUDA_VISIBLE_DEVICES = one card). Phases:
  peak   R0: rt8_peak.cubin, IMMA m8n8k16 s8 and HMMA m16n8k8 f16/f32 with operands in registers; self-check (ones mode
         must give exactly 16*iters / 8*iters in every accumulator), then sustained TOPS with hashed operands
  gemm   the 4 vid GEMM shapes of one DiT block at the prod chunk (86400 tokens; MLP in 8192-token chunks) + txt qkv:
         fp16 F.linear (cuBLAS HMMA), torch._int_mm (cuBLASLt, int32 out), ck pure GEMM of the current path
         (cutlass_turing_int8_dequant or cublas_gemm_int8 + dequantize_int8_linear), ck activation quantizer alone,
         and the full current call torch.ops.comfy_kitchen.int8_linear (= what ComfyUI's Linear runs), real weights
  epi    integer-exactness and epilogue formula: cuBLASLt int32 == torch._int_mm bit for bit; which fp32 formula
         reproduces ck's fp16 output bit for bit; negative control: one corrupted weight byte must change the output
  block  real ComfyUI NaMMSRTransformerBlock (blocks 0 and 1 of the 7B file, window and shifted window) at the prod
         chunk: CUDA-event time, torch.profiler kernel table by category, linear share by forward hooks (2nd method)
Telemetry: nvidia-smi single-shot queries every ~0.25 s in a thread (sm clock, power, power-cap flag), averaged per
phase. Every result line starts with "RT8 "; JSON summary -> $RT8_OUT/rt8_result.json (also partial on timeout).

  python rt8_bench.py [--phases peak,gemm,epi,block] [--budget 420] [--dry]
--dry: no CUDA; prints shapes, FLOPs, exact attention FLOPs of the prod windows and the kernel classifier self-test.
"""
import argparse
import ctypes
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RT8_OUT", HERE)
COMFY = "/opt/ai/ComfyUI"
MODEL = "/data/ai-models/hf/03_seedvr2/diffusion_models/seedvr2_7b_int8_convrot.safetensors"
CUBIN = os.path.join(HERE, "rt8_peak.cubin")
NC = 8  # accumulator chains per warp in rt8_peak.cu

# prod chunk: 21 pixel frames -> 6 latent frames; 2560x1440 -> latent 320x180 -> patch 2x2 -> 160x90 tokens
T_LAT, H_TOK, W_TOK, TXT = 6, 90, 160, 58
M_VID = T_LAT * H_TOK * W_TOK  # 86400
MLP_CHUNK = 8192  # SEEDVR2_MLP_CHUNK, comfy/ldm/seedvr/constants.py
D, D_MLP, D_QKV = 3072, 12288, 9216
SHAPES = [  # name, M, K, N, weight key (block 0 vid), times per block at the prod chunk
    ("qkv", M_VID, D, D_QKV, "attn.proj_qkv.vid", 1),
    ("attn_out", M_VID, D, D, "attn.proj_out.vid", 1),
    ("mlp_in", MLP_CHUNK, D, D_MLP, "mlp.vid.proj_in", M_VID / MLP_CHUNK),
    ("mlp_out", MLP_CHUNK, D_MLP, D, "mlp.vid.proj_out", M_VID / MLP_CHUNK),
    ("txt_qkv", TXT, D, D_QKV, "attn.proj_qkv.txt", 1),
]

RES = {"meta": {}, "peak": {}, "pcie": {}, "gemm": {}, "epi": {}, "block": {}, "gates": {}}


def say(*a):
    print("RT8", *a, flush=True)


def save():
    try:
        p = os.path.join(OUT, "rt8_result.json")
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(RES, f, indent=1, default=str)
        os.replace(p + ".tmp", p)
    except Exception as e:  # noqa: BLE001
        print("save failed", e)


# ------------------------------------------------------------------ kernel classifier (used by the profiler phase)
CATS = [
    ("attention", re.compile(r"fmha|attention|flash|softmax|efficient_attention|sdpa|mem_eff", re.I)),
    ("dequant", re.compile(r"dequantize_int8_linear|dequant_kernel|dequantize_int8", re.I)),
    ("act_quant", re.compile(r"quantize|convrot|hadamard|rotat", re.I)),
    ("int8_gemm", re.compile(r"(gemm|cutlass|xmma|imma|i8816|igemm|i8i8|s8s8)", re.I)),
    ("norm_ada", re.compile(r"rms|norm|adaln|modul", re.I)),
    ("data_move", re.compile(r"index|gather|scatter|cat|copy|memcpy|memset|transpose|permute|contig|fill", re.I)),
    ("elementwise", re.compile(r"elementwise|vectorized|gelu|silu|mul|add|unrolled|reduce|rope|sin|cos", re.I)),
]
FP16_GEMM = re.compile(r"(h1688|s1688|hgemm|f16|fp16|half).*gemm|gemm.*(h1688|s1688|f16|half)|sm75_xmma_gemm_f16|turing_h", re.I)
INT8_HINT = re.compile(r"int8|i8|s8|signed char|imma|8816", re.I)


def classify(name):
    for cat, rx in CATS:
        if rx.search(name):
            if cat == "int8_gemm" and not INT8_HINT.search(name):
                return "fp16_gemm" if FP16_GEMM.search(name) or "gemm" in name.lower() else "other_gemm"
            return cat
    return "other"


def classifier_selftest():
    cases = {
        "void cutlass::Kernel2<cutlass::gemm::kernel::GemmUniversal<signed char, Sm75, ...>>": "int8_gemm",
        "sm75_xmma_gemm_i8i8_i32_tn_n_tilesize128x128x64": "int8_gemm",
        "turing_i8816gemm_int8_256x128_ldg16_nn": "int8_gemm",
        "turing_fp16_s1688gemm_fp16_256x128_ldg8_f2f_tn": "fp16_gemm",
        "quantize_int8_rowwise_convrot64_kernel<__half>": "act_quant",
        "dequantize_int8_linear_kernel<__half>": "dequant",
        "fmha_cutlassF_f16_aligned_64x64_rf_sm75": "attention",
        "void at::native::index_select_kernel<c10::Half>": "data_move",
        "void at::native::vectorized_elementwise_kernel<4, GeluCUDAKernelImpl>": "elementwise",
        "rms_adaln_kernel<half>": "norm_ada",
    }
    bad = [(k, v, classify(k)) for k, v in cases.items() if classify(k) != v]
    return bad


# ------------------------------------------------------------------ telemetry
class Telem:
    """nvidia-smi single-shot queries in a thread; rows (t_mid, sm_mhz, mem_mhz, power_w, pwrcap, hwslow, temp, util)."""
    Q = ("clocks.sm,clocks.mem,power.draw,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,"
         "temperature.gpu,utilization.gpu")

    def __init__(self, sel, period=0.25):
        self.sel, self.period, self.rows, self.err = sel, period, [], None
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop_ev.is_set():
            t0 = time.time()
            try:
                r = subprocess.run(["nvidia-smi", "-i", self.sel, "--query-gpu=" + self.Q,
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                t1 = time.time()
                f = [x.strip() for x in r.stdout.strip().split(",")]
                if len(f) == 7:
                    def num(x):
                        try:
                            return float(x)
                        except ValueError:
                            return float("nan")
                    act = lambda x: 1.0 if x.lower().startswith("active") else 0.0  # noqa: E731
                    self.rows.append(((t0 + t1) / 2, num(f[0]), num(f[1]), num(f[2]), act(f[3]), act(f[4]),
                                      num(f[5]), num(f[6])))
                elif self.err is None:
                    self.err = (r.stdout + r.stderr)[:200]
            except Exception as e:  # noqa: BLE001
                self.err = repr(e)[:200]
            self.stop_ev.wait(max(0.0, self.period - (time.time() - t0)))

    def window(self, t0, t1):
        rs = [r for r in self.rows if t0 <= r[0] <= t1]
        if not rs:
            return {"n": 0}
        mean = lambda i: sum(r[i] for r in rs) / len(rs)  # noqa: E731
        return {"n": len(rs), "sm_mhz": round(mean(1)), "mem_mhz": round(mean(2)), "power_w": round(mean(3), 1),
                "power_max_w": round(max(r[3] for r in rs), 1), "pwrcap_frac": round(mean(4), 2),
                "hwslow_frac": round(mean(5), 2), "temp_c": round(mean(6)), "util": round(mean(7))}

    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=6)


# ------------------------------------------------------------------ dry run (CPU)
def _win(size, num, shifted):
    """Copy of comfy/ldm/seedvr/model.py make_720Pwindows_bysize / make_shifted_720Pwindows_bysize (lines 114-167),
    pure arithmetic so the dry run needs no CUDA; the GPU run checks equality with the real functions."""
    t, h, w = size
    rnt, rnh, rnw = num
    ceil = math.ceil
    scale = math.sqrt(45 * 80 / (h * w))
    rh, rw = round(h * scale), round(w * scale)
    wh, ww = ceil(rh / rnh), ceil(rw / rnw)
    wt = ceil(min(t, 30) / rnt)
    if not shifted:
        nt, nh, nw = ceil(t / wt), ceil(h / wh), ceil(w / ww)
        return [(slice(it * wt, min((it + 1) * wt, t)), slice(ih * wh, min((ih + 1) * wh, h)),
                 slice(iw * ww, min((iw + 1) * ww, w)))
                for iw in range(nw) if min((iw + 1) * ww, w) > iw * ww
                for ih in range(nh) if min((ih + 1) * wh, h) > ih * wh
                for it in range(nt) if min((it + 1) * wt, t) > it * wt]
    st, sh, sw = (0.5 if wt < t else 0, 0.5 if wh < h else 0, 0.5 if ww < w else 0)
    nt, nh, nw = ceil((t - st) / wt), ceil((h - sh) / wh), ceil((w - sw) / ww)
    nt, nh, nw = (nt + 1 if st > 0 else 1, nh + 1 if sh > 0 else 1, nw + 1 if sw > 0 else 1)
    return [(slice(max(int((it - st) * wt), 0), min(int((it - st + 1) * wt), t)),
             slice(max(int((ih - sh) * wh), 0), min(int((ih - sh + 1) * wh), h)),
             slice(max(int((iw - sw) * ww), 0), min(int((iw - sw + 1) * ww), w)))
            for iw in range(nw) if min(int((iw - sw + 1) * ww), w) > max(int((iw - sw) * ww), 0)
            for ih in range(nh) if min(int((ih - sh + 1) * wh), h) > max(int((ih - sh) * wh), 0)
            for it in range(nt) if min(int((it - st + 1) * wt), t) > max(int((it - st) * wt), 0)]


def attention_flops_exact(SM=None):
    """Exact QK^T+PV flops per block for the prod chunk, both window kinds. With SM (the imported ComfyUI seedvr
    model module) the real window functions are used and compared with the local copy."""
    out = {}
    for meth in ("720pwin_by_size_bysize", "720pswin_by_size_bysize"):
        sl = _win((T_LAT, H_TOK, W_TOK), (4, 3, 3), meth.startswith("720pswin"))
        if SM is not None:
            real = SM.get_window_op(meth)((T_LAT, H_TOK, W_TOK), (4, 3, 3))
            out[meth + "_copy_equal_real"] = (real == sl)
        lens = []
        for (st, sh, sw) in sl:
            n = (st.stop - st.start) * (sh.stop - sh.start) * (sw.stop - sw.start)
            lens.append(n)
        assert sum(lens) == M_VID, (meth, sum(lens))
        Ls = [n + TXT for n in lens]
        fl = sum(4.0 * L * L * D for L in Ls)  # 2*L*L*d for QK^T + 2*L*L*d for PV, all heads (d = 24*128)
        out[meth] = {"windows": len(lens), "L_min": min(Ls), "L_max": max(Ls), "L_mean": round(sum(Ls) / len(Ls), 1),
                     "runs": len(set(Ls)), "attn_tflop": round(fl / 1e12, 4)}
    return out


def dry():
    lin = sum(2.0 * m * k * n * rep for (_, m, k, n, _, rep) in SHAPES[:4])
    lin_txt = sum(2.0 * TXT * k * n for (_, m, k, n, _, _) in SHAPES[:4])
    say("DRY tokens/chunk vid %d txt %d; linear TOP/block vid %.3f txt %.5f; per chunk (36 blocks) %.1f TOP"
        % (M_VID, TXT, lin / 1e12, lin_txt / 1e12, 36 * lin / 1e12))
    for (nm, m, k, n, key, rep) in SHAPES:
        say("DRY shape %-8s M %6d K %5d N %5d x%.3f/block  %.3f TOP/call" % (nm, m, k, n, rep, 2.0 * m * k * n / 1e12))
    try:
        att = attention_flops_exact()
        for k, v in att.items():
            say("DRY attn", k, json.dumps(v))
        a = sum(v["attn_tflop"] for v in att.values() if isinstance(v, dict)) / 2
        say("DRY attn/linear flop ratio (mean of both window kinds): %.4f" % (a * 1e12 / lin))
        RES["meta"]["attn"] = att
    except Exception as e:  # noqa: BLE001
        say("DRY attn failed", repr(e)[:300])
    bad = classifier_selftest()
    say("DRY classifier selftest", "PASS" if not bad else "FAIL %s" % bad)
    RES["meta"]["dry"] = {"linear_top_block": lin / 1e12, "classifier_bad": bad}


# ------------------------------------------------------------------ CUDA helpers
def cuda_setup():
    import torch
    assert torch.cuda.is_available(), "no CUDA"
    assert torch.cuda.device_count() == 1, "expected exactly one visible card, got %d" % torch.cuda.device_count()
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    p = torch.cuda.get_device_properties(0)
    uuid = str(getattr(p, "uuid", ""))
    sel = ("GPU-" + uuid) if uuid and not uuid.startswith("GPU-") else (uuid or os.environ.get("GPUWIN_CARD", "0"))
    RES["meta"].update({"name": p.name, "cc": "%d.%d" % (p.major, p.minor), "sms": p.multi_processor_count,
                        "uuid": sel, "torch": torch.__version__, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "card": os.environ.get("GPUWIN_CARD")})
    say("GPU", json.dumps(RES["meta"]))
    return torch, dev, sel


def timed(torch, fn, min_s=1.0, max_iters=400, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    torch.cuda.synchronize()
    t1 = a.elapsed_time(b) / 1000.0
    n = int(max(3, min(max_iters, min_s / max(t1, 1e-6))))
    w0 = time.time()
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    w1 = time.time()
    return a.elapsed_time(b) / 1000.0 / n, n, w0, w1


# ------------------------------------------------------------------ phase: peak
class Cubin:
    def __init__(self, torch, path):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 6 + [
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        torch.zeros(1, device="cuda")
        self.data = open(path, "rb").read()
        self.mod = ctypes.c_void_p()
        self._ck(self.lib.cuModuleLoadData(ctypes.byref(self.mod), ctypes.c_char_p(self.data)), "load")

    def _ck(self, rc, what):
        if rc != 0:
            raise RuntimeError("cuda driver %s rc=%d" % (what, rc))

    def fn(self, name):
        f = ctypes.c_void_p()
        self._ck(self.lib.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), "getfn " + name)
        return f

    def launch(self, torch, f, grid, block, out_ptr, iters, seed, ones):
        p_out = ctypes.c_void_p(out_ptr)
        p_it = ctypes.c_int(iters)
        p_seed = ctypes.c_uint(seed)
        p_ones = ctypes.c_int(ones)
        args = (ctypes.c_void_p * 4)(ctypes.addressof(p_out), ctypes.addressof(p_it), ctypes.addressof(p_seed),
                                     ctypes.addressof(p_ones))
        stream = torch.cuda.current_stream().cuda_stream
        self._ck(self.lib.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, 0, ctypes.c_void_p(stream), args, None), "launch")


def phase_peak(torch, dev, tel):
    cb = Cubin(torch, CUBIN)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    block, bps = 256, 4  # 4 x 256 threads = 32 warps = the Turing per-SM maximum
    grid = sms * bps
    threads = grid * block
    for kind, name, per_thread, dtype, ones_val in (("imma", "rt8_imma_peak", NC * 2, torch.int32, 16),
                                                     ("hmma", "rt8_hmma_peak", NC * 4, torch.float32, 8)):
        f = cb.fn(name)
        out = torch.empty(threads * per_thread, dtype=dtype, device=dev)
        # self-check: ones, 1000 trips -> every accumulator == ones_val*1000
        out.fill_(-1)
        cb.launch(torch, f, grid, block, out.data_ptr(), 1000, 1, 1)
        torch.cuda.synchronize()
        exp = ones_val * 1000
        nbad = int((out != exp).sum().item())
        ok = nbad == 0
        RES["gates"]["R0_selfcheck_" + kind] = "PASS" if ok else "FAIL bad=%d" % nbad
        say("PEAK %s selfcheck ones iters=1000 expect %d: %s (first %s)" % (kind, exp, "PASS" if ok else "FAIL",
                                                                              out[:4].tolist()))
        # negative control of the self-check: 999 trips must NOT match 1000-trip expectation
        cb.launch(torch, f, grid, block, out.data_ptr(), 999, 1, 1)
        torch.cuda.synchronize()
        neg = int((out != exp).sum().item())
        RES["gates"]["R0_selfcheck_neg_" + kind] = "PASS" if neg == out.numel() else "FAIL matched=%d" % (out.numel() - neg)
        say("PEAK %s negative control iters=999 vs expect(1000): mismatches %d of %d -> %s"
            % (kind, neg, out.numel(), RES["gates"]["R0_selfcheck_neg_" + kind]))
        for mode, ones, dur in (("hashed", 0, 3.0), ("ones", 1, 1.5)):
            # calibrate iterations for ~120 ms launches
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            it0 = 2000  # ~0.3-0.6 s at the expected rates
            ev0.record()
            cb.launch(torch, f, grid, block, out.data_ptr(), it0, 7, ones)
            ev1.record()
            torch.cuda.synchronize()
            t = ev0.elapsed_time(ev1) / 1000.0
            iters = max(1000, int(it0 * 0.12 / max(t, 1e-6)))
            per = []
            w0 = time.time()
            while time.time() - w0 < dur:
                ev0.record()
                cb.launch(torch, f, grid, block, out.data_ptr(), iters, 7, ones)
                ev1.record()
                torch.cuda.synchronize()
                per.append(ev0.elapsed_time(ev1) / 1000.0)
            w1 = time.time()
            ops = 2048.0 * NC * iters * (threads // 32)
            tops = [ops / x / 1e12 for x in per]
            steady = sorted(tops[len(tops) // 2:])
            med = steady[len(steady) // 2]
            tw = tel.window(w0 + 0.5 * (w1 - w0), w1)
            per_clk = (med * 1e12) / (tw["sm_mhz"] * 1e6) / sms if tw.get("n") else float("nan")
            r = {"tops_steady_median": round(med, 2), "tops_first": round(tops[0], 2), "tops_max": round(max(tops), 2),
                 "launches": len(per), "iters": iters, "telem": tw, "ops_per_clk_per_sm": round(per_clk, 1)}
            RES["peak"]["%s_%s" % (kind, mode)] = r
            say("PEAK %s %-6s %.2f T(OP)S steady (first %.2f, max %.2f) at %s MHz %s W pwrcap %.2f -> %.0f ops/clk/SM"
                % (kind, mode, med, tops[0], max(tops), tw.get("sm_mhz"), tw.get("power_w"), tw.get("pwrcap_frac", -1),
                   per_clk))
        save()
        del out
    # spec check: TU102 2048 int8 / 1024 fp16 ops per clk per SM
    pi = RES["peak"].get("imma_hashed", {}).get("ops_per_clk_per_sm")
    ph = RES["peak"].get("hmma_hashed", {}).get("ops_per_clk_per_sm")
    say("PEAK ops/clk/SM imma %s (spec 2048), hmma %s (spec 1024 full-rate fp32 acc / 512 half-rate)" % (pi, ph))


# ------------------------------------------------------------------ phase: PCIe (weight streaming floor)
def phase_pcie(torch, dev, tel):
    """H2D / D2H copy rate from pinned and pageable host memory (P0: ~281 MB rx per frame during KSampler = DiT weights
    re-faulted from pinned host buffers by comfy_aimdo each chunk). Gives the time floor of that stream."""
    nb = 512 * 2 ** 20
    h_pin = torch.empty(nb, dtype=torch.uint8, pin_memory=True)
    h_pin.fill_(1)
    h_pag = torch.ones(nb, dtype=torch.uint8)
    d = torch.empty(nb, dtype=torch.uint8, device=dev)
    for name, fn in (("h2d_pinned", lambda: d.copy_(h_pin, non_blocking=True)),
                     ("d2h_pinned", lambda: h_pin.copy_(d, non_blocking=True)),
                     ("h2d_pageable", lambda: d.copy_(h_pag))):
        t, n, w0, w1 = timed(torch, fn, min_s=0.8, max_iters=40, warm=1)
        gbs = nb / t / 1e9
        RES.setdefault("pcie", {})[name] = {"GB_s": round(gbs, 2), "iters": n, "telem": tel.window(w0, w1)}
        say("PCIE %-12s %.2f GB/s (512 MiB x%d)" % (name, gbs, n))
    ok = int(d[::4096].sum().item()) == (nb // 4096)
    RES["gates"]["PCIE_copy_content"] = "PASS" if ok else "FAIL device copy content mismatch"
    r = RES["pcie"].get("h2d_pinned", {}).get("GB_s")
    if r:
        say("PCIE floor for re-streaming DiT weights: 6.6 GB per chunk (P0 490 MB/s x 13.4 s) / %.2f GB/s = %.2f s per "
            "chunk if not overlapped; all 8.33 GB = %.2f s" % (r, 6.6 / r, 8.33 / r))
    del h_pin, h_pag, d
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ weights
def load_block_tensors(torch, blocks):
    from safetensors import safe_open
    sd = {}
    with safe_open(MODEL, framework="pt", device="cpu") as f:
        for k in f.keys():
            for b in blocks:
                if k.startswith("blocks.%d." % b):
                    sd[k] = f.get_tensor(k)
    return sd


# ------------------------------------------------------------------ phase: gemm
def ck_modules():
    import comfy_kitchen  # noqa: F401
    from comfy_kitchen.backends import cuda as cb
    return cb


def phase_gemm(torch, dev, tel, sd):
    import torch.nn.functional as F
    cb = ck_modules()
    say("CK backend: cublaslt=%s ext=%s turing=%s turing_kernels=%s has_turing_int8=%s"
        % (getattr(cb, "_CUBLASLT_AVAILABLE", None), getattr(cb, "_EXT_AVAILABLE", None), cb._cuda_device_is_turing(0),
           cb._cuda_device_should_use_turing_kernels(0), hasattr(cb._C, "cutlass_turing_int8_dequant")))
    op = torch.ops.comfy_kitchen.int8_linear
    stream = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    W = cb._wrap_for_dlpack
    g = torch.Generator(device=dev).manual_seed(11)
    for (nm, m, k, n, key, rep) in SHAPES:
        w8 = sd["blocks.0.%s.weight" % key].to(dev).contiguous()
        ws = sd["blocks.0.%s.weight_scale" % key].to(dev).float().reshape(-1).contiguous()
        bkey = "blocks.0.%s.bias" % key
        bias = sd[bkey].to(dev).half().contiguous() if bkey in sd else None
        assert tuple(w8.shape) == (n, k), (nm, w8.shape)
        x16 = torch.randn(m, k, device=dev, dtype=torch.float16, generator=g)
        fl = 2.0 * m * k * n
        r = {"M": m, "K": k, "N": n, "per_block": rep, "bias": bias is not None}
        path_fused = cb._prefer_turing_fused_int8(m, n, k)
        fused_q = (k % 256 == 0 and 256 <= k <= cb._CONVROT_FUSED_MAX_K and cb._convrot_fused_shared_memory_fits(x16, k, 256))
        r["path"] = "cutlass_turing_int8_dequant" if path_fused else "cublas_gemm_int8+dequantize_int8_linear"
        r["quantizer"] = ("convrot64(fused)" if fused_q else
                          ("convrot(fused1)" if cb._should_use_convrot_fused_kernel(x16, k, 256) else "rotate_matmul+rowwise"))

        def rec(var, fn, min_s=1.0):
            t, nit, w0, w1 = timed(torch, fn, min_s=min_s)
            tw = tel.window(w0, w1)
            r[var] = {"ms": round(t * 1e3, 4), "tops": round(fl / t / 1e12, 2), "iters": nit, "telem": tw}
            say("GEMM %-8s %-10s %8.3f ms %7.2f T(OP)S  sm %s MHz %s W cap %.2f" % (
                nm, var, t * 1e3, fl / t / 1e12, tw.get("sm_mhz"), tw.get("power_w"), tw.get("pwrcap_frac", -1)))
            return t

        # 1 fp16 HMMA reference (cuBLAS), same shape, random fp16 weight (timing only)
        w16 = torch.randn(n, k, device=dev, dtype=torch.float16, generator=g)
        rec("fp16", lambda: F.linear(x16, w16))
        del w16
        # quantized activation exactly as the current path makes it
        if fused_q:
            xq, xs = cb.quantize_int8_rowwise_convrot64(x16, 256)
            qfn = lambda: cb.quantize_int8_rowwise_convrot64(x16, 256)  # noqa: E731
        elif cb._should_use_convrot_fused_kernel(x16, k, 256):
            xq, xs = cb.quantize_int8_rowwise_convrot(x16, 256)
            qfn = lambda: cb.quantize_int8_rowwise_convrot(x16, 256)  # noqa: E731
        else:
            h = cb._build_hadamard(256, device=dev, dtype=x16.dtype)
            xq, xs = cb.quantize_and_rotate_rowwise(x16, h, 256)
            qfn = lambda: cb.quantize_and_rotate_rowwise(x16, h, 256)  # noqa: E731
        rec("act_quant", qfn, min_s=0.6)
        # 2 torch._int_mm (cuBLASLt via torch), B = W^T column-major view
        try:
            if m > 16:
                rec("int_mm", lambda: torch._int_mm(xq, w8.t()))
        except Exception as e:  # noqa: BLE001
            r["int_mm"] = {"error": repr(e)[:200]}
            say("GEMM %s int_mm failed %s" % (nm, repr(e)[:160]))
        # 3 ck pure GEMM of the current path (pre-quantized input, preallocated outputs)
        out16 = torch.empty(m, n, device=dev, dtype=torch.float16)
        wsa = cb._int8_weight_scale_arg(ws.reshape(-1, 1).contiguous(), dev)  # [N,1] fp32 as ComfyUI passes it
        b_arg = bias if bias is not None else cb._empty_cuda_tensor(dev, torch.float16)
        if path_fused:
            def g_fused():
                ok = cb._C.cutlass_turing_int8_dequant(W(xq), W(w8), W(xs.reshape(-1)), W(wsa.reshape(-1)), W(b_arg),
                                                     W(out16), cb.DTYPE_TO_CODE[torch.float16], stream())
                return ok
            ok = g_fused()
            torch.cuda.synchronize()
            r["fused_used"] = bool(ok)
            if ok:
                rec("ck_gemm", g_fused)
        else:
            pk = cb._round_up(k, 16)
            pn = cb._round_up(n, cb._cublas_int8_n_alignment(xq))
            assert pk == k and pn == n, "padding needed - unexpected for DiT shapes"
            o32 = torch.empty(m, n, device=dev, dtype=torch.int32)
            wsp = cb.get_cublas_workspace()
            bias_v = cb._gemm_vector_arg(bias, dev, torch.float16) if bias is not None else cb._empty_cuda_tensor(dev, torch.float16)
            g32 = lambda: cb._C.cublas_gemm_int8(W(xq), W(w8), W(o32), W(wsp), stream())  # noqa: E731
            dq = lambda: cb._C.dequantize_int8_linear(W(o32), W(xs), W(wsa), W(bias_v), W(out16),  # noqa: E731
                                                      cb.DTYPE_TO_CODE[torch.float16], stream())
            rec("ck_gemm", g32)
            rec("ck_dequant", dq, min_s=0.6)
            del o32
        # 4 the full current call (exactly ComfyUI's entry: tensor/int8.py _handle_int8_linear_tensorwise)
        rec("ck_full", lambda: op(x16, w8, ws.reshape(-1, 1), bias, 1, True, 256))
        RES["gemm"][nm] = r
        save()
        del x16, xq, xs, out16, w8
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ phase: epilogue exactness
def phase_epi(torch, dev, sd):
    cb = ck_modules()
    op = torch.ops.comfy_kitchen.int8_linear
    W = cb._wrap_for_dlpack
    stream = torch.cuda.current_stream().cuda_stream
    g = torch.Generator(device=dev).manual_seed(5)
    m = 4096
    x = torch.randn(m, D, device=dev, dtype=torch.float16, generator=g)
    xq, xs = cb.quantize_int8_rowwise_convrot64(x, 256)
    xq2, xs2 = cb.quantize_int8_rowwise_convrot64(x, 256)
    RES["epi"]["quant_deterministic"] = bool(torch.equal(xq, xq2) and torch.equal(xs, xs2))
    say("EPI activation quantizer deterministic (two calls bit-equal): %s" % RES["epi"]["quant_deterministic"])

    def ulps(a, b):
        ai = a.view(torch.int16).int()
        bi = b.view(torch.int16).int()
        ai = torch.where(ai < 0, -32768 - ai, ai)
        bi = torch.where(bi < 0, -32768 - bi, bi)
        return (ai - bi).abs()

    for key, nm in (("attn.proj_qkv.vid", "fused"), ("mlp.vid.proj_in", "fused_bias"), ("attn.proj_out.vid", "cublas")):
        w8 = sd["blocks.0.%s.weight" % key].to(dev).contiguous()
        ws = sd["blocks.0.%s.weight_scale" % key].to(dev).float().reshape(-1)
        bkey = "blocks.0.%s.bias" % key
        bias = sd[bkey].to(dev).half() if bkey in sd else None
        n = w8.shape[0]
        y = op(x, w8, ws.reshape(-1, 1), bias, 1, True, 256)
        y2 = op(x, w8, ws.reshape(-1, 1), bias, 1, True, 256)
        r = {"n": n, "deterministic": bool(torch.equal(y, y2))}
        # integer reference: ck's cuBLASLt int32 GEMM; second independent method torch._int_mm; third: fp64 matmul
        # of the int8 values (exact: |acc| < 2^31 << 2^53)
        o32 = torch.empty(m, n, device=dev, dtype=torch.int32)
        cb._C.cublas_gemm_int8(W(xq), W(w8), W(o32), W(cb.get_cublas_workspace()), stream)
        torch.cuda.synchronize()
        acc = o32
        try:
            im = torch._int_mm(xq, w8.t())
            r["int32_equal_int_mm"] = bool(torch.equal(o32, im))
            del im
        except Exception as e:  # noqa: BLE001
            r["int32_equal_int_mm"] = "int_mm error %s" % repr(e)[:120]
        rows = slice(0, 256)
        ref64 = (xq[rows].double() @ w8.double().t())
        r["int32_equal_f64_rows0_255"] = bool(torch.equal(o32[rows].double(), ref64))
        del ref64
        ok_i = r["int32_equal_int_mm"] is True and r["int32_equal_f64_rows0_255"]
        RES["gates"]["INT_exact_%s" % nm] = "PASS" if ok_i else "FAIL int_mm %s f64 %s" % (
            r["int32_equal_int_mm"], r["int32_equal_f64_rows0_255"])
        say("EPI %s int32: cuBLASLt == torch._int_mm %s; == fp64 (rows 0-255) %s" % (
            nm, r["int32_equal_int_mm"], r["int32_equal_f64_rows0_255"]))
        a = acc.float()
        xs1 = xs.reshape(-1, 1)
        ws1 = ws.reshape(1, -1)
        cands = {
            "(acc*xs)*ws": (a * xs1) * ws1,
            "(acc*ws)*xs": (a * ws1) * xs1,
            "acc*(xs*ws)": a * (xs1 * ws1),
        }
        if bias is not None:
            bf = bias.float().reshape(1, -1)
            cands = {k2 + "+b": v + bf for k2, v in cands.items()}
            cands["addcmul(b,acc*xs,ws)"] = torch.addcmul(bf.expand_as(a), a * xs1, ws1)
            cands["addcmul(b,acc,xs*ws)"] = torch.addcmul(bf.expand_as(a), a, xs1 * ws1)
            cands["(acc*xs)*ws+b f64"] = ((acc.double() * xs1.double()) * ws1.double() + bf.double()).float()
        best = None
        for k2, v in cands.items():
            h = v.half()
            eq = float((h.view(torch.int16) == y.view(torch.int16)).float().mean().item())
            mu = int(ulps(h, y).max().item())
            r["cand " + k2] = {"bit_equal_frac": round(eq, 6), "max_ulp": mu}
            say("EPI %-6s %-26s bit-equal %.6f  max %d ulp" % (nm, k2, eq, mu))
            if best is None or eq > best[1]:
                best = (k2, eq, mu)
        r["best"] = best
        # negative control: one corrupted weight byte (row 7, col 100) must change output column 7 and only it
        w_bad = w8.clone()
        v0 = int(w_bad[7, 100].item())
        w_bad[7, 100] = v0 + 37 if v0 < 90 else v0 - 37
        y_bad = op(x, w_bad, ws.reshape(-1, 1), bias, 1, True, 256)
        diff = (y_bad.view(torch.int16) != y.view(torch.int16))
        cols = torch.nonzero(diff.any(0)).flatten().tolist()
        rows = int(diff[:, 7].sum().item())
        ok = cols == [7] and rows > 0
        r["neg_corrupt_byte"] = {"changed_cols": cols[:10], "changed_rows_col7": rows, "ok": ok}
        RES["gates"]["NEG_corrupt_weight_" + nm] = "PASS" if ok else "FAIL cols=%s rows=%d" % (cols[:5], rows)
        say("EPI %s negative control (w[7,100] +-37): changed columns %s, rows in col 7: %d -> %s"
            % (nm, cols[:10], rows, RES["gates"]["NEG_corrupt_weight_" + nm]))
        RES["epi"][nm] = r
        save()
        del w8, w_bad, y, y2, y_bad, acc, o32, a, cands


# ------------------------------------------------------------------ phase: real DiT block
def phase_block(torch, dev, tel, sd):
    sys.path.insert(0, COMFY)
    import comfy.ops
    import comfy.quant_ops
    from comfy.ldm.seedvr import model as SM
    QT = comfy.quant_ops.QuantizedTensor
    disabled = comfy.ops.get_disabled_quant_formats(dev)
    say("BLOCK disabled quant formats on this device: %s" % sorted(disabled))
    try:
        att = attention_flops_exact(SM)
        RES["block"]["attn_windows"] = att
        eq = [k for k, v in att.items() if k.endswith("_copy_equal_real")]
        say("BLOCK window copy == ComfyUI window functions: %s" % {k: att[k] for k in eq})
    except Exception as e:  # noqa: BLE001
        say("BLOCK window check failed %s" % repr(e)[:200])
    ops = comfy.ops.mixed_precision_ops({}, torch.float16, disabled=disabled)
    blocks = []
    for i in (0, 1):
        meth = ["720pwin_by_size_bysize", "720pswin_by_size_bysize"][i % 2]
        blk = SM.NaMMSRTransformerBlock(
            vid_dim=D, txt_dim=D, emb_dim=6 * D, heads=24, head_dim=128, expand_ratio=4, norm=ops.RMSNorm,
            norm_eps=1e-5, ada=SM.AdaSingle, qk_bias=False, qk_norm=ops.RMSNorm, mlp_type="normal",
            shared_weights=False, rope_type="rope3d", rope_dim=64, is_last_layer=False, window=(4, 3, 3),
            window_method=meth, version=True, device=dev, dtype=torch.float16, operations=ops)
        pre = "blocks.%d." % i
        bsd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        missing, unexpected = blk.load_state_dict(bsd, strict=False)
        # like comfy/model_patcher.py (named_buffers -> buf.to(device_to)): buffers created without a device (RoPE
        # freqs, model.py 188) go to the GPU; window 1 (19:09Z) ran without this: 6.2 ms pageable HtoD per forward
        for mod in blk.modules():
            for bn, b in list(mod._buffers.items()):
                if b is not None and b.device.type != "cuda":
                    mod._buffers[bn] = b.to(dev)
        lin = [(nm, mod) for nm, mod in blk.named_modules() if isinstance(mod, ops.Linear)]
        nq = sum(1 for _, mod in lin if isinstance(mod.weight, QT))
        fpmm = [nm for nm, mod in lin if getattr(mod, "_full_precision_mm", False)]
        off = [nm for nm, p in list(blk.named_parameters()) + list(blk.named_buffers()) if p.device.type != "cuda"]
        say("BLOCK %d (%s): linears %d, quantized weights %d, full_precision_mm %s, missing %s, unexpected %s, "
            "not on cuda %s" % (i, meth, len(lin), nq, fpmm, list(missing)[:6], list(unexpected)[:6], off[:6]))
        RES["block"]["load_%d" % i] = {"linears": len(lin), "quantized": nq, "fpmm": fpmm, "not_cuda": off,
                                       "missing": list(missing), "unexpected": list(unexpected)}
        RES["gates"]["LOAD_block%d" % i] = ("PASS" if (nq == len(lin) == 8 and not fpmm and not off and not unexpected)
                                           else "FAIL lin %d q %d fpmm %s off %s unexp %s" % (
                                               len(lin), nq, fpmm[:3], off[:3], list(unexpected)[:3]))
        blocks.append((i, meth, blk, lin))
    g = torch.Generator(device=dev).manual_seed(3)
    vid = torch.randn(M_VID, D, device=dev, dtype=torch.float16, generator=g)
    txt = torch.randn(TXT, D, device=dev, dtype=torch.float16, generator=g)
    emb = (torch.randn(1, 6 * D, device=dev, dtype=torch.float16, generator=g) * 0.1)
    vid_shape = torch.tensor([[T_LAT, H_TOK, W_TOK]], device=dev, dtype=torch.long)
    txt_shape = torch.tensor([[TXT]], device=dev, dtype=torch.long)
    cache = SM.Cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for (i, meth, blk, lin) in blocks:
            fwd = lambda: blk(vid=vid, txt=txt, vid_shape=vid_shape, txt_shape=txt_shape, emb=emb, cache=cache)  # noqa: E731
            o = fwd()
            fin = bool(torch.isfinite(o[0]).all().item())
            t, nit, w0, w1 = timed(torch, fwd, min_s=1.2, max_iters=6, warm=1)
            tw = tel.window(w0, w1)
            r = {"ms": round(t * 1e3, 2), "iters": nit, "finite": fin, "telem": tw}
            say("BLOCK %d forward %.1f ms (x%d) finite=%s  sm %s MHz %s W cap %.2f" % (
                i, t * 1e3, nit, fin, tw.get("sm_mhz"), tw.get("power_w"), tw.get("pwrcap_frac", -1)))
            # method 2: linear time by forward hooks with CUDA events (same stream, no syncs inside)
            evs = []

            def pre_hook(mod, inp, _nm=None):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                mod._rt8_e0 = e

            def post_hook(mod, inp, out):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                evs.append((mod._rt8_name, mod._rt8_e0, e))
            hs = []
            for nm, mod in lin:
                mod._rt8_name = nm
                hs.append(mod.register_forward_pre_hook(pre_hook))
                hs.append(mod.register_forward_hook(post_hook))
            a0, a1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a0.record()
            fwd()
            a1.record()
            torch.cuda.synchronize()
            for hh in hs:
                hh.remove()
            tot = a0.elapsed_time(a1)
            per = {}
            for nm, e0, e1 in evs:
                per[nm] = per.get(nm, 0.0) + e0.elapsed_time(e1)
            lin_ms = sum(per.values())
            r["hooks_total_ms"] = round(tot, 2)
            r["hooks_linear_ms"] = round(lin_ms, 2)
            r["hooks_linear_share"] = round(lin_ms / tot, 4)
            r["hooks_per_linear_ms"] = {k: round(v, 2) for k, v in sorted(per.items(), key=lambda kv: -kv[1])}
            say("BLOCK %d hooks: total %.1f ms, linear layers %.1f ms = %.1f %%  (%s)" % (
                i, tot, lin_ms, 100 * lin_ms / tot,
                ", ".join("%s %.1f" % (k, v) for k, v in sorted(per.items(), key=lambda kv: -kv[1])[:5])))
            # method 1: torch.profiler kernel table
            try:
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    fwd()
                    torch.cuda.synchronize()
                rows = []
                for ev in prof.key_averages():
                    dt = getattr(ev, "device_time_total", None)
                    if dt is None:
                        dt = getattr(ev, "cuda_time_total", 0)
                    if dt and dt > 0:
                        rows.append((ev.key, dt / 1000.0, ev.count))
                rows.sort(key=lambda x: -x[1])
                # drop host-side op aggregates (aten::*) - keep kernels
                krows = [x for x in rows if not x[0].startswith("aten::") and not x[0].startswith("cuda")]
                tot_k = sum(x[1] for x in krows)
                if tot_k <= 0:
                    raise RuntimeError("profiler returned no CUDA kernel events (CUPTI missing?)")
                cats, ncat = {}, {}
                for nm, ms, cnt in krows:
                    c = classify(nm)
                    cats[c] = cats.get(c, 0.0) + ms
                    ncat[c] = ncat.get(c, 0) + cnt
                r["prof_cats_launches"] = ncat
                htod = sum(ms for nm, ms, cnt in krows if "htod" in nm.lower())
                r["prof_htod_ms"] = round(htod, 3)
                RES["gates"]["NO_HTOD_block%d" % i] = ("PASS" if htod < 0.01 * tot_k else "FAIL") + " HtoD %.2f ms" % htod
                r["prof_kernel_ms"] = round(tot_k, 2)
                r["prof_cats_ms"] = {k: round(v, 2) for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}
                r["prof_top"] = [(nm[:200], round(ms, 3), cnt, classify(nm)) for nm, ms, cnt in krows[:40]]
                with open(os.path.join(OUT, "rt8_prof_block%d.txt" % i), "w", encoding="utf-8") as f:
                    for nm, ms, cnt in krows:
                        f.write("%10.3f ms %6d  %-12s %s\n" % (ms, cnt, classify(nm), nm))
                say("BLOCK %d profiler: kernels %.1f ms; by category: %s" % (
                    i, tot_k, ", ".join("%s %.1f (%.1f%%)" % (k, v, 100 * v / tot_k) for k, v in
                                        sorted(cats.items(), key=lambda kv: -kv[1]))))
                for nm, ms, cnt, c in r["prof_top"][:14]:
                    say("BLOCK %d   %8.2f ms x%-4d %-11s %s" % (i, ms, cnt, c, nm[:150]))
                # launch counts, not times (window 1 lesson): every linear call = one int8 GEMM launch; the only fp16
                # GEMMs allowed are the Hadamard rotations of the K=12288 inputs (quantize_and_rotate_rowwise fallback:
                # the fused convrot quantizer does not fit Turing shared memory at K=12288)
                by_mod = dict(lin)
                n_calls = len(evs)
                n_rot = sum(1 for nm, _, _ in evs if getattr(by_mod.get(nm), "in_features", 0) == D_MLP)
                n_i8, n_f16 = ncat.get("int8_gemm", 0), ncat.get("fp16_gemm", 0)
                path_ok = n_calls > 0 and n_i8 >= n_calls and n_f16 == n_rot
                RES["gates"]["PATH_int8_block%d" % i] = ("PASS" if path_ok else "FAIL") + (
                    " linear calls %d, int8 GEMM launches %d, fp16 GEMM launches %d (expected = K12288 calls %d)"
                    % (n_calls, n_i8, n_f16, n_rot))
            except Exception as e:  # noqa: BLE001
                r["prof_error"] = repr(e)[:300]
                RES["gates"]["PATH_int8_block%d" % i] = "NOT_CHECKED profiler failed"
                say("BLOCK %d profiler failed: %s" % (i, repr(e)[:200]))
            RES["block"]["block%d" % i] = r
            save()
    RES["block"]["peak_mem_mib"] = torch.cuda.max_memory_allocated() // 2 ** 20
    b0 = RES["block"].get("block0", {}).get("ms")
    b1 = RES["block"].get("block1", {}).get("ms")
    if b0 and b1:
        est = 18 * (b0 + b1) / 1000.0
        RES["block"]["dit_chunk_compute_est_s"] = round(est, 2)
        say("BLOCK estimate: 36 blocks at the prod chunk = 18*(%.1f+%.1f) ms = %.2f s compute (journal: 13.35-13.53 s per"
            " 6-latent chunk incl. everything)" % (b0, b1, est))


# ------------------------------------------------------------------ summary / decision
def summary():
    pk = RES["peak"].get("imma_hashed", {})
    imma_tops = pk.get("tops_steady_median")
    imma_clk = (pk.get("telem") or {}).get("sm_mhz")
    sms = RES["meta"].get("sms", 56)
    lines = []
    tot_ck, tot_full, tot_fl, tot_q = 0.0, 0.0, 0.0, 0.0
    for nm, r in RES["gemm"].items():
        if nm == "txt_qkv" or "ck_full" not in r:
            continue
        fl = 2.0 * r["M"] * r["K"] * r["N"]
        rep = r["per_block"]
        tot_fl += fl * rep
        tot_full += r["ck_full"]["ms"] / 1e3 * rep
        tot_q += r.get("act_quant", {}).get("ms", 0.0) / 1e3 * rep
        g = r.get("ck_gemm", {})
        # the GEMM part a custom kernel would replace: fused CUTLASS kernel, or cuBLASLt int32 GEMM + dequant kernel
        gp_ms = g.get("ms", float("nan")) + r.get("ck_dequant", {}).get("ms", 0.0)
        r["ck_gemm_path"] = {"ms": round(gp_ms, 4), "tops": round(fl / (gp_ms / 1e3) / 1e12, 2),
                             "telem": g.get("telem", {})}
        tot_ck += gp_ms / 1e3 * rep
        for var in ("ck_gemm", "ck_gemm_path", "ck_full", "int_mm", "fp16"):
            v = r.get(var)
            if not v or "tops" not in v:
                continue
            raw = v["tops"] / imma_tops if imma_tops else float("nan")
            clk = (v.get("telem") or {}).get("sm_mhz")
            norm = (v["tops"] / (imma_tops * clk / imma_clk)) if (imma_tops and clk and imma_clk) else float("nan")
            v["frac_imma_raw"] = round(raw, 3)
            v["frac_imma_clock_norm"] = round(norm, 3)
            lines.append("%-8s %-9s %7.2f T(OP)S  %5.1f %% of IMMA peak (raw), %5.1f %% at equal clock" % (
                nm, var, v["tops"], 100 * raw, 100 * norm))
    for ln in lines:
        say("SUM", ln)
    if tot_full > 0 and imma_tops:
        gw = tot_fl / tot_ck / 1e12
        RES["meta"]["block_gemm"] = {"flop_top": round(tot_fl / 1e12, 3), "ck_gemm_path_s": round(tot_ck, 4),
                                     "act_quant_s": round(tot_q, 4), "ck_full_s": round(tot_full, 4),
                                     "gemm_path_tops_weighted": round(gw, 2),
                                     "full_tops_weighted": round(tot_fl / tot_full / 1e12, 2),
                                     "gemm_path_frac_imma_raw": round(gw / imma_tops, 3)}
        say("SUM per block (vid, 4 GEMMs at prod shapes): %.3f TOP; GEMM path %.1f ms (%.1f TOPS weighted = %.1f %% of "
            "IMMA peak %.1f TOPS at %s MHz); act quant %.1f ms; full ck call %.1f ms (%.1f TOPS)"
            % (tot_fl / 1e12, tot_ck * 1e3, gw, 100 * gw / imma_tops, imma_tops, imma_clk, tot_q * 1e3,
               tot_full * 1e3, tot_fl / tot_full / 1e12))
        RES["gates"]["DECISION_rule60"] = ("INFO gemm path %.1f %% of IMMA peak (raw): %s" % (
            100 * gw / imma_tops, "BELOW 60 % -> own kernel allowed by rule" if gw / imma_tops < 0.6 else
            "AT/ABOVE 60 % -> no own kernel"))
    save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phases", default="peak,pcie,gemm,epi,block")
    ap.add_argument("--budget", type=int, default=420)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    RES["meta"]["start"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if a.dry:
        dry()
        save()
        say("DONE dry")
        return 0

    def on_alarm(sig, frm):
        raise TimeoutError("RT8 budget %d s exhausted" % a.budget)
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(a.budget)
    rc = 0
    tel = None
    try:
        torch, dev, sel = cuda_setup()
        tel = Telem(sel)
        time.sleep(1.0)
        if not tel.rows and os.environ.get("GPUWIN_CARD"):
            say("TELEM by uuid failed (%s), falling back to index %s" % (tel.err, os.environ["GPUWIN_CARD"]))
            tel.stop()
            tel = Telem(os.environ["GPUWIN_CARD"])
            time.sleep(1.0)
        say("TELEM first rows %s err %s" % (tel.rows[:1], tel.err))
        RES["gates"]["TELEM_rows"] = "PASS" if tel.rows else "FAIL no telemetry rows (%s)" % tel.err
        ph = a.phases.split(",")
        sd = None
        if any(p in ph for p in ("gemm", "epi", "block")):
            t0 = time.time()
            sd = load_block_tensors(torch, (0, 1))
            say("weights blocks 0,1 loaded: %d tensors in %.1f s" % (len(sd), time.time() - t0))
        # each phase isolated: a failure in one is recorded and the next still runs (one window, no reruns)
        for name, fn in (("peak", lambda: phase_peak(torch, dev, tel)), ("pcie", lambda: phase_pcie(torch, dev, tel)),
                         ("gemm", lambda: phase_gemm(torch, dev, tel, sd)),
                         ("epi", lambda: phase_epi(torch, dev, sd)), ("block", lambda: phase_block(torch, dev, tel, sd))):
            if name not in ph:
                continue
            t0 = time.time()
            try:
                fn()
                RES["meta"]["phase_%s_s" % name] = round(time.time() - t0, 1)
                say("PHASE %s done in %.1f s" % (name, time.time() - t0))
            except TimeoutError:
                raise
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                RES["gates"]["PHASE_" + name] = "FAIL %s" % repr(e)[:200]
                say("PHASE %s ERROR %s" % (name, repr(e)[:300]))
                rc = 2
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            save()
        summary()
    except TimeoutError as e:
        say("TIMEOUT", e)
        rc = 3
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        say("ERROR", repr(e)[:300])
        rc = 2
    finally:
        signal.alarm(0)
        if tel is not None:
            tel.stop()
            RES["meta"]["telem_rows"] = len(tel.rows)
            RES["meta"]["telem_err"] = tel.err
            try:
                with open(os.path.join(OUT, "rt8_telem.tsv"), "w") as f:
                    for row in tel.rows:
                        f.write("\t".join("%.3f" % x for x in row) + "\n")
            except Exception:  # noqa: BLE001
                pass
        RES["meta"]["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        save()
    for k, v in RES["gates"].items():
        say("GATE %-32s %s" % (k, v))
    fails = [k for k, v in RES["gates"].items() if str(v).startswith("FAIL")]  # INFO / NOT_CHECKED are not failures
    say("DONE rc=%d gates=%d fails=%s" % (rc, len(RES["gates"]), fails))
    return rc if rc else (4 if fails else 0)


if __name__ == "__main__":
    sys.exit(main())
