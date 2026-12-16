# -*- coding: utf-8 -*-
"""cmp50_turing — Turing (sm_75) runtime helpers for ComfyUI on CMP 50HX.

Turing has no BF16 tensor cores. ComfyUI runs BF16-native DiTs (MiniMax H3, ...) in FP32 there:
GEMMs on the FP32 pipe (~10.7 TFLOPS on CMP 50HX) instead of FP16 tensor cores (~65 TFLOPS).
Plain FP16 (ModelComputeDtype fp16) is fast but activations of such models leave the FP16 range
(|x| > 65504) and turn into inf/NaN.

Cmp50HalfSafe ("fp16-safe", module M1 of TURING-RUNTIME-PLAN.md), v2:
  * the model keeps its FP32 compute dtype: residual stream, norms, AdaLN modulation, final layer
    and reductions stay FP32;
  * inside every transformer block the attention and the MLP run in FP16 on tensor cores;
  * overflow handling is exact: every sub-block has a power-of-two scale s = 2^e. The sub-block
    input is divided by s before the FP16 GEMMs and the output is multiplied back by s (folded into
    the AdaLN gate). This is exact because the projections have no bias, q/k pass through RMSNorm
    (epsilon is divided by s^2) and the SwiGLU is evaluated in FP32 on the true values.
    When an FP16 result is not finite, e grows by 4 and the sub-block is recomputed; the exponents
    are remembered (user/cmp50_turing_scales.json) so later runs start with the right scale.
    If e reaches the limit the sub-block is computed in FP32 (counted as fallback).

Supported: MiniMax H3 (50 DiT blocks + token refiner). Other models pass through unchanged.
"""
import json
import logging
import os
import threading
import types

import torch

LOG = logging.getLogger("cmp50_turing")
E_STEP = 4
E_MAX = 16
_LOCK = threading.Lock()


def _scale_file():
    try:
        import folder_paths
        d = folder_paths.get_user_directory()
    except Exception:  # noqa: BLE001
        d = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(d, "cmp50_turing_scales.json")


def _load_scales():
    try:
        with open(_scale_file(), encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def _save_scales(table):
    p = _scale_file()
    with _LOCK:
        cur = _load_scales()
        for k, v in table.items():
            cur[k] = max(int(v), int(cur.get(k, 0)))
        tmp = "%s.%d.tmp" % (p, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cur, f, indent=0, sort_keys=True)
        os.replace(tmp, p)


class _State:
    def __init__(self, prefix):
        self.prefix = prefix
        self.exp = {k[len(prefix):]: v for k, v in _load_scales().items() if k.startswith(prefix)}
        self.calls = 0
        self.rescales = 0
        self.fallbacks = 0
        self.dirty = False

    def e(self, key):
        return self.exp.get(key, 0)

    def bump(self, key):
        self.exp[key] = self.e(key) + E_STEP
        self.rescales += 1
        self.dirty = True
        LOG.info("Cmp50HalfSafe: %s overflowed in FP16 -> scale 2^%d", key, self.exp[key])

    def flush(self):
        if self.dirty:
            _save_scales({self.prefix + k: v for k, v in self.exp.items()})
            self.dirty = False

    def report(self):
        scaled = sum(1 for v in self.exp.values() if v > 0)
        return "calls=%d rescales=%d fp32_fallbacks=%d scaled_subblocks=%d" % (self.calls, self.rescales, self.fallbacks, scaled)


def _finite(t):
    return bool(torch.isfinite(t).all())


class _RopeCache:
    """FP16 copy of the rope table. The model builds one table object per forward and hands the same
    object to every block, so identity (holding a reference) is a safe key: a new table never aliases."""

    def __init__(self):
        self.src = None
        self.val = None

    def get(self, r):
        if r is None or r.dtype == torch.float16:
            return r
        if r is not self.src:
            self.src = r
            self.val = r.to(torch.float16)
        return self.val


def _patch_h3(model_patcher, st, check_finite):
    import comfy.ldm.minimax.model as h3
    import comfy.model_management as mm

    dm = model_patcher.get_model_object("diffusion_model")
    rope_cache = _RopeCache()

    def attn_scaled(attn, h, s, rope16, transformer_options):
        """attention(h) / s, computed with FP16 GEMMs. h is FP32."""
        n = h.shape[0]
        x = (h * (1.0 / s)).to(torch.float16) if s != 1 else h.to(torch.float16)
        q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
        v = v.view(n, attn.heads, attn.head_dim)
        eps = attn.q_norm.eps / float(s * s)
        if rope16 is not None:
            q = q.view(1, n, attn.heads, attn.head_dim)
            k = k.view(1, n, attn.heads, attn.head_dim)
            qw = mm.cast_to(attn.q_norm.weight, device=x.device)
            kw = mm.cast_to(attn.k_norm.weight, device=x.device)
            rot = rope16.shape[-3] * 2
            h3.comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope16, qw, kw, epsilon=eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            qn, kn = attn.q_norm.eps, attn.k_norm.eps
            attn.q_norm.eps, attn.k_norm.eps = eps, attn.k_norm.eps / float(s * s)
            try:
                q = attn.q_norm(q.view(n, attn.heads, attn.head_dim))
                k = attn.k_norm(k.view(n, attn.heads, attn.head_dim))
            finally:
                attn.q_norm.eps, attn.k_norm.eps = qn, kn
        q = h3.AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = h3.AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = h3.AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        out = h3.optimized_attention(q, k, v, attn.heads, preferred_attention=attn.comfy_attention, mask=None,
                                     skip_reshape=True, transformer_options=transformer_options)
        return attn.out_proj(out.squeeze(0))

    def mlp_scaled(mlp, h, s, chunk=4096):
        """mlp(h) / s with FP16 GEMMs; SwiGLU on true values in FP32. h is FP32."""
        if s == 1:
            return mlp(h.to(torch.float16))
        a = mlp.fc1((h * (1.0 / s)).to(torch.float16))      # = fc1(h) / s   (no bias)
        half = a.shape[-1] // 2
        act = torch.empty(a.shape[0], half, dtype=torch.float16, device=a.device)
        for i in range(0, a.shape[0], chunk):
            g = a[i:i + chunk, :half].float() * s
            u = a[i:i + chunk, half:].float()                  # (u*s)/s
            act[i:i + chunk] = (torch.nn.functional.silu(g) * u).to(torch.float16)
        del a
        return mlp.fc2(act)                                    # = fc2(swiglu) / s

    def run_sub(key, fn32, fn16):
        """fn16(s) returns (output/s) in FP16; returns (out, s) or (out32, 1) on fallback."""
        st.calls += 1
        while True:
            e = st.e(key)
            s = 2 ** e
            out = fn16(s)
            if not check_finite or _finite(out):
                return out, s
            del out
            if e + E_STEP > E_MAX:
                st.fallbacks += 1
                return fn32(), 1
            st.bump(key)

    def dit_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        idx = self._cmp50_idx
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = h3._mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        if attention is None or attention is self.attn:
            rf16 = rope_cache.get(rope_freqs)
            a, s = run_sub("b%d.attn" % idx,
                           lambda: self.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options),
                           lambda s_: attn_scaled(self.attn, h, s_, rf16, transformer_options))
        else:
            a, s = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), 1
        del h
        x = h3._mod_gate(x, gate_msa if s == 1 else gate_msa * s, a, mod_segments)
        del a
        h = h3._mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        m, s = run_sub("b%d.mlp" % idx, lambda: self.mlp(h), lambda s_: mlp_scaled(self.mlp, h, s_))
        del h
        return h3._mod_gate(x, gate_mlp if s == 1 else gate_mlp * s, m, mod_segments)

    def refiner_forward(self, x, transformer_options={}):
        idx = self._cmp50_idx
        h = self.norm1(x)
        a, s = run_sub("r%d.attn" % idx, lambda: self.attn(h, transformer_options=transformer_options),
                       lambda s_: attn_scaled(self.attn, h, s_, None, transformer_options))
        x = a.to(x.dtype).mul_(s).add_(x)
        h = self.norm2(x)
        m, s = run_sub("r%d.mlp" % idx, lambda: self.mlp(h), lambda s_: mlp_scaled(self.mlp, h, s_))
        return m.to(x.dtype).mul_(s).add_(x)

    n = 0
    for i, blk in enumerate(dm.blocks):
        blk._cmp50_idx = i
        model_patcher.add_object_patch("diffusion_model.blocks.%d.forward" % i, types.MethodType(dit_forward, blk))
        n += 1
    tr = getattr(dm, "token_refiner", None)
    if tr is not None:
        for i, blk in enumerate(tr.blocks):
            blk._cmp50_idx = i
            model_patcher.add_object_patch("diffusion_model.token_refiner.blocks.%d.forward" % i,
                                           types.MethodType(refiner_forward, blk))
            n += 1
    return n


class Cmp50HalfSafe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["fp16-safe", "off", "fp16-noscale-test"], {"default": "fp16-safe",
                     "tooltip": "fp16-noscale-test = negative control: FP16 blocks without scaling or checks (expected to overflow)."}),
            "check_finite": ("BOOLEAN", {"default": True,
                                         "tooltip": "Check every FP16 sub-block output; rescale (exact power of two) on overflow."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "cmp50/turing"
    DESCRIPTION = "FP32 residual stream + FP16 tensor-core attention/MLP with exact power-of-two overflow scaling (MiniMax H3 on Turing)."

    def patch(self, model, mode, check_finite=True):
        if mode == "off":
            return (model,)
        m = model.clone()
        dm = m.get_model_object("diffusion_model")
        name = type(dm).__name__
        if name != "MiniMaxH3Model":
            LOG.warning("Cmp50HalfSafe: model %s is not supported, passing through unchanged", name)
            return (model,)
        st = _State("%s/%d/" % (name, len(dm.blocks)))
        if mode == "fp16-noscale-test":
            st.exp = {}
            st.flush = lambda: None
            check_finite = False
            LOG.warning("Cmp50HalfSafe: NEGATIVE CONTROL mode, FP16 blocks without scaling (results are expected to break)")
        n = _patch_h3(m, st, check_finite)
        prev_wrapper = m.model_options.get("model_function_wrapper")

        def step_wrapper(apply_model, args):
            r0, f0 = st.rescales, st.fallbacks
            if prev_wrapper is not None:
                out = prev_wrapper(apply_model, args)
            else:
                out = apply_model(args["input"], args["timestep"], **args["c"])
            st.flush()
            LOG.info("Cmp50HalfSafe %s step: %s (this step: +%d rescales, +%d fp32 fallbacks)", name, st.report(),
                     st.rescales - r0, st.fallbacks - f0)
            return out

        m.set_model_unet_function_wrapper(step_wrapper)
        LOG.info("Cmp50HalfSafe v2: patched %d blocks of %s; %d sub-blocks start scaled (table %s)",
                 n, name, sum(1 for v in st.exp.values() if v > 0), _scale_file())
        return (m,)


class Cmp50LatentDump:
    """Save every component of a (possibly nested, e.g. video+audio) latent to <output>/<prefix>.safetensors
    and log finiteness / statistics. Used for FP16-vs-FP32 regression checks."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "filename_prefix": ("STRING", {"default": "latents/dump"})}}

    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "dump"
    CATEGORY = "cmp50/turing"

    def dump(self, samples, filename_prefix):
        import folder_paths
        from safetensors.torch import save_file
        s = samples["samples"]
        parts = list(s.tensors) if getattr(s, "is_nested", False) else [s]
        out = {}
        for i, t in enumerate(parts):
            t = t.detach().float().cpu().contiguous()
            out["part%d" % i] = t
            LOG.info("Cmp50LatentDump %s part%d shape=%s finite=%s mean=%.5f std=%.5f absmax=%.4f", filename_prefix, i,
                     tuple(t.shape), bool(torch.isfinite(t).all()), float(t.nan_to_num().mean()),
                     float(t.nan_to_num().std()), float(t.nan_to_num().abs().max()))
        path = os.path.join(folder_paths.get_output_directory(), filename_prefix + ".safetensors")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file(out, path)
        return {"ui": {"text": [path]}}


class _ScopedFlags:
    """Set torch backend flags only for the duration of one VAE call and restore them afterwards,
    so other models in the same ComfyUI process keep the defaults."""

    def __init__(self, autotune, fp16_acc):
        self.autotune, self.fp16_acc = autotune, fp16_acc

    def __enter__(self):
        self.old_b = torch.backends.cudnn.benchmark
        self.old_a = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        if self.autotune:
            torch.backends.cudnn.benchmark = True
        if self.fp16_acc:
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        return self

    def __exit__(self, *exc):
        torch.backends.cudnn.benchmark = self.old_b
        if self.fp16_acc:
            torch.backends.cuda.matmul.allow_fp16_accumulation = self.old_a
        return False


class Cmp50VaeTurbo:
    """Video-VAE encode/decode with scoped backend flags, timed in the log ("Cmp50VaeTurbo <method> ...").

    cudnn-autotune: torch.backends.cudnn.benchmark only inside the VAE call (other models keep the default).
    off: no flag change, the calls are only timed.

    NOT offered on purpose: fp16 accumulation (ComfyUI --fast fp16_accumulation). On sm_75 (CMP 50HX)
    comfy-kitchen's CUTLASS fp16_conv3d accepts some SeedVR2-VAE shapes (3->128 and 128->128 at
    256-512 px) and faults: "CUDA error: unspecified launch failure", Xid 43, the worker aborts
    (checked 2026-12-06, ops/2026-12-06/kconv_test3.py). Never enable fp16 accumulation on these cards.
    """

    MODES = {"off": (False, False), "cudnn-autotune": (True, False)}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "mode": (list(cls.MODES), {"default": "cudnn-autotune"})}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "wrap"
    CATEGORY = "cmp50/turing"

    def wrap(self, vae, mode):
        import copy
        import time
        autotune, fp16_acc = self.MODES[mode]   # "off": no flag changes, the calls are only timed
        new = copy.copy(vae)

        def make(name, orig):
            def call(*args, **kwargs):
                torch.cuda.synchronize()
                t0 = time.time()
                with _ScopedFlags(autotune, fp16_acc):
                    out = orig(*args, **kwargs)
                torch.cuda.synchronize()
                LOG.info("Cmp50VaeTurbo %s mode=%s tile_x=%s %.1fs", name, mode, kwargs.get("tile_x"), time.time() - t0)
                return out
            return call

        for name in ("decode", "decode_tiled", "encode", "encode_tiled"):
            if hasattr(new, name):
                setattr(new, name, make(name, getattr(new, name)))
        return (new,)


NODE_CLASS_MAPPINGS = {"Cmp50HalfSafe": Cmp50HalfSafe, "Cmp50LatentDump": Cmp50LatentDump,
                       "Cmp50VaeTurbo": Cmp50VaeTurbo}
NODE_DISPLAY_NAME_MAPPINGS = {"Cmp50HalfSafe": "CMP50 FP16-safe (Turing)", "Cmp50LatentDump": "CMP50 Latent dump",
                              "Cmp50VaeTurbo": "CMP50 VAE turbo (scoped flags)"}
try:  # S2 (2026-12-08): raw master dump for the ProRes finalizer; never fatal for the nodes above
    from .prores_async import register as _s2_register
    _s2_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_turing: S2 node Cmp50ProResRaw not registered")
try:  # RT3 (2026-12-09): frames on the card (bit-exact twins of ImageScaleBy, VAEEncodeTiled, VAEDecodeTiled + tail)
    from .rt3_nodes import register as _rt3_register
    _rt3_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_turing: RT3 nodes not registered")

try:  # Q1 (2026-12-16): Qwen-Image FP16-safe, EXPERIMENTAL; never fatal for the nodes above
    from .qwen_safe import register as _q1_register
    _q1_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_turing: Q1 node Cmp50QwenSafe not registered")
