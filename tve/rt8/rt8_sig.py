# -*- coding: utf-8 -*-
"""RT8 CPU pre-check (no GPU): every ck / ComfyUI name rt8_bench.py touches exists with the expected signature,
the local window copy equals ComfyUI's window functions, and a real 7B block builds and loads blocks.0/1 on CPU."""
import inspect
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rt8_bench as RB  # noqa: E402

ok_all = True


def chk(label, cond, extra=""):
    global ok_all
    ok_all &= bool(cond)
    print("SIG %-58s %s %s" % (label, "OK" if cond else "MISSING/BAD", extra), flush=True)


import torch  # noqa: E402
import comfy_kitchen  # noqa: E402,F401
from comfy_kitchen.backends import cuda as cb  # noqa: E402

print("SIG ck module", cb.__file__)
for nm in ("_cuda_device_is_turing", "_cuda_device_should_use_turing_kernels", "_prefer_turing_fused_int8",
           "_CONVROT_FUSED_MAX_K", "_convrot_fused_shared_memory_fits", "_should_use_convrot_fused_kernel",
           "quantize_int8_rowwise_convrot64", "quantize_int8_rowwise_convrot", "_build_hadamard",
           "quantize_and_rotate_rowwise", "_int8_weight_scale_arg", "_empty_cuda_tensor", "DTYPE_TO_CODE", "_round_up",
           "_cublas_int8_n_alignment", "get_cublas_workspace", "_gemm_vector_arg", "_wrap_for_dlpack",
           "_CUBLASLT_AVAILABLE", "_EXT_AVAILABLE", "_C", "int8_linear"):
    chk("ck." + nm, hasattr(cb, nm))
for nm in ("cutlass_turing_int8_dequant", "cublas_gemm_int8", "dequantize_int8_linear", "quantize_int8_rowwise_convrot64"):
    f = getattr(cb._C, nm, None)
    doc = (getattr(f, "__doc__", "") or "").strip().splitlines()[:1]
    chk("ck._C." + nm, f is not None, doc)
print("SIG _EXT_AVAILABLE", cb._EXT_AVAILABLE, "_CUBLASLT_AVAILABLE", cb._CUBLASLT_AVAILABLE)
print("SIG DTYPE_TO_CODE[float16] =", cb.DTYPE_TO_CODE.get(torch.float16))
chk("DTYPE_TO_CODE[fp16]==1", cb.DTYPE_TO_CODE.get(torch.float16) == 1)
print("SIG int8_linear", inspect.signature(cb.int8_linear))
print("SIG _prefer_turing_fused_int8 src:", inspect.getsource(cb._prefer_turing_fused_int8).strip().replace("\n", " | "))
for (nm, m, k, n, key, rep) in RB.SHAPES:
    print("SIG path %-8s M %6d N %5d K %5d -> fused_turing %s" % (nm, m, n, k, cb._prefer_turing_fused_int8(m, n, k)))
op = getattr(torch.ops.comfy_kitchen, "int8_linear", None)
chk("torch.ops.comfy_kitchen.int8_linear", op is not None, str(getattr(op, "_schemas", ""))[:200])

sys.path.insert(0, RB.COMFY)
import comfy.cli_args  # noqa: E402
comfy.cli_args.args.cpu = True  # CPU pre-check only (prod runs default args = GPU); model_management reads it at import
import comfy.ops  # noqa: E402
import comfy.quant_ops  # noqa: E402
from comfy.ldm.seedvr import model as SM  # noqa: E402

print("SIG comfy.ops", comfy.ops.__file__)
print("SIG mixed_precision_ops", inspect.signature(comfy.ops.mixed_precision_ops))
print("SIG get_disabled_quant_formats", inspect.signature(comfy.ops.get_disabled_quant_formats))
print("SIG NaMMSRTransformerBlock.__init__", inspect.signature(SM.NaMMSRTransformerBlock.__init__))
print("SIG NaMMSRTransformerBlock.forward", inspect.signature(SM.NaMMSRTransformerBlock.forward))
chk("SM.Cache / AdaSingle / get_window_op", all(hasattr(SM, x) for x in ("Cache", "AdaSingle", "get_window_op")))
chk("comfy.quant_ops.QuantizedTensor", hasattr(comfy.quant_ops, "QuantizedTensor"))
att = RB.attention_flops_exact(SM)
for k, v in att.items():
    print("SIG window", k, v)
chk("window copy == ComfyUI (both kinds)", all(v is True for k, v in att.items() if k.endswith("_copy_equal_real")))

# negative control for the window equality: a perturbed copy must differ
bad = RB._win((RB.T_LAT, RB.H_TOK, RB.W_TOK + 1), (4, 3, 3), False)
real = SM.get_window_op("720pwin_by_size_bysize")((RB.T_LAT, RB.H_TOK, RB.W_TOK), (4, 3, 3))
chk("NEG window: different size must differ", bad != real)

# real block on CPU: build + load blocks 0 and 1 (no forward; CPU)
ops = comfy.ops.mixed_precision_ops({}, torch.float16, disabled=set())
sd = RB.load_block_tensors(torch, (0, 1))
print("SIG block tensors", len(sd))
for i in (0, 1):
    meth = ["720pwin_by_size_bysize", "720pswin_by_size_bysize"][i % 2]
    blk = SM.NaMMSRTransformerBlock(
        vid_dim=RB.D, txt_dim=RB.D, emb_dim=6 * RB.D, heads=24, head_dim=128, expand_ratio=4, norm=ops.RMSNorm,
        norm_eps=1e-5, ada=SM.AdaSingle, qk_bias=False, qk_norm=ops.RMSNorm, mlp_type="normal",
        shared_weights=False, rope_type="rope3d", rope_dim=64, is_last_layer=False, window=(4, 3, 3),
        window_method=meth, version=True, device="cpu", dtype=torch.float16, operations=ops)
    pre = "blocks.%d." % i
    bsd = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    missing, unexpected = blk.load_state_dict(bsd, strict=False)
    lin = [(nm, mod) for nm, mod in blk.named_modules() if isinstance(mod, ops.Linear)]
    nq = sum(1 for _, mod in lin if isinstance(mod.weight, comfy.quant_ops.QuantizedTensor))
    fmt = sorted({str(getattr(mod, "quant_format", None)) for _, mod in lin})
    cr = sorted({str(getattr(getattr(mod.weight, "_params", None), "convrot", None)) for _, mod in lin})
    print("SIG block %d %s: linears %d quantized %d formats %s convrot %s missing %s unexpected %s" % (
        i, meth, len(lin), nq, fmt, cr, list(missing), list(unexpected)))
    chk("block %d loads 8 int8 linears, nothing missing/unexpected" % i,
        len(lin) == 8 and nq == 8 and not missing and not unexpected)
    for nm, mod in lin[:8]:
        qd, sc = mod.weight._qdata if hasattr(mod.weight, "_qdata") else None, None
        print("SIG   %-22s w %s %s scale %s bias %s" % (
            nm, tuple(mod.weight.shape), getattr(qd, "dtype", None),
            tuple(getattr(mod.weight._params, "scale").shape) if hasattr(mod.weight, "_params") else None,
            None if mod.bias is None else tuple(mod.bias.shape)))
print("SIG ALL", "OK" if ok_all else "FAIL")
