# -*- coding: utf-8 -*-
"""CPU-тесты Cmp50QwenSafe на маленькой случайной модели с НАСТОЯЩИМИ классами ComfyUI 0.43.0 (снимок сервера).

Запуск:  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_qwen_safe_cpu.py [--comfy КАТАЛОГ] [--einops КАТАЛОГ]
Код возврата 0 — все проверки прошли, в том числе все отрицательные контроли УПАЛИ, как обязаны.

Заглушки: comfy_aimdo (подкачка, на CPU не используется) и comfy_kitchen (RoPE — формулой _apply_rope1 из самого
ComfyUI; INT8-внимания нет). fp16-умножение считается двумя способами: родным fp16 на CPU и эмуляцией тензорного
ядра (накопление FP32, округление результата в fp16).
"""
import argparse
import importlib.util
import json
import logging
import os
import sys
import tempfile
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
AP = argparse.ArgumentParser()
AP.add_argument("--comfy", default="/opt/ComfyUI")
AP.add_argument("--einops", default="")
AP.add_argument("--node", default=os.path.join(HERE, "qwen_safe.py"))
ARGS = AP.parse_args()
sys.argv = sys.argv[:1]

import torch  # noqa: E402

torch.set_num_threads(4)


# ---------------------------------------------------------------- заглушки и импорт

def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__path__ = []

    def ga(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        v = type(attr, (), {}) if attr[:1].isupper() else (lambda *a, **k: None)
        setattr(m, attr, v)
        return v
    m.__getattr__ = ga
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    if "." in name:
        parent, leaf = name.rsplit(".", 1)
        setattr(sys.modules[parent], leaf, m)
    return m


def _rope1(x, freqs):
    from comfy.ldm.flux.math import _apply_rope1
    return _apply_rope1(x, freqs)


for n in ("comfy_aimdo", "comfy_aimdo.host_buffer", "comfy_aimdo.vram_buffer", "comfy_aimdo.torch", "comfy_aimdo.storage",
          "comfy_aimdo.model_vbar", "comfy_aimdo.model_mmap", "comfy_aimdo.malloc_graph"):
    _stub(n)
_stub("comfy_kitchen", int8_attention_is_available=lambda *a: False, list_backends=lambda: {},
      registry=types.SimpleNamespace(disable=lambda *a: None), apply_rope1=_rope1,
      apply_rope=lambda q, k, f: (_rope1(q, f), _rope1(k, f)))
_stub("comfy_kitchen.tensor")


class _StubFinder:
    """Прочие подмодули отсутствующих здесь пакетов (нужны только импортам model_base)."""

    ROOTS = ("comfy_kitchen", "comfy_aimdo", "torchsde", "torchaudio", "gguf", "av", "kornia", "spandrel")

    def find_spec(self, name, path=None, target=None):
        root = name.split(".")[0]
        if root not in self.ROOTS:
            return None
        return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec_):
        return _stub(spec_.name)

    def exec_module(self, module):
        pass


sys.meta_path.append(_StubFinder())
sys.path.insert(0, ARGS.comfy)
if importlib.util.find_spec("einops") is None:
    sys.path.append(ARGS.einops)
import comfy.options  # noqa: E402
comfy.options.enable_args_parsing(False)
from comfy.cli_args import args as cargs  # noqa: E402
cargs.cpu = True
import comfy.ops  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ldm.qwen_image.model as qm  # noqa: E402

SCALES = os.path.join(tempfile.mkdtemp(prefix="q0t_"), "scales.json")
os.environ["CMP50_QWEN_SCALES"] = SCALES
spec = importlib.util.spec_from_file_location("qwen_safe", ARGS.node)
qs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qs)
logging.getLogger("cmp50_turing").setLevel(logging.ERROR)

# ---------------------------------------------------------------- модель

HEADS, DH, LAYERS, JDIM = 4, 32, 4, 48
DIM = HEADS * DH
GATE = 0.01          # порог плана: отн. L2 <= 1 %


def build(hot, ops=None, seed=11, bias_k=1.0):
    """hot=True: выходы части слоёв выходят за 65504, как у настоящей 20B-модели. Все смещения ненулевые."""
    m = qm.QwenImageTransformer2DModel(patch_size=2, in_channels=16, out_channels=4, num_layers=LAYERS,
                                       attention_head_dim=DH, num_attention_heads=HEADS, joint_attention_dim=JDIM,
                                       axes_dims_rope=(8, 12, 12), dtype=torch.float32, device="cpu",
                                       operations=ops or comfy.ops.manual_cast)
    return fill(m, hot, seed, bias_k)


def fill(m, hot, seed=11, bias_k=1.0):
    g = torch.Generator().manual_seed(seed)
    sd = {}
    for k, p in m.state_dict().items():
        if p.ndim == 2:
            sd[k] = torch.randn(p.shape, generator=g) / p.shape[1] ** 0.5
        elif k.endswith("bias"):
            sd[k] = torch.randn(p.shape, generator=g) * 0.5
        else:
            sd[k] = 1 + 0.2 * torch.randn(p.shape, generator=g)
    if hot:
        for k, f in (("transformer_blocks.0.img_mlp.net.2.weight", 6e4), ("transformer_blocks.1.attn.to_q.weight", 8e4),
                     ("transformer_blocks.1.attn.to_out.0.weight", 1e4), ("transformer_blocks.1.attn.to_v.weight", 3e4),
                     ("transformer_blocks.2.txt_mlp.net.0.proj.weight", 1e5),
                     ("transformer_blocks.2.attn.add_k_proj.weight", 5e4)):
            sd[k] = sd[k] * f
            b = k.replace(".weight", ".bias")
            sd[b] = sd[b] * f * bias_k        # смещение того же порядка, что и Wx
    sd = {k: v.to(torch.float16) if v.ndim == 2 else v for k, v in sd.items()}   # матрицы хранятся в fp16, как после GGUF
    assert all(torch.isfinite(v).all() for v in sd.values()), "вес сам не помещается в fp16"
    m.load_state_dict(sd, assign=True)
    for mod in m.modules():
        if hasattr(mod, "comfy_cast_weights"):
            mod.comfy_cast_weights = True
    return m.eval()


def inputs(bs=1, refs=False, mask=False):
    g = torch.Generator().manual_seed(5)
    kw = {"x": torch.randn(bs, 4, 1, 20, 28, generator=g), "timestep": torch.full((bs,), 0.7),
          "context": torch.randn(bs, 9, JDIM, generator=g) * 3}
    if refs:
        kw["ref_latents"] = [torch.randn(bs, 4, 1, 12, 16, generator=g)]
        kw["ref_latents_method"] = "index_timestep_zero"
    if mask:
        mk = torch.ones(bs, 9, dtype=torch.long)
        mk[:, 7:] = 0
        kw["attention_mask"] = mk
    return kw


def run(m, kw, dtype=torch.float32):
    # timestep ComfyUI всегда подаёт в fp32 (model_base: .float())
    kw = {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() and k != "timestep" else v)
          for k, v in kw.items()}
    if "ref_latents" in kw:
        kw["ref_latents"] = [r.to(dtype) for r in kw["ref_latents"]]
    with torch.inference_mode():
        return m(transformer_options={}, **kw).float()


class patched:
    def __init__(self, m, st, noscale=False):
        self.items = list(qs.iter_patches(m, st, noscale))
        self.m = m

    def _mod(self, path):
        return self.m.get_submodule(path.rsplit(".", 1)[0])

    def __enter__(self):
        for p, f in self.items:
            self._mod(p).forward = f

    def __exit__(self, *a):
        for p, _ in self.items:
            del self._mod(p).forward


class swap:
    def __init__(self, obj, name, val):
        self.o, self.n, self.v = obj, name, val

    def __enter__(self):
        self.old = self.o.__dict__[self.n]
        setattr(self.o, self.n, self.v)

    def __exit__(self, *a):
        setattr(self.o, self.n, self.old)


def rel(a, b):
    return float((a - b).double().norm() / b.double().norm())


def fin(t):
    return bool(torch.isfinite(t).all())


def state(**kw):
    kw.setdefault("persist", False)
    kw.setdefault("center", os.environ.get("TEST_CENTER") == "1")      # 1: весь набор ещё раз в режиме center
    return qs._State("t/", **kw)


RES = []


def check(name, ok, info=""):
    RES.append(bool(ok))
    print("%s  %-74s %s" % ("PASS" if ok else "FAIL", name, info), flush=True)


def emu_gemm(x, w):
    """Тензорное ядро Turing: fp16-операнды, накопление FP32, результат округляется в fp16."""
    return torch.nn.functional.linear(x.float(), w.float()).to(torch.float16)


def main():
    cold, hot = build(False), build(True)
    kw = inputs()
    ref_c, ref_h = run(cold, kw), run(hot, kw)
    check("эталон fp32 конечен (обе модели)", fin(ref_c) and fin(ref_h), "|hot|max=%.3g" % ref_h.abs().max())

    print("\n-- точность и страж")
    for gname, gemm in (("fp16 CPU", qs._gemm16), ("эмуляция FP32-накопления", emu_gemm)):
        with swap(qs, "_gemm16", gemm):
            st = state()
            with patched(cold, st):
                e = rel(run(cold, kw), ref_c)
            check("обычная модель: отн. L2 <= 1 %% [%s]" % gname, e <= GATE and st.recomputes == 0,
                  "err=%.2e %s" % (e, st.report()))
            st = state()
            with patched(hot, st):
                o1 = run(hot, kw)
                r1 = st.recomputes
                o2 = run(hot, kw)
                r2 = st.recomputes - r1
            check("горячая модель: страж сработал, выход конечен [%s]" % gname, r1 > 0 and fin(o1), "пересчётов=%d" % r1)
            check("горячая модель: отн. L2 <= 1 %% [%s]" % gname, rel(o1, ref_h) <= GATE, "err=%.2e" % rel(o1, ref_h))
            check("второй прогон: 0 пересчётов, 0 fp32_fallbacks [%s]" % gname, r2 == 0 and st.fallbacks == 0,
                  "err=%.2e %s" % (rel(o2, ref_h), st.report()))
    hot_exp = dict(st.exp)
    print("      показатели:", json.dumps(hot_exp, sort_keys=True))

    bf = rel(run(hot, kw, torch.bfloat16), ref_h), rel(run(cold, kw, torch.bfloat16), ref_c)
    st = state()
    st.exp = dict(hot_exp)
    with patched(hot, st):
        eh = rel(run(hot, kw), ref_h)
    with patched(cold, state()):
        ec = rel(run(cold, kw), ref_c)
    check("ошибка не больше, чем у штатного bf16 (горячая; обычная)", eh <= bf[0] and ec <= bf[1],
          "fp16-safe %.2e; %.2e   bf16 %.2e; %.2e" % (eh, ec, *bf))

    print("\n-- отрицательные контроли (PASS = контроль упал, как обязан)")
    with patched(hot, state(guard=False), noscale=True):
        o = run(hot, kw)
    check("КОНТРОЛЬ 1: fp16 без масштаба -> inf/NaN", not fin(o))
    with patched(hot, state(guard=False)):
        o = run(hot, kw)
    check("КОНТРОЛЬ 2: страж выключен, таблица пуста -> inf/NaN", not fin(o))
    st = state(guard=False)
    st.exp, st.test_e_shift = dict(hot_exp), -8
    with patched(hot, st):
        o = run(hot, kw)
    check("КОНТРОЛЬ 3: показатель занижен на 8 -> inf/NaN", not fin(o))
    o = run(hot, kw, torch.float16)
    check("КОНТРОЛЬ 4: вся модель в fp16 (как ModelComputeDtype fp16) -> inf/NaN", not fin(o))

    class BadRunner(qs._Runner):
        @staticmethod
        def true(y, s, b):        # ошибка, от которой защищает п. 5.3.3: смещение внутри масштабированного fp16-слоя
            if s is None:
                return y
            return (y if b is None else y + b.to(torch.float16)).float().mul_(s)
    st = state(guard=False)
    st.exp = dict(hot_exp)
    soft = build(True, bias_k=0.02)      # смещения в 50 раз меньше: сами по себе в fp16 помещаются
    ref_s = run(soft, kw)
    st0 = state()
    with patched(soft, st0):
        e0 = rel(run(soft, kw), ref_s)
    st.exp = dict(st0.exp)
    with swap(qs, "_Runner", BadRunner), patched(soft, st):
        o = run(soft, kw)
    e = rel(o, ref_s)
    check("КОНТРОЛЬ 5: смещение в fp16 до обратного масштаба -> ошибка > 1 %", fin(o) and e > GATE and e0 <= GATE,
          "err=%.2e (верный порядок %.2e)" % (e, e0))
    w = cold.transformer_blocks[3].img_mlp.net[2].weight
    old = w.data[0, 0].clone()
    with patched(cold, state()):
        good = run(cold, kw)
        w.data[0, 0] = old + 50
        bad = run(cold, kw)
        w.data[0, 0] = old
        again = run(cold, kw)
    check("КОНТРОЛЬ 6: один испорченный вес меняет выход > 1 %", rel(bad, good) > GATE, "err=%.2e" % rel(bad, good))
    check("повтор бит-в-бит при той же таблице", torch.equal(again, good))

    print("\n-- крайние пути")
    st = state()
    key = "b1.attn.to_q"
    st.exp = dict(hot_exp, **{key: qs.E_FP32})
    with patched(hot, st):
        o = run(hot, kw)
    check("показатель 16: слой считается в fp32", st.e(key) == 16 and st.fp32_layer_calls == st.counters()["fp32_layers"] and rel(o, ref_h) <= GATE,
          "err=%.2e %s" % (rel(o, ref_h), st.report()))
    for key in ("b0.img_mlp.fc2", "b0.img_mlp.fc1", "b1.attn.to_out"):
        st = state()
        st.exp = dict(hot_exp, **{key: qs.E_FP32})
        with patched(hot, st):
            o = run(hot, kw)
        check("то же для %s" % key, st.e(key) == 16 and st.fp32_layer_calls == st.counters()["fp32_layers"] and rel(o, ref_h) <= GATE,
              "err=%.2e %s" % (rel(o, ref_h), st.report()))

    print("\n-- показатель слоя — запас сверх динамического масштаба (усиление слоя ровно 8)")
    lin = comfy.ops.manual_cast.Linear(DIM, DIM, bias=True, dtype=torch.float16)
    lin.weight = torch.nn.Parameter(8 * torch.eye(DIM, dtype=torch.float16), requires_grad=False)
    lin.bias = torch.nn.Parameter(torch.ones(DIM), requires_grad=False)
    unit = torch.randn(1, 64, DIM, generator=torch.Generator().manual_seed(9))
    unit = unit / unit.abs().max()

    def one(st, amp):
        x = unit * amp
        r0 = st.recomputes
        with torch.inference_mode():
            y = qs._run_sub(st, "k", lambda run: run.true(*run.lin(lin, "k", src=qs._Src(x))), lambda: lin(x))
        return rel(y, x * 8 + 1), st.recomputes - r0

    def old_scale(amax, e_min):
        e = torch.ceil(torch.log2(amax / qs.IN_LIMIT))
        e = torch.nan_to_num(e, nan=0.0, posinf=63, neginf=0.0).clamp(min=max(e_min, 0), max=63)
        return torch.take(qs._pow2_table(amax.device), e.long())
    amps = (1e5, 1e6, 1e8)

    def sweep():
        out = []
        for a in amps:
            st = state()
            err, rec = one(st, a)
            out.append((st.e("k"), rec, st.fp32_layer_calls, err))
        return out
    new = sweep()
    check("вход 1e5 / 1e6 / 1e8: один показатель 4, один пересчёт, без fp32", all(
        e == 4 and rec == 1 and f == 0 and err <= GATE for e, rec, f, err in new), "e=%s" % [r[0] for r in new])
    st = state()
    r = [one(st, a) for a in (1e3, 1e6, 1e3, 1e6)]
    check("1e3 -> 1e6 -> 1e3 -> 1e6 в одной таблице: пересчёт один, показатель не растёт", [v[1] for v in r] == [0, 1, 0, 0]
          and st.e("k") == 4 and st.fp32_layer_calls == 0 and max(v[0] for v in r) <= GATE,
          "пересчёты %s, err max %.1e" % ([v[1] for v in r], max(v[0] for v in r)))
    with swap(qs, "_scale_for", old_scale):
        old = sweep()
    check("КОНТРОЛЬ 10: старая формула — лишние пересчёты на 1e6, уход в fp32 на 1e8", old[1][1] > 1 and old[1][0] > 4
          and old[2][0] == qs.E_FP32 and old[2][2] > 0, "e=%s пересчёты=%s" % ([r[0] for r in old], [r[1] for r in old]))

    st = state()
    with patched(hot, st):
        run(hot, kw)
        n1, r1 = st.fp16_calls, st.recomputes
        run(hot, kw)
    check("счётчик fp16: прогретый проход = %d слоёв x %d блока" % (qs.LAYERS_PER_BLOCK, LAYERS), r1 == st.recomputes
          and st.fp16_calls - n1 == qs.LAYERS_PER_BLOCK * LAYERS, "%d" % (st.fp16_calls - n1))
    st = state()
    st.exp = {"b1.attn.to_q": qs.E_FP32}
    with patched(cold, st):
        run(cold, kw)
    check("счётчик fp16: слой в fp32 в него не попадает", st.fp16_calls == qs.LAYERS_PER_BLOCK * LAYERS - 1
          and st.fp32_layer_calls == 1, st.report())

    def always_inf(x, w):
        y = emu_gemm(x, w)
        return y.fill_(float("inf")) if w.shape == (4 * DIM, DIM) else y     # все fc1 «переполняются» при любом масштабе
    st = state()
    with swap(qs, "_gemm16", always_inf), patched(cold, st):
        o = run(cold, kw)
    n = sum(v == qs.E_FP32 for v in st.exp.values())
    check("неустранимое переполнение: все fc1 ушли в fp32, выход верен", n == 2 * LAYERS and rel(o, ref_c) <= GATE,
          "err=%.2e %s" % (rel(o, ref_c), st.report()))

    real = qm.optimized_attention_masked

    def nan_attn(q, k, v, *a, **k2):
        half = q.peek().dtype == torch.float16
        o = real(q, k, v, *a, **k2)
        return o * float("nan") if half else o
    st = state()
    with swap(qm, "optimized_attention_masked", nan_attn), patched(cold, st):
        o = run(cold, kw)
    check("NaN не от слоя: под-блок посчитан штатным fp32, счётчик вырос", st.fallbacks == LAYERS and rel(o, ref_c) <= GATE,
          "err=%.2e %s" % (rel(o, ref_c), st.report()))
    st = state(guard=False)
    with swap(qm, "optimized_attention_masked", nan_attn), patched(cold, st):
        o = run(cold, kw)
    check("КОНТРОЛЬ 7: тот же сбой без стража -> NaN", not fin(o))

    print("\n-- входы модели: правка по референсам, батч, маска, заплатка внимания")
    for nm, k in (("Edit (index_timestep_zero)", inputs(refs=True)), ("батч 2", inputs(bs=2)), ("маска текста", inputs(mask=True)),
                  ("батч 2 + референс + маска", inputs(2, True, True))):
        r = run(hot, k)
        st = state()
        with patched(hot, st):
            o = run(hot, k)
        check("%s: отн. L2 <= 1 %%" % nm, fin(r) and o.shape == r.shape and rel(o, r) <= GATE, "err=%.2e" % rel(o, r))
    k = inputs(mask=True)
    k0 = dict(k)
    k0.pop("attention_mask")
    check("КОНТРОЛЬ 8: без маски результат другой (маска действует)", rel(run(hot, k0), run(hot, k)) > GATE)
    seen = []

    def patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
        seen.append((v.dtype, float(v.abs().max())))
        return {"v": v * 0.5}
    out = []
    for use in (False, True):
        st = state()
        ctx = patched(hot, st) if use else swap(qs, "LOG", qs.LOG)
        with ctx, torch.inference_mode():
            out.append(hot(transformer_options={"patches": {"attn1_patch": [patch]}}, **kw))
    check("attn1_patch видит истинные fp32-значения", seen[0][0] == seen[LAYERS][0] == torch.float32
          and abs(seen[LAYERS][1] / seen[0][1] - 1) < 0.01 and rel(out[1], out[0]) <= GATE, "err=%.2e" % rel(out[1], out[0]))

    print("\n-- веса в стиле GGUF (get_weight/is_ggml_quantized)")

    class GLinear(comfy.ops.manual_cast.Linear):
        """Повторяет договор GGMLLayer: вес распаковывается на лету, cast_bias_weight() округлил бы смещение до fp16."""
        asked = []

        def is_ggml_quantized(self, **k):
            return True

        def get_weight(self, t, dtype):
            GLinear.asked.append((t.ndim, dtype))
            return t.to(dtype)
    ops = type("GOps", (comfy.ops.manual_cast,), {"Linear": GLinear})
    gm = build(True, ops=ops)
    st = state()
    with patched(gm, st):
        o = run(gm, kw)
    ask = set(GLinear.asked)
    check("GGUF-путь: вес fp16, смещение fp32, отн. L2 <= 1 %", ask == {(2, torch.float16), (1, torch.float32)}
          and rel(o, ref_h) <= GATE, "err=%.2e" % rel(o, ref_h))

    print("\n-- узел и таблица на диске")
    class Holder(torch.nn.Module):
        def __init__(self, dm, dt):
            super().__init__()
            self.diffusion_model, self.manual_cast_dtype, self.device = dm, dt, torch.device("cpu")

        def get_dtype_inference(self):
            return self.manual_cast_dtype
    mp = comfy.model_patcher.ModelPatcher(Holder(hot, torch.float32), torch.device("cpu"), torch.device("cpu"))
    node = qs.Cmp50QwenSafe()
    check("режим off возвращает ту же модель", node.patch(mp, "off")[0] is mp)

    def via_node(mode, tag="t", guard=True):
        p = node.patch(mp, mode, guard, tag)[0]
        st = p.get_attachment("cmp50_qwen_state")
        p.patch_model()
        try:
            wrap = p.model_options["model_function_wrapper"]
            out = wrap(lambda x, t, **c: run(hot, {**kw, "x": x, "timestep": t}),
                       {"input": kw["x"], "timestep": kw["timestep"], "c": {}})
        finally:
            p.unpatch_model()
        return out, st
    o, st = via_node("fp16-safe")
    disk = json.load(open(SCALES, encoding="utf-8"))
    check("узел через ModelPatcher: выход верен, таблица записана", rel(o, ref_h) <= GATE and st.recomputes > 0
          and disk and all(k.startswith("v2/QwenImageTransformer2DModel/%d/t/" % LAYERS) for k in disk), "записей=%d" % len(disk))
    o, st = via_node("fp16-safe")
    check("новый узел берёт таблицу с диска: 0 пересчётов", st.recomputes == 0 and rel(o, ref_h) <= GATE, st.report())
    o, st = via_node("fp16-noscale-test", "n")
    check("КОНТРОЛЬ 9: режим fp16-noscale-test узла -> inf/NaN, таблица не тронута", not fin(o)
          and json.load(open(SCALES, encoding="utf-8")) == disk)
    check("после снятия заплаток модель штатная (бит-в-бит)", torch.equal(run(hot, kw), ref_h))

    with open(SCALES, "w", encoding="utf-8") as f:      # таблица прежней версии: другой смысл показателя
        json.dump({k[3:]: qs.E_FP32 for k in disk}, f)
    st = node.patch(mp, "fp16-safe", True, "t")[0].get_attachment("cmp50_qwen_state")
    check("таблица прежней версии не применяется", not st.exp)
    json.dump({k: qs.E_FP32 for k in disk}, open(SCALES, "w", encoding="utf-8"))
    st = node.patch(mp, "fp16-safe", True, "t")[0].get_attachment("cmp50_qwen_state")
    check("КОНТРОЛЬ 11: те же записи с нынешней версией применяются", len(st.exp) == len(disk))
    seen_w = []
    h = logging.Handler(logging.WARNING)
    h.emit = lambda rec: seen_w.append(rec.getMessage())
    qs.LOG.addHandler(h)
    lv = qs.LOG.level
    qs.LOG.setLevel(logging.WARNING)
    st = state(persist=True)
    for _ in range(4):
        n_before = len(seen_w)
        st.bump("k")
        st.flush()
    st.flush()
    qs.LOG.removeHandler(h)
    qs.LOG.setLevel(lv)
    check("WARNING при записи показателя 16 — один раз, только на 16", n_before == 0 and len(seen_w) == 1
          and "PERMANENTLY" in seen_w[0] and json.load(open(SCALES, encoding="utf-8"))["t/k"] == 16)

    class Other(torch.nn.Module):
        pass
    mo = comfy.model_patcher.ModelPatcher(Holder(Other(), torch.float32), torch.device("cpu"), torch.device("cpu"))
    check("чужая модель проходит без изменений", node.patch(mo, "fp16-safe")[0] is mo)
    mb = comfy.model_patcher.ModelPatcher(Holder(hot, torch.bfloat16), torch.device("cpu"), torch.device("cpu"))
    check("поток принудительно fp32, если был bf16", node.patch(mb, "fp16-safe", True, "b")[0].object_patches.get(
        "manual_cast_dtype") == torch.float32)
    c, d = {}, {}
    qs.register(c, d)
    check("register() добавляет узел", list(c) == ["Cmp50QwenSafe"] and list(d) == ["Cmp50QwenSafe"])

    print("\nИТОГ: %d/%d" % (sum(RES), len(RES)), "PASS" if all(RES) else "FAIL")
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
