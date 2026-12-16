# -*- coding: utf-8 -*-
"""CPU-тесты Q1b: переключатели узла, побитное равенство по умолчанию, округления и замены методов для V4-V7.

Модель и классы ComfyUI — те же, что в test_qwen_safe_cpu.py (маленькая случайная модель, настоящий код модели).
Запуск: PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_diag_cpu.py [--orig путь к прежнему узлу]
"""
import hashlib
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ORIG = os.path.join(HERE, "../../../comfy_nodes/cmp50_turing/qwen_safe.py")
import test_qwen_safe_cpu as tq  # noqa: E402
import torch  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ldm.qwen_image.model as qm  # noqa: E402
import q0b_run as rb  # noqa: E402

qs, check, run, rel = tq.qs, tq.check, tq.run, tq.rel
L = tq.LAYERS


def load(path):
    spec = importlib.util.spec_from_file_location("qwen_safe_orig", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def patched_run(mod, model, kw, st):
    items = list(mod.iter_patches(model, st, False))
    for p, f in items:
        model.get_submodule(p.rsplit(".", 1)[0]).forward = f
    try:
        with rb.Types() as ty:
            return run(model, kw), ty.n
    finally:
        for p, _ in items:
            del model.get_submodule(p.rsplit(".", 1)[0]).forward


def state(mod=qs, **on):
    for k, var in qs.DIAG_ENV.items():
        os.environ[var] = "1" if on.get(k) else "0"
    try:
        return mod._State("t/", persist=False)
    finally:
        for var in qs.DIAG_ENV.values():
            del os.environ[var]


class SeenTypes(TorchDispatchMode):
    """Типы всех результатов на уровне диспетчера: ловит bf16 где угодно, а не только в умножениях."""

    def __init__(self):
        super().__init__()
        self.seen = set()

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in (out if isinstance(out, (tuple, list)) else [out]):
            if torch.is_tensor(t):
                self.seen.add(str(t.dtype))
        return out


def load_gguf():
    """ops.py и dequant.py из ComfyUI-GGUF без пакета gguf: от него нужны только номера типов и размеры блоков."""
    import enum
    import re
    import types
    d = os.path.join(tq.ARGS.comfy, "custom_nodes", "ComfyUI-GGUF")
    names = sorted(set(re.findall(r"GGMLQuantizationType\.(\w+)", open(os.path.join(d, "dequant.py"), encoding="utf-8").read()
                                  + open(os.path.join(d, "ops.py"), encoding="utf-8").read())))
    g = types.ModuleType("gguf")
    g.GGMLQuantizationType = enum.Enum("GGMLQuantizationType", names)
    g.GGML_QUANT_SIZES = {g.GGMLQuantizationType.Q5_K: (256, 176)}
    sys.modules["gguf"] = g
    pkg = types.ModuleType("gguf_node")
    pkg.__path__ = [d]
    sys.modules["gguf_node"] = pkg
    import importlib
    return importlib.import_module("gguf_node.ops")


class Put:
    """Поставить forward округлённым слоям/блокам модели — то же, что делает Q0b.rounded_model через object_patches."""

    def __init__(self, model, kind, rnd, exp=None, block_rnd=None):
        self.items = []
        if kind == "V7":
            for i, b in enumerate(model.transformer_blocks):
                self.items.append((b, rb.rounded_block(block_rnd or rnd.bits8, b, i == 0)))
            todo = [(m, "") for m in model.modules() if isinstance(m, torch.nn.Linear)] if rnd else []
        else:
            todo = [(b.get_submodule(p), "b%d.%s" % (i, k)) for i, b in enumerate(model.transformer_blocks)
                    for p, k in rb.NODE_LAYERS.items()]
        self.items += [(m, rb.rounded_linear(qs, rnd, kind, m, (exp or {}).get(k, 0))) for m, k in todo]

    def __enter__(self):
        for m, f in self.items:
            m.forward = f

    def __exit__(self, *a):
        for m, _ in self.items:
            del m.forward


def main():
    orig = load(tq.ARGS.__dict__.get("orig") or ORIG)
    md5 = hashlib.md5(open(ORIG, "rb").read()).hexdigest()
    check("прежний узел — версия 25543e02", md5 == "25543e021f74b15ebf2cf48c28b19111", md5)
    cold, hot = tq.build(False), tq.build(True)
    kw = tq.inputs()
    ref = run(hot, kw)

    print("\n-- по умолчанию узел побитно прежний")
    same = True
    for nm, model, k in (("обычная", cold, kw), ("горячая", hot, kw), ("Edit", hot, tq.inputs(refs=True)),
                         ("батч 2 + референс + маска", hot, tq.inputs(2, True, True))):
        so, sn = state(orig), state()
        for _ in range(2):                       # первый прогон учит таблицу, второй идёт по выученной
            a, b = patched_run(orig, model, k, so)[0], patched_run(qs, model, k, sn)[0]
            same &= torch.equal(a, b)
        ok = same and so.exp == sn.exp and so.counters() == sn.counters() and so.peak_out == sn.peak_out
        check("%s: выход, таблица и счётчики равны прежним" % nm, ok, sn.report())
    b = patched_run(qs, hot, kw, state(txt32=True))[0]
    check("КОНТРОЛЬ: с переключателем сравнение на равенство падает", not torch.equal(b, patched_run(orig, hot, kw, state(orig))[0]))

    print("\n-- переключатели действуют, каждый на своё")
    T = sum(isinstance(m, torch.nn.Linear) for m in hot.modules())
    errs = {}
    for nm, on, lin32, att in (("узел", {}, T - 12 * L, "float16"), ("V1 внимание", {"attn32": True}, T - 12 * L, "float32"),
                               ("V2 слои", {"lin32": True}, T, "float16"), ("V3 текст", {"txt32": True}, T - 6 * L, "float16"),
                               ("всё сразу", {"attn32": True, "lin32": True}, T, "float32")):
        st = state(**on)
        patched_run(qs, hot, kw, st)             # учим таблицу, чтобы в счёте не было пересчётов
        out, n = patched_run(qs, hot, kw, st)
        errs[nm] = rel(out, ref)
        want = {"linear": {k: v for k, v in (("float32", lin32), ("float16", T - lin32)) if v}, "attention": {att: L}}
        check("%s: типы умножений и внимания" % nm, n == want, "err=%.2e %s" % (errs[nm], n))
        if nm == "всё сразу":
            check("внимание и слои в fp32 -> бит-в-бит эталон fp32", torch.equal(out, ref))
    check("V1 и V2 точнее узла", errs["V1 внимание"] < errs["узел"] and errs["V2 слои"] < errs["узел"])
    st = state(txt32=True)
    real, seen = qs._Runner._fp32, set()

    def spy(self, mod, key, x32, ain):
        seen.add(key)
        return real(self, mod, key, x32, ain)
    with tq.swap(qs._Runner, "_fp32", spy):
        patched_run(qs, hot, kw, st)
    b1 = hot.transformer_blocks[1]
    names = {id(m): n for n, m in b1.named_modules()}
    check("V3: ровно 6 слоёв текстового потока в каждом блоке", seen == {"b%d.%s" % (i, k) for i in range(L) for k in (
        "attn.add_q", "attn.add_k", "attn.add_v", "attn.to_add_out", "txt_mlp.fc1", "txt_mlp.fc2")}, len(seen))
    keys = {}

    def spy2(self, mod, key, *a, **k):
        if id(mod) in names:
            keys[names[id(mod)]] = key[3:]
        return lin(self, mod, key, *a, **k)
    lin = qs._Runner.lin
    with tq.swap(qs._Runner, "lin", spy2):
        patched_run(qs, hot, kw, state())
    check("имена слоёв модели и ключи узла совпадают с таблицей сценария", keys == rb.NODE_LAYERS, len(keys))
    os.environ[qs.DIAG_ENV["attn32"]] = "yes"
    try:
        qs._State("t/", persist=False)
        bad = False
    except ValueError as e:
        bad = str(e)
    del os.environ[qs.DIAG_ENV["attn32"]]
    check("КОНТРОЛЬ: неверное значение переменной -> ошибка, а не молчание", bad, bad)
    k = tq.inputs(mask=True)
    r = run(hot, k)
    for nm, on in (("V1", {"attn32": True}), ("V3", {"txt32": True})):
        e = rel(patched_run(qs, hot, k, state(**on))[0], r)
        check("%s с маской текста: отн. L2 <= 1 %%" % nm, e <= tq.GATE, "err=%.2e" % e)

    print("\n-- округление до 8 битов против torch .to(bfloat16)")
    g = torch.Generator().manual_seed(1)
    bits = torch.randint(-2 ** 31, 2 ** 31 - 1, (4_000_000,), generator=g, dtype=torch.int64).to(torch.int32)
    ties = ((torch.randint(0, 2 ** 15, (200_000,), generator=g) << 16) | 0x8000).to(torch.int32)
    for nm, i in (("4 млн случайных двоичных значений", bits), ("200 тыс. точных середин", ties), ("они же отрицательные", ties | -2 ** 31)):
        x = i.view(torch.float32)
        a, b = rb.round8(x), x.to(torch.bfloat16).float()
        nan = torch.isnan(x)
        eq = torch.equal(a[~nan].view(torch.int32), b[~nan].view(torch.int32)) and bool(torch.isnan(a[nan]).all())
        check("%s: бит-в-бит" % nm, eq, "NaN среди них %d" % int(nan.sum()))
    sp = torch.tensor([0x7FFFFFFF, 0x7FC00000, 0x7F800000, 0x7F7FFFFF, 0, 1, 0x8000, 0x18000], dtype=torch.int32)
    sp = torch.cat((sp, sp | -2 ** 31)).view(torch.float32)
    a, b = rb.round8(sp), sp.to(torch.bfloat16).float()
    nn = ~torch.isnan(sp)
    check("особые значения: NaN карты 0x7FFFFFFF, inf, нули, денормалы", torch.isnan(a[~nn]).all() and torch.equal(
        a[nn].view(torch.int32), b[nn].view(torch.int32)), int((~nn).sum()))
    x = ties.view(torch.float32)
    x = x[torch.isfinite(x)]
    up = ((x.view(torch.int32) + 0x8000) & -0x10000).view(torch.float32)
    check("КОНТРОЛЬ: «середину всегда вверх» от чётного отличается", not torch.equal(up, x.to(torch.bfloat16).float()))
    check("КОНТРОЛЬ: отбрасывание битов отличается", not torch.equal((bits & -0x10000).view(torch.float32)[:999],
                                                                     bits.view(torch.float32)[:999].to(torch.bfloat16).float()))
    try:
        rb.round8(torch.zeros(3, dtype=torch.float16))
        bad = False
    except TypeError:
        bad = True
    check("КОНТРОЛЬ: не fp32 на входе -> ошибка", bad)

    print("\n-- замены методов для V4-V7")
    check("исходник блока модели — тот, с которого снята копия", rb.block_source_md5(qm) == rb.BLOCK_MD5, rb.block_source_md5(qm))
    for nm, k in (("2512", kw), ("Edit", tq.inputs(refs=True)), ("батч 2 + маска", tq.inputs(2, False, True))):
        r = run(hot, k)
        with Put(hot, "V7", None, block_rnd=lambda kind, t: t):
            o = run(hot, k)
        check("копия блока без округлений = штатный блок бит-в-бит (%s)" % nm, torch.equal(o, r))

    class NoOp(rb.Rounder):
        def bits8(self, kind, x):
            return x

        def half(self, kind, x, s):
            return x

        def weight(self, kind, w32, w16):
            return w32
    for kind in ("V4", "V5", "V7"):
        with Put(hot, kind, NoOp(), block_rnd=lambda kind, t: t):
            o = run(hot, kw)
        check("%s без самих округлений = эталон бит-в-бит" % kind, torch.equal(o, ref))
    with Put(hot, "V6", NoOp()):
        o = run(hot, kw)
    check("V6 без округления ~ эталон (смещение прибавлено отдельно)", rel(o, ref) < 1e-5, "err=%.2e" % rel(o, ref))

    st = state()
    patched_run(qs, hot, kw, st)
    e_node = rel(patched_run(qs, hot, kw, st)[0], ref)
    e = {}
    # в маленькой модели матрицы уже хранятся в fp16 — чтобы V4 было что округлять, чуть сдвигаем веса
    fine = tq.build(True)
    for p in fine.parameters():
        if p.ndim == 2:
            p.data = p.data.float() * (1 + 2 ** -13)
    for kind in ("V4", "V5", "V6", "V7"):
        model, r0 = (fine, run(fine, kw)) if kind == "V4" else (hot, ref)
        rnd, spyt = rb.Rounder(), SeenTypes()
        with Put(model, kind, rnd, st.exp), spyt:
            o = run(model, kw)
        e[kind] = rel(o, r0)
        rep = rnd.report()
        want = {"V4": {"вес": 12 * L}, "V5": {"вход": 12 * L}, "V6": {"выход": 12 * L},
                "V7": {"вход": T, "вес": T, "смещение": T, "поток": 4 * L + 2}}[kind]
        ok = tq.fin(o) and rnd.n == want and all(v["off_grid"] == 0 and v["changed"] > 0.5 for k, v in rep.items()
                                                 if k in want and (kind, k) != ("V7", "вес"))
        check("%s: число округлений, доля изменённых, всё на сетке, выход конечен" % kind, ok, "err=%.2e %s" % (e[kind], rep))
        check("%s: типа bf16 нет ни в одном результате" % kind, not any("bfloat16" in t for t in spyt.seen), sorted(spyt.seen))
    spyt = SeenTypes()
    with spyt:
        bf = rel(run(hot, kw, torch.bfloat16), ref)
    check("КОНТРОЛЬ: в настоящем bf16 тот же детектор bf16 видит", "torch.bfloat16" in spyt.seen)
    check("V7 — мерка того же порядка, что настоящий bf16, и не мягче его", bf / 5 < e["V7"] <= 1.1 * bf,
          "V7 %.2e, настоящий bf16 %.2e, узел %.2e" % (e["V7"], bf, e_node))
    check("V5 и V6 меньше V7 (11 битов против 8)", max(e["V5"], e["V6"]) < e["V7"], "V4 %.2e V5 %.2e V6 %.2e" % (e["V4"], e["V5"], e["V6"]))

    class Lie(rb.Rounder):
        def bits8(self, kind, x):
            self._note(kind, x, x, lambda a: (a.view(torch.int32) & 0xFFFF) == 0)
            return x
    rnd = Lie()
    with Put(hot, "V7", rnd):
        run(hot, kw)
    rep = rnd.report()
    check("КОНТРОЛЬ: отключённое округление видно по счётчикам", rep["вход"]["changed"] == 0 and rep["вход"]["off_grid"] > 0, rep["вход"])
    rnd = rb.Rounder()
    big = torch.tensor([[1e6, 3.0, 1e-3]])
    y = rnd.half("вход", big, qs._scale_for(qs._absmax(big), 0))
    check("значения за пределами fp16: масштаб степенью двойки, без inf", tq.fin(y) and abs(float(y[0, 0]) / 1e6 - 1) < 1e-3
          and not tq.fin(big.to(torch.float16)), y.tolist())

    print("\n-- настоящий код ComfyUI-GGUF: слой Q5_K с LoRA")
    gops = load_gguf()
    import gguf
    g = torch.Generator().manual_seed(7)
    blocks = torch.randint(0, 256, (128, 176), dtype=torch.uint8, generator=g)
    blocks[:, 0:4] = torch.tensor([1e-4, 2e-4], dtype=torch.float16).view(torch.uint8)       # d и dmin, как у настоящих весов
    shape = torch.Size((128, 256))
    diff = torch.randn(shape, generator=g) * 1e-3
    lin = gops.GGMLOps.Linear(256, 128)
    w = gops.GGMLTensor(blocks, tensor_type=gguf.GGMLQuantizationType.Q5_K, tensor_shape=shape,
                        patches=[([(1.0, ("diff", (diff,)), 1.0, None, None)], "k")])
    lin.weight = torch.nn.Parameter(w, requires_grad=False)
    lin.bias = torch.nn.Parameter(gops.GGMLTensor(torch.randn(128, generator=g), tensor_type=gguf.GGMLQuantizationType.F32,
                                                  tensor_shape=torch.Size((128,))), requires_grad=False)
    x = torch.randn(1, 50, 256, generator=g) * 20
    with torch.inference_mode():
        r0 = lin(x)
        check("слой GGUF распакован и посчитан, LoRA учтена", tq.fin(r0) and lin.is_ggml_quantized() and rel(
            lin.get_weight(lin.weight, torch.float32) - diff, lin.get_weight(gops.GGMLTensor(
                blocks, tensor_type=gguf.GGMLQuantizationType.Q5_K, tensor_shape=shape), torch.float32)) < 1e-5, tuple(r0.shape))
        for kind in ("V4", "V5", "V7"):
            o = rb.rounded_linear(qs, NoOp(), kind, lin, 0)(x)
            check("%s без округления = штатный слой GGUF бит-в-бит" % kind, torch.equal(o, r0))
        for kind in ("V4", "V5", "V6", "V7"):
            rnd = rb.Rounder()
            o = rb.rounded_linear(qs, rnd, kind, lin, 0)(x)
            rep = rnd.report()
            check("%s на слое GGUF: округление действует" % kind, 0 < rel(o, r0) < 0.05 and all(
                v["off_grid"] == 0 for v in rep.values() if "off_grid" in v), "err=%.2e %s" % (rel(o, r0), rep))
        lin.weight.patches = []
        rnd = rb.Rounder()
        rb.rounded_linear(qs, rnd, "V4", lin, 0)(x)
        check("без LoRA веса эталона и узла совпадают (GGUF считает распаковку в fp16 для обоих)",
              rnd.report()["вес"]["changed"] == 0, rnd.report()["вес"])

    print("\n-- запрещённый тип останавливается до счёта")
    for dt in (torch.bfloat16, torch.float16):
        done = []
        fn = torch.nn.functional.linear
        torch.nn.functional.linear = lambda *a, **k: (done.append(1), fn(*a, **k))[1]
        try:
            with rb.Types():
                torch.nn.functional.linear(torch.ones(1, 2, dtype=dt), torch.ones(2, 2, dtype=dt))
            stopped = False
        except RuntimeError as ex:
            stopped = str(ex)
        finally:
            torch.nn.functional.linear = fn
        check("%s: %s" % (dt, "остановлен, умножения не было" if dt == torch.bfloat16 else "КОНТРОЛЬ: разрешён"),
              (bool(stopped) and not done) if dt == torch.bfloat16 else (not stopped and done), stopped)

    print("\n-- тип счёта, оставшийся от соседней ветки (мелочь Q0)")

    class Holder(torch.nn.Module):
        def __init__(self, dm):
            super().__init__()
            self.diffusion_model, self.manual_cast_dtype, self.device = dm, torch.float32, torch.device("cpu")

        def get_dtype(self):
            return torch.bfloat16

        def get_dtype_inference(self):
            return self.manual_cast_dtype
    for nm, mod, good in (("новый узел", qs, True), ("КОНТРОЛЬ: прежний узел", orig, False)):
        cpu = torch.device("cpu")
        base = comfy.model_patcher.ModelPatcher(Holder(hot), cpu, cpu)
        other = base.clone()
        other.set_model_compute_dtype(torch.float16)
        other.patch_model()
        p = mod.Cmp50QwenSafe().patch(base, "fp16-safe", True, "dt")[0]
        kept = p.patches_uuid == base.patches_uuid and "manual_cast_dtype" not in p.object_patches
        other.unpatch_model()
        check("%s: %s" % (nm, "лишней перезагрузки весов нет" if good else "перезагрузка была бы"), kept is good)
        own = base.clone()
        own.set_model_compute_dtype(torch.float16)
        p = mod.Cmp50QwenSafe().patch(own, "fp16-safe", True, "dt")[0]
        check("%s: свой fp16 этой ветки по-прежнему заменяется на fp32" % nm.split(": ")[-1], p.object_patches.get("manual_cast_dtype") == torch.float32)

    print("\nИТОГ: %d/%d" % (sum(tq.RES), len(tq.RES)), "PASS" if all(tq.RES) else "FAIL")
    return 0 if all(tq.RES) else 1


if __name__ == "__main__":
    sys.exit(main())
