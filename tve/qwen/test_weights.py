# -*- coding: utf-8 -*-
"""Проверки qwen_weights.py на настоящем коде ComfyUI 0.43.0 и ComfyUI-GGUF, веса синтетические и маленькие.

CPU:       PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_weights.py
RTX 3070:  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=0 python test_weights.py --cubin test_bin/gguf_dequant_sm86.cubin   (до 1 ГБ, ~20 с)
           тот же запуск с --cubin test_bin/gguf_dequant_sm75.ptx: код, собранный под sm_75, драйвер переводит под эту карту
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CUB = None
if "--cubin" in sys.argv:
    i = sys.argv.index("--cubin")
    CUB = os.path.abspath(sys.argv[i + 1])
    del sys.argv[i:i + 2]
if "--node" not in sys.argv:
    sys.argv += ["--node", os.path.join(HERE, "qwen_safe.py")]
sys.path.insert(0, HERE)
import functools  # noqa: E402
import importlib.util  # noqa: E402
import types  # noqa: E402


class Absent:
    """Пакеты, которых нет в окружении с CUDA (нужны только импортам ComfyUI, в проверках не участвуют)."""
    ROOTS = ("safetensors", "transformers", "sentencepiece", "tokenizers", "pydantic", "aiohttp")

    def find_spec(self, name, path=None, target=None):
        return importlib.util.spec_from_loader(name, self) if name.split(".")[0] in self.ROOTS else None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__getattr__ = lambda a: (_ for _ in ()).throw(AttributeError(a)) if a.startswith("__") else type(a, (), {})
        return m

    def exec_module(self, module):
        pass


sys.meta_path.append(Absent())                          # в конце списка: настоящие пакеты находятся раньше
if CUB:
    import torchvision  # noqa: E402,F401  (до заглушек: иначе он возьмёт заглушку av)
import test_qwen_safe_cpu as tq  # noqa: E402  (заглушки и настоящие классы; копии из Q1d)
import test_diag_cpu as td  # noqa: E402
import torch  # noqa: E402
import comfy.ldm.qwen_image.model as qm  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402

qs, check, rel, fin = tq.qs, tq.check, tq.rel, tq.fin
DEV = torch.device("cuda:0" if CUB else "cpu")
ENV = {"lora": "CMP50_QWEN_LORA_BRANCH", "kernel": "CMP50_QWEN_GGUF_KERNEL"}
gops = td.load_gguf()
import gguf  # noqa: E402
QT = gguf.GGMLQuantizationType
gguf.GGML_QUANT_SIZES.update({QT.Q6_K: (256, 210), QT.Q8_0: (32, 34), QT.Q4_K: (256, 144)})
dequant = sys.modules[gops.dequantize_tensor.__module__]
STOCK = gops.dequantize_tensor


CENTER = False      # режим внимания узла: False — off (как в v1), True — center (основной с v3)


def state(tag="t/", **on):
    for k, var in ENV.items():
        os.environ[var] = "1" if on.get(k) else "0"
    if CUB:
        os.environ["CMP50_GGUF_CUBIN"] = CUB
    try:
        return qs._State(tag, persist=False, center=CENTER)
    finally:
        for var in ENV.values():
            del os.environ[var]


def bits(t):
    return t.contiguous().view(torch.int16)


def half_bytes(v):
    return v.to(torch.float16).contiguous().view(torch.uint8).reshape(*v.shape[:-1], -1)


def quantize(w, qt):
    """Грубое, но верное по раскладке квантование: нужен настоящий формат блока, а не качество."""
    if qt is QT.Q8_0:
        x = w.float().reshape(-1, 32)
        d = half_bytes(x.abs().amax(1, keepdim=True).clamp(min=1e-7) / 127)
        q = (x / d.view(torch.float16).float()).round().clamp(-128, 127).to(torch.int8).view(torch.uint8)
        return torch.cat([d, q], 1)
    x = w.float().reshape(-1, 256)
    top = x.abs().amax(1, keepdim=True).clamp(min=1e-6)
    if qt is QT.Q6_K:
        d = half_bytes(top / 31 / 127)
        df = d.view(torch.float16).float()
        sc = (x.reshape(-1, 16, 16).abs().amax(2) / 31 / df).ceil().clamp(1, 127)
        q = (x.reshape(-1, 16, 16) / (df[:, :, None] * sc[:, :, None])).round().clamp(-32, 31).reshape(-1, 8, 32).to(torch.int32) + 32
        n = x.shape[0]
        lo, hi = q & 15, q >> 4
        ql = torch.stack([lo[:, 4 * i + h] | lo[:, 4 * i + 2 + h] << 4 for i in (0, 1) for h in (0, 1)], 1).reshape(n, 128)
        qh = torch.stack([sum(hi[:, 4 * i + r] << (2 * r) for r in range(4)) for i in (0, 1)], 1).reshape(n, 64)
        return torch.cat([ql.to(torch.uint8), qh.to(torch.uint8), sc.to(torch.int8).view(torch.uint8), d], 1)
    assert qt is QT.Q5_K
    n = x.shape[0]
    rows = x.reshape(n, 8, 32)
    amp = rows.abs().amax(2)
    d, m = half_bytes(top * 2 / 31 / 63), half_bytes(top / 63)
    df, mf = d.view(torch.float16).float(), m.view(torch.float16).float()
    mn = (amp / mf).ceil().clamp(1, 63)
    sc = (2 * amp / 31 / df).ceil().clamp(1, 63)
    q = ((rows + (mf * mn)[:, :, None]) / (df * sc)[:, :, None]).round().clamp(0, 31).to(torch.int32)
    sc, mn = sc.to(torch.int32), mn.to(torch.int32)
    s = torch.cat([sc[:, :4] | (sc[:, 4:] & 0x30) << 2, mn[:, :4] | (mn[:, 4:] & 0x30) << 2, (sc[:, 4:] & 15) | (mn[:, 4:] & 15) << 4], 1)
    qh = sum((q[:, k] >> 4) << k for k in range(8))
    qs_ = torch.cat([(q[:, 2 * g] & 15) | (q[:, 2 * g + 1] & 15) << 4 for g in range(4)], 1)
    return torch.cat([d, m, s.to(torch.uint8), qh.to(torch.uint8), qs_.to(torch.uint8)], 1)


def ggml(data, qt, shape, patches=()):
    return gops.GGMLTensor(data, tensor_type=qt, tensor_shape=torch.Size(shape), patches=list(patches))


def lora(shape, r, size, g, alpha=None, dt=torch.float32, **kw):
    up, down = torch.randn(shape[0], r, generator=g), torch.randn(r, shape[1], generator=g)
    k = (size / (up @ down).norm()) ** 0.5
    w = [(up * k).to(dt), (down * k).to(dt), alpha, kw.get("mid"), kw.get("dora"), kw.get("reshape")]
    return LoRAAdapter(set(), tuple(w))


def patch(v, strength=1.0, model=1.0, offset=None, fn=None):
    return (strength, v, model, offset, fn)


def layer(w, qt, patches=(), bias=None):
    lin = gops.GGMLOps.Linear(w.shape[1], w.shape[0])
    data = quantize(w, qt) if qt is not QT.F16 else w.to(torch.float16)
    lin.weight = torch.nn.Parameter(ggml(data.to(DEV), qt, w.shape, [(list(patches), "k")] if patches else []), requires_grad=False)
    if bias is not None:
        lin.bias = torch.nn.Parameter(ggml(bias.to(DEV), QT.F32, bias.shape), requires_grad=False)
    return lin


# ---------------------------------------------------------------- ядро

def kernel_tests():
    print("\n-- ядро распаковки: бит в бит с torch (%s)" % os.path.basename(CUB))
    ext = state(kernel=True).ext
    ext.hook(gops.GGMLOps.Linear(2, 2))
    g = torch.Generator().manual_seed(1)
    n = 40003            # не кратно 32 блокам: последняя группа неполная
    for qt in (QT.Q5_K, QT.Q6_K, QT.Q8_0):
        nv, nb = gguf.GGML_QUANT_SIZES[qt]
        good = quantize(torch.randn(n, nv, generator=g) * torch.logspace(-5, 3, n)[:, None], qt)
        wild = torch.randint(0, 256, (n, nb), dtype=torch.uint8, generator=g)      # любые биты, в том числе inf, NaN и субнормальные d
        for name, data in (("веса", good), ("случайные биты", wild)):
            t = ggml(data.to(DEV), qt, (n, nv))
            a = STOCK(t, torch.float16)
            with ext.scope():
                b, b32 = gops.dequantize_tensor(t, torch.float16), gops.dequantize_tensor(t, torch.float32)
            check("%s, %s: %d значений бит в бит" % (qt.name, name, a.numel()), torch.equal(bits(a), bits(b)) and b.shape == a.shape
                  and torch.equal(bits(b32.half()), bits(a)) and b32.dtype == torch.float32,
                  "конечных %.1f%%" % (100 * float(torch.isfinite(a).float().mean())))
        ref = STOCK(ggml(good.to(DEV), qt, (n, nv)), torch.float16)
        miss = 0
        for byte in range(nb):                         # испорчен один бит в каждом байте блока по очереди, блок каждый раз другой
            bad = good[25000:25400].clone()      # веса порядка 1: далеко от субнормальных
            bad[byte, byte] ^= 4
            with ext.scope():
                o = gops.dequantize_tensor(ggml(bad.to(DEV), qt, (400, nv)), torch.float16)
            d = (bits(o) != bits(ref[25000:25400])).any(1)
            miss += int(not (bool(d[byte]) and int(d.sum()) == 1))
        check("%s КОНТРОЛЬ: испорченный бит любого из %d байтов виден, и только в своём блоке" % (qt.name, nb), miss == 0, "не поймано %d" % miss)
        one = STOCK(ggml(good.to(DEV), qt, (n, nv)), torch.float16, torch.float32)     # счёт в fp32 с одним округлением в конце
        diff = int((bits(one) != bits(ref)).sum())
        check("%s КОНТРОЛЬ: другой порядок округлений %s" % (qt.name, "ничего не меняет (действие одно)" if qt is QT.Q8_0 else "сверка видит"),
              (diff == 0) if qt is QT.Q8_0 else diff > 1000, "отличается %d значений" % diff)
    print("\n-- что ядру не подходит, идёт штатно")
    before = dict(ext.n_kernel)
    good = quantize(torch.randn(8, 256, generator=g), QT.Q5_K).to(DEV)
    q4 = torch.randint(0, 100, (8, 144), dtype=torch.uint8, generator=g).to(DEV)
    off = torch.cat([torch.zeros(2, dtype=torch.uint8, device=DEV), good.reshape(-1)])[2:].reshape(good.shape)
    with ext.scope():
        for name, t, dd in (("Q4_K", ggml(q4, QT.Q4_K, (8, 256)), None), ("вход не по границе 4 байтов", ggml(off, QT.Q5_K, (8, 256)), None),
                            ("распаковка в fp32 по выбору загрузчика", ggml(good, QT.Q5_K, (8, 256)), torch.float32),
                            ("F32", ggml(torch.ones(4, device=DEV), QT.F32, (4,)), None)):
            a, b = STOCK(t, torch.float16, dd), gops.dequantize_tensor(t, torch.float16, dd)
            check(name + ": штатный результат, ядро не вызывалось", torch.equal(a, b) and ext.n_kernel == before)
    gops.dequantize_tensor(ggml(good, QT.Q5_K, (8, 256)), torch.float16)
    check("вне scope ядро не вызывается", ext.n_kernel == before)
    for env in ("нет_такого.cubin", None):
        e2 = state(kernel=True).ext
        os.environ["CMP50_GGUF_CUBIN"] = env or ""
        with e2.scope():
            b = gops.dequantize_tensor(ggml(good, QT.Q5_K, (8, 256)), torch.float16)
        os.environ["CMP50_GGUF_CUBIN"] = CUB
        check("%s: штатная распаковка, без падения" % ("файла ядра нет" if env else "ядро sm_75 на карте другой серии"),
              torch.equal(b, STOCK(ggml(good, QT.Q5_K, (8, 256)), torch.float16)) and not e2.n_kernel and e2.n_stock == {"Q5_K": 1})


# ---------------------------------------------------------------- слой с LoRA

def lin_out(st, lin, x, key="k"):
    run = qs._Runner(st)
    with torch.inference_mode(), (st.ext.scope() if st.ext else qs.contextlib.nullcontext()):
        y = run.true(*run.lin(lin, key, src=qs._Src(x)))
    return y, run.analyse()


def layer_tests():
    print("\n-- слой с LoRA против точного ответа (вес + LoRA в fp64)")
    g = torch.Generator().manual_seed(2)
    w = torch.randn(512, 512, generator=g) / 512 ** 0.5
    bias = torch.randn(512, generator=g)
    x = torch.randn(1, 700, 512, generator=g) * 30
    x[..., 7] *= 3e4                                   # канал-выброс, как у настоящей модели
    x = x.to(DEV)

    def exact(lin, loras):
        ww = STOCK(lin.weight, torch.float16).as_subclass(torch.Tensor).double()
        for v, k in loras:
            ww = ww + (v.weights[0].double() @ v.weights[1].double()).to(DEV) * k
        return torch.nn.functional.linear(x.double(), ww, bias.double().to(DEV))
    small, big = lora((512, 512), 16, 0.05 * w.norm(), g, alpha=8.0, dt=torch.float16), lora((512, 512), 4, 30 * w.norm(), g)
    tiny = LoRAAdapter(set(), (small.weights[0].double() * 1e5, small.weights[1].double() * 1e-5, 8.0, None, None, None))
    cases = [("одна LoRA, alpha/ранг", [patch(small)], [(small, 0.5)]),
             ("две LoRA разного ранга и силы", [patch(small, 0.7), patch(big, -0.02)], [(small, 0.35), (big, -0.02)]),
             ("LoRA в 30 раз больше веса", [patch(big)], [(big, 1.0)]),
             ("матрицы с перекосом 1e5 / 1e-5", [patch(tiny)], [(tiny, 0.5)])]
    for qt in (QT.Q5_K, QT.Q8_0):
        for name, ps, exact_l in cases:
            lin = layer(w, qt, ps, bias)
            ref = exact(lin, exact_l)
            y0, _ = lin_out(state(), lin, x)
            sb = state(lora=True)
            y1, a1 = lin_out(sb, lin, x)
            y1b, _ = lin_out(sb, lin, x)
            sb.ext.drop_branch = True
            yd, _ = lin_out(sb, lin, x)
            e0, e1, ed = rel(y0, ref), rel(y1, ref), rel(yd, ref)
            check("%s, %s" % (qt.name, name), e1 < 6e-4 and (e1 <= 1.05 * e0 or not e0 < 1) and ed > 20 * e1 and torch.equal(y1, y1b) and sb.ext.n_branch == 3
                  and len(sb.ext.cache) == 1, "ошибка: ветка %.1e, прежний путь %.1e, КОНТРОЛЬ без ветки %.1e" % (e1, e0, ed))
            assert y1.dtype == torch.float32 and all(f and o for _, f, o in a1)
    print("\n-- вес ветка не округляет: ошибка веса против канала-выброса")
    lin = layer(w, QT.Q5_K, [patch(small)], bias)
    one = torch.zeros(1, 1, 512, device=DEV)
    one[..., 7] = 1e6                                  # выход = один столбец веса, входы и накопление точны
    xs, x = x, one
    ref = exact(lin, [(small, 0.5)])
    e0, e1 = rel(lin_out(state(), lin, one)[0], ref), rel(lin_out(state(lora=True), lin, one)[0], ref)
    x = xs
    check("один столбец веса: ветка не хуже прежнего пути", e1 < 3e-4, "ветка %.1e, прежний путь %.1e" % (e1, e0))

    print("\n-- чужие заплаты идут штатно, с записью в журнал")
    d = torch.randn(512, 512, generator=g) * 1e-3
    conv = LoRAAdapter(set(), (torch.randn(512, 4, 1, 1, generator=g), torch.randn(4, 512, 1, 1, generator=g), None, None, None, None))
    from comfy.weight_adapter.loha import LoHaAdapter
    from comfy.weight_adapter.lokr import LoKrAdapter
    f4 = [torch.randn(*s, generator=g) * 0.1 for s in ((512, 4), (4, 512), (512, 4), (4, 512))]
    loha = LoHaAdapter(set(), (f4[0], f4[1], None, f4[2], f4[3], None, None, None))
    lokr = LoKrAdapter(set(), (torch.randn(8, 8, generator=g) * .1, torch.randn(64, 64, generator=g) * .1) + (None,) * 7)
    sv = small.weights
    for name, ps in (("diff", [patch(("diff", (d,)))]), ("LoRA + diff", [patch(small), patch(("diff", (d,)))]), ("loha", [patch(loha)]),
                     ("lokr", [patch(lokr)]), ("dora", [patch(LoRAAdapter(set(), (*sv[:4], w.norm(dim=0, keepdim=True), None)))]),
                     ("mid", [patch(LoRAAdapter(set(), (*sv[:3], torch.zeros(16, 16, 1, 1), None, None)))]),
                     ("свёртка", [patch(conv)]), ("сила модели 0.5", [patch(small, model=0.5)]), ("сдвиг", [patch(lora((256, 512), 4, 1, g), offset=(0, 0, 256))]),
                     ("функция", [patch(small, fn=lambda t: t * 2)]), ("нулевая сила", [patch(small, 0.0)]), ("чужая форма", [patch(lora((256, 256), 4, 1, g))])):
        lin = layer(w, QT.Q6_K, ps, bias)
        s0, s1 = state(), state(lora=True)
        with tq.swap(qs, "LOG", qs.LOG), Log() as log:
            a, b = lin_out(s0, lin, x)[0], lin_out(s1, lin, x)[0]
            lin_out(s1, lin, x)
        check("%s: бит в бит прежний путь" % name, torch.equal(a, b) and not s1.ext.n_branch and "k" in s1.ext.why and log.n == 1, s1.ext.why.get("k"))
    lin = layer(w, QT.Q6_K, [patch(small)], bias)
    real = lin.get_weight
    for name, wraps, branch in (("functools.wraps", True, 1), ("без следа", False, 0)):
        def mine(self, *a, _f=real.__func__, **k):
            return _f(self, *a, **k)
        lin.get_weight = types.MethodType(functools.wraps(real.__func__)(mine) if wraps else mine, lin)
        s1 = state(lora=True)
        with Log() as log:
            y = lin_out(s1, lin, x)[0]
            lin_out(s1, lin, x)
        check("get_weight слоя обёрнут (%s): %s" % (name, "ветка работает" if branch else "штатный путь и одна запись"), rel(
            y, lin_out(state(), lin, x)[0]) < 1e-3 and s1.ext.n_branch == 2 * branch and log.n == len(s1.ext.why) == 1 - branch, s1.ext.why)
    del lin.get_weight
    lin = layer(w, QT.Q6_K, (), bias)
    s1 = state(lora=True)
    check("слой без LoRA: бит в бит прежний, журнал молчит", torch.equal(lin_out(state(), lin, x)[0], lin_out(s1, lin, x)[0])
          and not s1.ext.why and not s1.ext.n_branch)

    print("\n-- страж, память, смена LoRA")
    lin = layer(w, QT.Q5_K, [patch(small)], bias)
    hot = x * 1e6                                      # |Wx| и ветка далеко за 65504
    y, a = lin_out(state(lora=True), lin, hot)
    check("вход 1e12: ветка не переполняется", fin(y) and all(o for *_, o in a), "|y|max %.1e" % float(y.abs().max()))
    for which in (1, 2, 3):                            # 1 — основное умножение, 2 и 3 — ветка
        st = state(lora=True)
        n, real = [0], qs._gemm16

        def poison(u, v):
            n[0] += 1
            o = real(u, v)
            return o.index_fill_(-1, torch.zeros(1, dtype=torch.long, device=o.device), float("inf")) if n[0] == which else o

        def once(run):
            return run.true(*run.lin(lin, "k", src=qs._Src(x)))
        with tq.swap(qs, "_gemm16", poison), torch.inference_mode():
            y = qs._run_sub(st, "s", once, None)
        check("подложенный inf в умножении %d: страж пересчитал" % which, fin(y) and st.recomputes == 1 and n[0] == 6
              and rel(y, lin_out(state(lora=True), lin, x)[0]) < 1e-3, st.report())
    st = state(lora=True)
    y1 = lin_out(st, lin, x)[0]
    br = st.ext.cache["k"][2]
    lin_out(st, lin, x)
    same = st.ext.cache["k"][2] is br
    lin.weight.patches = [([patch(small, 0.2)], "k")]
    y2 = lin_out(st, lin, x)[0]
    check("A и B готовятся один раз; другая сила LoRA — заново", same and st.ext.cache["k"][2] is not br and not torch.equal(y1, y2)
          and rel(y2, lin_out(state(lora=True), lin, x)[0]) == 0)
    st.ext.release()
    check("после выгрузки модели память отдана", not st.ext.cache and st.ext.on_card == 0)
    check("распаковка не портит заплаты слоя", len(lin.weight.patches) == 1 and len(lin.weight.patches[0][0]) == 1)
    if CUB:
        st = state(lora=True)
        seen = set()
        for k in (0.1, 0.2, 0.3):
            lin.weight.patches = [([patch(small, k)], "k")]
            lin_out(st, lin, x)
            seen.add(st.ext.on_card)
        check("сила LoRA менялась трижды: учёт занятой памяти не растёт", len(seen) == 1 and min(seen) > 0, seen)
        lin.weight.patches = [([patch(small, 0.2)], "k")]
        os.environ["CMP50_QWEN_LORA_CACHE_MB"] = "0"
        st = state(lora=True)
        del os.environ["CMP50_QWEN_LORA_CACHE_MB"]
        y3 = lin_out(st, lin, x)[0]
        check("места на карте нет: A и B в ОЗУ, ответ тот же", torch.equal(y2, y3) and st.ext.on_card == 0 and st.ext.in_ram > 0
              and st.ext.cache["k"][2].a.device.type == "cpu", st.ext.report())


class Log:
    """Сколько строк «stock way» ушло в журнал."""

    def __enter__(self):
        import logging
        self.n, me = 0, self

        class H(logging.Handler):
            def emit(self, r):
                me.n += "the stock way" in r.getMessage()
        self.lg, self.h = logging.getLogger("cmp50_turing"), H()
        self.lv = self.lg.level
        self.lg.setLevel(logging.INFO)
        self.lg.propagate = False
        self.lg.addHandler(self.h)
        return self

    def __exit__(self, *a):
        self.lg.removeHandler(self.h)
        self.lg.setLevel(self.lv)
        self.lg.propagate = True


# ---------------------------------------------------------------- модель целиком

def gguf_model(hot=True, with_lora=True, ch=(16, 4), lora_k=0.05, zero=()):
    """Маленькая Qwen-Image на настоящих слоях GGUF: Q5_K, Q6_K, Q8_0 вперемешку и LoRA на всех 12 слоях каждого блока."""
    src = tq.fill(qm.QwenImageTransformer2DModel(
        patch_size=2, in_channels=ch[0], out_channels=ch[1], num_layers=tq.LAYERS, attention_head_dim=tq.DH, num_attention_heads=tq.HEADS,
        joint_attention_dim=tq.JDIM, axes_dims_rope=(8, 12, 12), dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast), hot,
        bias_k=0.02)
    m = qm.QwenImageTransformer2DModel(patch_size=2, in_channels=ch[0], out_channels=ch[1], num_layers=tq.LAYERS, attention_head_dim=tq.DH,
                                       num_attention_heads=tq.HEADS, joint_attention_dim=tq.JDIM, axes_dims_rope=(8, 12, 12),
                                       dtype=torch.float32, device="cpu", operations=gops.GGMLOps)
    g, qts, i = torch.Generator().manual_seed(9), (QT.Q5_K, QT.Q6_K, QT.Q8_0), 0
    keys = {"transformer_blocks.%d.%s.weight" % (b, p) for b in range(tq.LAYERS) for p in td.rb.NODE_LAYERS}
    for name, p in src.state_dict().items():
        if p.ndim == 2 and p.abs().max() > 2.9e4:      # распаковка Q5_K проходит через удвоенный размах и обязана уместиться в fp16
            p = p * (2.9e4 / float(p.abs().max()))
        path, leaf = name.rsplit(".", 1)
        mod = m.get_submodule(path)
        if isinstance(mod, torch.nn.Linear):
            quant = leaf == "weight" and p.numel() % 256 == 0
            qt = qts[i % 3] if quant else QT.F16 if leaf == "weight" else QT.F32
            i += quant
            t = ggml(quantize(p, qt) if quant else p.clone(), qt, p.shape)
            if with_lora and name in keys:
                v = lora(p.shape, 4, lora_k * float(p.float().norm()), g, alpha=2.0)
                if name in zero:                        # обученная LoRA может быть нулевой: у последнего блока текст никуда не идёт
                    v.weights[0].zero_()
                t.patches = [([patch(v)], name)]
            setattr(mod, leaf, torch.nn.Parameter(t, requires_grad=False))
        else:
            setattr(mod, leaf, torch.nn.Parameter(p.clone(), requires_grad=False))
    if DEV.type == "cuda":
        for mod in m.modules():
            for leaf, p in list(mod._parameters.items()):
                if p is not None:
                    mod._parameters[leaf] = torch.nn.Parameter(p.to(DEV), requires_grad=False)
    return m.eval()


def model_run(m, st, kw):
    kw = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in kw.items()}
    if st is None:
        return tq.run(m, kw)
    with tq.patched(m, st), (st.ext.scope() if st.ext else qs.contextlib.nullcontext()):
        return tq.run(m, kw)


def model_tests():
    print("\n-- модель целиком, внимание %s: " % ("center" if CENTER else "off") + "GGUF Q5_K/Q6_K/Q8_0 + LoRA на 48 слоях; эталон — штатный fp32 (вес + LoRA в fp32)")
    kw = tq.inputs()
    for nm, hot in (("обычная", False), ("горячая (выходы > 65504)", True)):
        m = gguf_model(hot)
        ref = model_run(m, None, kw)
        outs, sts, kept = {}, {}, {}
        for tag, on in (("прежний", {}), ("ядро", {"kernel": 1}), ("ветка", {"lora": 1}), ("ветка+ядро", {"lora": 1, "kernel": 1})):
            st = state(**on)
            if st.ext:
                st.ext.hook(m)
            model_run(m, st, kw)                        # учит таблицу
            outs[tag], sts[tag] = model_run(m, st, kw), st
            kept[tag] = len(st.ext.cache) if st.ext else 0
        st.ext.drop_branch = True
        outs["нет"] = model_run(m, st, kw)
        e = {k: rel(v, ref) for k, v in outs.items()}
        check("%s: ветка точнее прежнего пути или равна, <= 1 %%" % nm, e["ветка"] <= min(1.1 * e["прежний"], 0.01) and fin(outs["ветка"]), e)
        check("%s: КОНТРОЛЬ — без ветки ошибка больше в 5 раз и более" % nm, e["нет"] > 5 * e["ветка"])
        check("%s: ядро ничего не меняет, бит в бит" % nm, torch.equal(outs["ядро"], outs["прежний"]) and torch.equal(outs["ветка"], outs["ветка+ядро"]))
        x = sts["ветка"].ext
        check("%s: веткой посчитаны все 48 слоёв, штатных с LoRA нет" % nm, kept["ветка"] == 48 and not x.why and x.n_branch >= 96, x.report())
        k = sts["ветка+ядро"].ext
        check("%s: распаковка %s" % (nm, "вся ядром" if CUB else "на CPU штатная"), (k.n_kernel and not k.n_stock) if CUB else
              (k.n_stock and not k.n_kernel), k.report())
        if hot:
            check("горячая: страж работал, отката в fp32 нет", sts["ветка"].recomputes > 0 and sts["ветка"].fallbacks == 0, sts["ветка"].report())
            txt = state(lora=True)
            txt.diag["lin32"] = True
            check("слои в fp32 (переключатель): LoRA учтена штатно, ветка не прибавлена второй раз",
                  rel(model_run(m, txt, kw), ref) < 0.01 and txt.ext.n_branch == 0)
            st = state(lora=True)
            st.exp["b0.img_mlp.fc1"] = st.exp["b1.attn.to_q"] = 16
            check("слой, отданный стражем в fp32: то же", rel(model_run(m, st, kw), ref) < 0.01 and st.fp32_layer_calls >= 2)
    m = gguf_model(True, with_lora=False)
    a, st = state(), state(lora=True)
    check("модель без LoRA: ветка не меняет ни бита", torch.equal(model_run(m, a, kw), model_run(m, st, kw)) and st.ext.n_branch == 0)


def switch_tests():
    print("\n-- переключатели и узел")
    check("переменных нет: модуль не загружается", state().ext is None)
    for v, want in (("1", True), ("0", False), ("", False)):
        os.environ[ENV["lora"]] = v
        check("CMP50_QWEN_LORA_BRANCH=%r -> %s" % (v, want), (qs._State("t/", persist=False).ext is not None) is want)
    os.environ[ENV["lora"]] = "yes"
    try:
        qs._State("t/", persist=False)
        bad = False
    except ValueError:
        bad = True
    del os.environ[ENV["lora"]]
    check("непонятное значение — ошибка, а не тихое «выключено»", bad)
    import comfy.model_patcher

    class Holder(torch.nn.Module):
        def __init__(self, dm):
            super().__init__()
            self.diffusion_model, self.manual_cast_dtype, self.device = dm, torch.float32, DEV
    kw = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in tq.inputs().items()}
    m = gguf_model()
    p = comfy.model_patcher.ModelPatcher(Holder(m), DEV, torch.device("cpu"))
    os.environ.update({ENV["lora"]: "1", ENV["kernel"]: "1"})
    q = qs.Cmp50QwenSafe().patch(p, "fp16-safe", True, "q1w")[0]
    for v in ENV.values():
        del os.environ[v]
    st = q.get_attachment("cmp50_qwen_state")
    q.patch_model(load_weights=False) if "load_weights" in comfy.model_patcher.ModelPatcher.patch_model.__code__.co_varnames else q.patch_model()
    w = q.model_options["model_function_wrapper"]

    def apply_model(x, t, **c):
        return m(x, t, transformer_options={}, **c)
    with torch.inference_mode():
        out = w(apply_model, {"input": kw["x"], "timestep": kw["timestep"], "c": {"context": kw["context"]}})
    q.unpatch_model(unpatch_weights=False)
    ref = model_run(m, None, tq.inputs())
    check("узел через ModelPatcher: ветка и распаковка работают внутри прохода", rel(out.float(), ref) < 0.01 and st.ext.n_branch >= 48
          and sum((st.ext.n_kernel if CUB else st.ext.n_stock).values()) > 48, "err=%.1e %s" % (rel(out.float(), ref), st.ext.report()))
    qw = sys.modules[type(st.ext).__module__]
    check("после прохода подмена не действует", qw._TLS.ext is None and len([k for k in sys.modules if "qwen_weights" in k]) == 1)
    n = len(st.ext.cache)
    c = q.clone()
    c.detach(unpatch_all=False)
    kept = len(st.ext.cache)
    c.detach()
    check("выгрузка модели освобождает A и B, смена ветки той же модели — нет", n == kept == 48 and not st.ext.cache, (n, kept))
    m.to(DEV)
    model_run(m, st, tq.inputs())
    n, other = len(st.ext.cache), state(lora=True)
    model_run(m, other, tq.inputs())
    check("начала считать другая модель: прежняя отдаёт A и B", n == 48 and not st.ext.cache and len(other.ext.cache) == 48)


def main():
    if CUB:
        print("карта:", torch.cuda.get_device_name(DEV), "torch", torch.__version__)
        kernel_tests()
    layer_tests()
    global CENTER
    for CENTER in (True, False):
        model_tests()
    switch_tests()
    if CUB:
        print("пик видеопамяти %.0f МиБ" % (torch.cuda.max_memory_reserved() / 2 ** 20))
    print("\nИТОГ: %d/%d" % (sum(tq.RES), len(tq.RES)), "PASS" if all(tq.RES) else "FAIL")
    return 0 if all(tq.RES) else 1


if __name__ == "__main__":
    sys.exit(main())
