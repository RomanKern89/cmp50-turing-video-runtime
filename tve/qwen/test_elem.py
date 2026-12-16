# -*- coding: utf-8 -*-
"""Слитные ядра qwen_elem.cu против пути v4 (код берётся из самого Q1e/qwen_safe.py и qwen_weights.py) и против fp64.
CPU (отказы и прежние цепочки):  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_elem.py
Карта, до 1 ГБ, меньше минуты:  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=0 python test_elem.py --cubin test_bin/qwen_elem_sm86.cubin
"""
import argparse
import importlib.util
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
AP = argparse.ArgumentParser()
AP.add_argument("--cubin", default="")
ARGS = AP.parse_args()
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

CUDA = torch.cuda.is_available()
DEV = torch.device("cuda:0" if CUDA else "cpu")
if CUDA:
    os.environ["CMP50_ELEM_CUBIN"] = os.path.abspath(ARGS.cubin) if ARGS.cubin else os.path.join(HERE, "qwen_elem_sm75.cubin")
os.environ["CMP50_QWEN_FUSED"] = "1"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


v4 = load("node_v4", os.path.join(HERE, "..", "Q1e", "qwen_safe.py"))
qe = load("qwen_elem", os.path.join(HERE, "qwen_elem.py"))
qw = qe.qw
OK = []
H, S = torch.float16, torch.float32
G = torch.Generator().manual_seed(11)
INF, NAN = float("inf"), float("nan")


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("%s  %s   %s" % ("PASS" if cond else "FAIL", name, str(info)[:400]), flush=True)


def same(a, b):
    """Бит в бит; NaN равен NaN (полезная нагрузка NaN не сравнивается)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    i = torch.int16 if a.dtype == H else torch.int32
    na, nb = torch.isnan(a), torch.isnan(b)
    return torch.equal(na, nb) and torch.equal(a.contiguous().view(i)[~na], b.contiguous().view(i)[~nb])


def eq(a, b):
    """Максимумы: значение (знак нуля не важен: дальше идут log2 и clamp)."""
    return bool(a == b) or bool(torch.isnan(a) and torch.isnan(b))


def p2(e):
    return torch.tensor(2.0 ** e, device=DEV)


def rnd(*s, k=1.0):
    return (torch.randn(*s, generator=G) * k).to(DEV)


class Old:
    """Путь v4 на его собственном коде."""

    @staticmethod
    def cast(x, s):
        r = object.__new__(v4._Src)
        r.x, r.cache = x, {}
        keep, v4._scale_for, r.amax = v4._scale_for, lambda a, e: s, None
        try:
            return r.scaled(0)[0]
        finally:
            v4._scale_for = keep

    @staticmethod
    def lora(y, z, c):
        if z is None:
            return y
        ext = qw.WeightExt(True, False)
        ext._now = types.SimpleNamespace(a=None, b="b", c=c)
        return ext.add_lora(None, y, lambda x, w: z if w == "b" else None)

    @staticmethod
    def maxes(y, z, c):
        t = Old.lora(y, z, c)
        return v4._absmax(t), v4._minmax(t)[1]

    @staticmethod
    def out(y, z, c, s, b):
        t = Old.lora(y, z, c)
        top = v4._absmax(t)
        return v4._Runner.true(t, s, b), top

    @staticmethod
    def gelu(y, z, c, s, b, pre, chunk=4096):
        y = Old.lora(y, z, c)
        a = torch.empty(y.shape, dtype=H, device=y.device)
        for i in range(0, y.shape[1], chunk):
            a[:, i:i + chunk] = F.gelu(v4._Runner.true(y[:, i:i + chunk], s, b), approximate="tanh").mul_(1.0 / pre).to(H)
        return a

    @staticmethod
    def qk(q, k):
        q, k = q.to(H), v4._center_keys(k).to(H)
        st = types.SimpleNamespace()
        run = v4._Runner(st)
        run.fits("x", q, k)
        return q, k, run.vals[0][0]


def edge(t, what):
    """Крайние значения, вписанные в готовый тензор."""
    f = t.reshape(-1)
    tiny = 2.0 ** -140 if t.dtype == S else 2.0 ** -24
    if what == "inf в первом":
        f[0] = INF
    elif what == "-inf в последнем":
        f[-1] = -INF
    elif what == "NaN в середине":
        f[f.numel() // 2] = NAN
    elif what == "NaN и inf":
        f[0], f[-1] = NAN, INF
    elif what == "-NaN в последнем":
        f[-1] = -torch.tensor(NAN)
    elif what == "денормализованные":
        f.mul_(tiny * 8 if t.dtype == S else 2.0 ** -22)
        f[0] = tiny
    elif what == "максимум в первом":
        f[0] = 60000.0
    elif what == "минимум в последнем":
        f[-1] = -60000.0
    elif what == "все отрицательные":
        f.copy_(-f.abs() - 1)
    elif what == "нули":
        f.zero_()
    elif what == "-нули":
        f.copy_(torch.full_like(f, -0.0))
    return t


EDGES = ("обычные", "inf в первом", "-inf в последнем", "NaN в середине", "NaN и inf", "-NaN в последнем", "денормализованные",
         "максимум в первом", "минимум в последнем", "все отрицательные", "нули", "-нули")
SHAPES = ((1, 37, 64), (2, 301, 128), (1, 5, 7), (1, 1, 1), (1, 700, 99), (1, 64, 4096), (2, 1, 4), (1, 4099, 12))


def args(sh, what, lora=True, bias=True):
    D = sh[-1]
    y = edge(rnd(*sh, k=90).to(H), what)
    z = rnd(*sh, k=3).to(H) if lora else None
    return y, z, (rnd(D, k=0.7) if lora else None), p2(int(torch.randint(0, 9, (), generator=G))), (rnd(D, k=40) if bias else None)


def run_all(fu, shapes=SHAPES, edges=EDGES, quiet=False):
    """{ядро: расхождения с путём v4}; для GELU — ещё и доля отличий."""
    bad, g = {k: [] for k in ("E1", "E2", "E2 hi", "E3", "E4", "E5")}, [0, 0, 0]
    for sh in shapes:
        for what in edges:
            at = (sh, what)
            x = edge(rnd(*sh, k=300), what)
            s = p2(int(torch.randint(0, 12, (), generator=G)))
            if not same(fu.cast(x, s), Old.cast(x, s)) or not same(fu.cast(x), x.to(H)):
                bad["E1"].append(at)
            xh = edge(rnd(*sh, k=300).to(H), what)
            if not eq(fu.absmax(x), v4._absmax(x)) or not eq(fu.absmax(xh), v4._absmax(xh)):
                bad["E2"].append(at)
            for lora, bias in ((1, 1), (0, 1), (1, 0), (0, 0)):
                y, z, c, s, b = args(sh, what, lora, bias)
                P = lambda: qe.Pending(y.clone(), z, c, "k", None)  # noqa: E731
                got, want = fu.maxes(P()), Old.maxes(y, z, c)
                if not eq(got[0], want[0]) or not eq(got[1], want[1]):
                    bad["E2 hi"].append(at)
                got, want = fu.out(P(), s, b), Old.out(y.clone(), z, c, s, b)
                if not same(got[0], want[0]) or not eq(got[1], want[1]):
                    bad["E3"].append(at)
                pre = p2(int(torch.randint(0, 7, (), generator=G)))
                a, w = fu.gelu(P(), s, b, pre, 4096), Old.gelu(y.clone(), z, c, s, b, pre)
                if not same(a, w):
                    bad["E4"].append(at)
                    fin = torch.isfinite(w) & torch.isfinite(a)
                    d = (a.view(torch.int16).int() - w.view(torch.int16).int()).abs()[fin]
                    g[0] += int((d > 0).sum())
                    g[1] = max(g[1], int(d.max()) if d.numel() else 0)
                g[2] += a.numel()
            if sh[-1] > 1:
                q, k = edge(rnd(sh[0], 3, sh[1], sh[2], k=4), what), edge(rnd(sh[0], 3, sh[1], sh[2], k=4) + 900 * rnd(sh[0], 3, 1, sh[2]), what)
                got, want = fu.qk(q, k), Old.qk(q, k)
                if not same(got[0], want[0]) or not same(got[1], want[1]) or not eq(got[2], want[2]):
                    bad["E5"].append(at)
    return bad, g


def equality():
    print("-- бит в бит с путём v4: %d форм x %d видов входа%s" % (len(SHAPES), len(EDGES), "" if CUDA else " (процессор: прежние цепочки)"))
    fu = qe.Fused()
    bad, g = run_all(fu)
    for k, v in bad.items():
        check("%s: ответ и максимумы бит в бит" % k, not v, v[:3] if v else "")
    print("      E4: отличий %d из %d, наибольшее %d ступеней fp16" % tuple((g[0], g[2], g[1])))
    kinds = set(k for k, _ in fu.why)
    if CUDA:
        check("все считали ядра, отказов нет", fu.fallbacks == 0 and min(fu.n.values()) > 0, fu.report())
    else:
        check("на процессоре ядер нет: всё отдано прежним цепочкам, причина названа", sum(fu.n.values()) == 0 and kinds == set(qe.KINDS) and
              {w for _, w in fu.why} == {"not on the card"}, fu.report())


def exact64():
    print("\n-- против fp64 по формуле")
    fu = qe.Fused()
    sh = (2, 301, 128)
    y, z, c, s, b = args(sh, "обычные")
    P = lambda: qe.Pending(y.clone(), z, c, "k", None)  # noqa: E731
    d = lambda t: t.double()  # noqa: E731
    t = d(y) + d(z) * d(c)
    ref, size = t * d(s) + d(b), (d(y).abs() + (d(z) * d(c)).abs()) * d(s) + d(b).abs()
    out, top = fu.out(P(), s, b)
    e = float(((d(out) - ref).abs() / size).max())
    check("E3: не дальше трёх округлений fp32", e <= 3 * 2.0 ** -24, "%.2e" % e)
    check("E2 hi, E3: максимум суммы", abs(float(top) - float(t.abs().max())) <= 2 ** -22 * float(top)
          and abs(float(fu.maxes(P())[1]) - float(t.max())) <= 2 ** -22 * float(top))
    pre = p2(3)
    g = d(F.gelu(ref, approximate="tanh")) / 8
    a = d(fu.gelu(P(), s, b, pre, 4096))
    e = float(((a - g).abs() / (g.abs() + 1e-3)).max())
    check("E4: не дальше округления fp16", e <= 2.0 ** -11 * 1.2, "%.2e" % e)
    x = rnd(*sh, k=300)
    e = float(((d(fu.cast(x, p2(5))) - d(x) / 32).abs() / (d(x).abs() / 32 + 1e-4)).max())
    check("E1: одно округление fp16", e <= 2.0 ** -11, "%.2e" % e)
    k = rnd(1, 3, 301, 64) + 900
    e = float((d(fu.qk(k, k)[1]) - (d(k) - d(k).mean(2, True))).abs().max())
    check("E5: среднее вычтено", e < 2e-3, "%.2e" % e)


def gelu_dense():
    print("\n-- E4: GELU до округления в fp16, все порядки fp32")
    u = torch.arange(0, 2 ** 31 - 2 ** 23, 211, dtype=torch.int64)
    x = torch.cat((u, u + 2 ** 31 - 2 ** 32)).to(torch.int32).view(S).to(DEV)
    x = x[:x.numel() // 4 * 4]
    out = torch.empty_like(x)
    path, _ = qe.ready(DEV)
    qe._DRIVER.launch(path, "el_gelu32", DEV, x.numel(), x, out, x.numel())
    want = F.gelu(x, approximate="tanh")
    fin = torch.isfinite(want) & torch.isfinite(out)
    d = (out.view(torch.int32).long() - want.view(torch.int32).long()).abs()
    n = int((d[fin] > 0).sum())
    check("отличие <= 1 единицы последнего разряда fp32", int(d[fin].max()) <= 1 and same(torch.isnan(out).float(), torch.isnan(want).float()),
          "чисел %d, отличий %d, наибольшее %d" % (x.numel(), n, int(d[fin].max())))
    print("      GELU %s с torch %s" % ("бит в бит" if n == 0 else "НЕ бит в бит", torch.__version__))


def refusals():
    print("\n-- отказы: тот же ответ прежней цепочкой, причина названа")
    sh = (2, 64, 32)
    y, z, c, s, b = args(sh, "обычные")
    want = Old.out(y.clone(), z, c, s, b)
    wide, big = torch.zeros(2, 64, 33, dtype=H, device=DEV), torch.zeros(y.numel() + 1, dtype=H, device=DEV)
    wide[..., :32], big[1:] = y, y.reshape(-1)
    for name, yy, why in (("не непрерывный вид", wide[..., :32], "not contiguous"), ("невыровненный адрес", big[1:].view(sh), "address is not aligned"),
                          ("fp32 вместо fp16", y.float(), "input torch.float32")):
        fu = qe.Fused()
        got = fu.out(qe.Pending(yy, z, c, "k", None), s, b)
        check("E3, %s" % name, same(got[0], want[0]) and eq(got[1], want[1]) and fu.why == {("out_true", why): 1} and fu.n["out_true"] == 0, fu.report())
        a = fu.gelu(qe.Pending(yy, z, c, "k", None), s, b, p2(1), 10)
        check("E4, %s" % name, same(a, Old.gelu(y.clone(), z, c, s, b, p2(1))) and fu.n["gelu_scale"] == 0, fu.report())
        m, w = fu.maxes(qe.Pending(yy, z, c, "k", None)), Old.maxes(y, z, c)
        check("E2 hi, %s" % name, eq(m[0], w[0]) and eq(m[1], w[1]) and fu.n["maxes"] == 0)
    x = rnd(*sh)
    xw, xb = torch.zeros(2, 64, 33, device=DEV), torch.zeros(x.numel() + 1, device=DEV)
    xw[..., :32], xb[1:] = x, x.reshape(-1)
    for name, xx in (("не непрерывный вид", xw[..., :32]), ("невыровненный адрес", xb[1:].view(sh)), ("fp64", x.double())):
        fu = qe.Fused()
        check("E1 и E2, %s" % name, same(fu.cast(xx, p2(2)), Old.cast(x, p2(2))) and eq(fu.absmax(xx), v4._absmax(x)) and sum(fu.n.values()) == 0, fu.report())
    k = rnd(2, 3, 16, 32)
    fu = qe.Fused()
    t = k.transpose(1, 2).contiguous().transpose(1, 2)
    got, want = fu.qk(t, t), Old.qk(k, k)
    check("E5, не непрерывный вид", all(same(a, b) for a, b in zip(got[:2], want[:2])) and eq(got[2], want[2]) and sum(fu.n.values()) == 0, fu.report())
    fu, e = qe.Fused(), torch.zeros(1, 0, 32, device=DEV)
    eh = e.to(H)
    p = qe.Pending(eh, eh, c, "k", None)
    check("пустой тензор", fu.cast(e, p2(1)).shape == e.shape and float(fu.absmax(e)) == 0 and fu.out(p, s, b)[0].shape == e.shape
          and float(fu.maxes(p)[1]) == 0 and fu.gelu(p, s, b, p2(0), 9).shape == e.shape and {w for _, w in fu.why} == {"size 0"}, fu.report())
    fu = qe.Fused()
    got = fu.out(qe.Pending(y, z, c[:1], "k", None), s, b)
    check("вектор другой длины не доходит до ядра", same(got[0], Old.out(y.clone(), z, c[:1], s, b)[0]) and ("out_true", "vector shape") in fu.why, fu.report())
    fu = qe.Fused()
    for _ in range(qe.POOL + 3):
        fu.absmax(x[:1, :1])
    check("ячейки максимумов не переиспользуются после %d вызовов" % qe.POOL, eq(fu.absmax(x[:1, :1] * 0.5), v4._absmax(x[:1, :1] * 0.5)))
    os.environ["CMP50_ELEM_CUBIN"], keep = os.path.join(HERE, "нет_такого.cubin"), os.environ["CMP50_ELEM_CUBIN"]
    fu = qe.Fused()
    got = fu.out(qe.Pending(y, z, c, "k", None), s, b)
    os.environ["CMP50_ELEM_CUBIN"] = keep
    check("нет файла ядер: прежняя цепочка", same(got[0], Old.out(y.clone(), z, c, s, b)[0]) and fu.why == {("out_true", "kernels are off"): 1}, fu.report())


def controls():
    print("\n-- отрицательные контроли: испорченное ядро или вызов обязаны дать расхождение")
    import build_cubin
    import tempfile
    with open(os.path.join(HERE, "qwen_elem.cu"), encoding="utf-8") as f:
        src = f.read()
    arch = "sm_%d%d" % torch.cuda.get_device_capability(DEV)

    def broken(name, must, *pairs):
        s = src
        for a, b in pairs:
            assert s.count(a) >= 1, a
            s = s.replace(a, b)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.cubin")
            with open(p, "wb") as f:
                f.write(build_cubin.build(s.encode(), arch)[0])
            keep, os.environ["CMP50_ELEM_CUBIN"] = os.environ["CMP50_ELEM_CUBIN"], p
            probe, qe._probe = qe._probe, lambda *a: FMA        # сама проба такое ядро уже отвергла бы; проверяем сравнение
            try:
                bad, _ = run_all(qe.Fused(), SHAPES[:3], EDGES[:7])
            finally:
                qe._probe, os.environ["CMP50_ELEM_CUBIN"] = probe, keep
        got = {k for k, v in bad.items() if v}
        check(name, got == must, "упали %s" % sorted(got))
    FMA = qe.ready(DEV)[1]
    broken("КОНТРОЛЬ-наоборот: исходник без правок не падает", set(), ("#define NT 256", "#define NT 256"))
    broken("показатель на 1 больше", {"E1", "E4", "E3"}, ("*s : 1.0f;", "(*s * 2.0f) : 1.0f;"), ("const float f = *s", "const float f = 2.0f * *s"))
    broken("смещение не прибавлено", {"E3", "E4"}, ("if (b) v[j] = v[j] + a[j];", ";"))
    broken("знак c перевёрнут", {"E2 hi", "E3", "E4"}, ("fmaf(a[j], q[j], v[j]) : v[j] + a[j] * q[j]", "fmaf(a[j], -q[j], v[j]) : v[j] - a[j] * q[j]"))
    broken("E3: смещение раньше масштаба", {"E3"}, ("      v[j] = v[j] * f;\n      if (b) v[j] = v[j] + a[j];\n    }", "      if (b) v[j] = v[j] + a[j];\n      v[j] = v[j] * f;\n    }"))
    broken("E4: деление на pre пропущено", {"E4"}, ("gelu(v[j]) * r", "gelu(v[j])"))
    broken("inf и NaN не доходят до максимума", {"E2", "E2 hi", "E3", "E5"}, ("return bits(f) & 0x7FFFFFFFu;", "const u32 u = bits(f) & 0x7FFFFFFFu; return u < 0x7F800000u ? u : 0u;"))
    broken("сложение ветки с другим округлением (fma наоборот)", {"E2 hi", "E3", "E4"}, ("v[j] = fma ? ", "v[j] = !fma ? "))
    broken("хвост длины, не кратной 4, не посчитан", {"E1", "E2", "E2 hi", "E3", "E4", "E5"}, ("(k = n - i < 4 ? n - i : 4)", "(k = n - i < 4 ? 0 : 4)"))
    broken("среднее по ключам не вычтено", {"E5"}, ("v[j] = v[j] - a[j];", ";"))


def main():
    print("torch", torch.__version__, DEV, os.environ.get("CMP50_ELEM_CUBIN", ""))
    with torch.inference_mode():
        os.environ.setdefault("CMP50_ELEM_CUBIN", "")
        equality()
        exact64()
        refusals() if CUDA else None
        if CUDA:
            print("addcmul этого torch:", {1: "слитная (fma)", 0: "два округления"}[qe.ready(DEV)[1]])
            gelu_dense()
            controls()
            print("пик памяти %.0f МиБ" % (torch.cuda.max_memory_reserved() / 2 ** 20))
    print("\nИТОГ: %d/%d" % (sum(OK), len(OK)), "PASS" if all(OK) else "FAIL")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
