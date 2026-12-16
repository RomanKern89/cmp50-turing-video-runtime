# -*- coding: utf-8 -*-
"""Самопроверка Q1c на CPU: порог сигмы в узле, сценарий q1c_run.py на маленькой модели, разборщик analyze_dump.py.

Ядра внимания карты на CPU нет, поэтому efficient_lse подменяется точным расчётом (настоящее ядро — test_split_cuda.py).
Запуск: PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_q1c_cpu.py
"""
import contextlib
import io
import json
import math
import os
import shutil
import signal
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_q0b_run_cpu as tb  # noqa: E402  (маленькая модель и её загрузка)
import test_diag_cpu as td  # noqa: E402
import torch  # noqa: E402
import q0b_run as qb  # noqa: E402
import q1c_run as rc1  # noqa: E402
import analyze_dump as ad  # noqa: E402

tq = tb.tq
qs = tq.qs
OK = []
REAL_LSE = rc1.efficient_lse


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("%s  %s   %s" % ("PASS" if cond else "FAIL", name, str(info)[:500]), flush=True)


def raises(fn, kind=ValueError):
    try:
        fn()
    except kind as e:
        return str(e)
    return None


def exact_lse(q, k, v):
    a = q.double() @ k.double().transpose(-1, -2) / math.sqrt(q.shape[-1])
    return (torch.softmax(a, -1) @ v.double()).to(q.dtype), torch.logsumexp(a, -1).float()


# ---------------------------------------------------------------- узел

def node_tests(orig):
    print("-- порог сигмы в узле")
    hot, kw = tq.build(True), tq.inputs()

    def go(sigma, sig, mod=qs, **on):
        st = td.state(mod, **on)
        if mod is qs:
            st.attn_sigma = sigma
        k = {**kw, "transformer_options": {} if sig is None else {"sigmas": torch.tensor(sig)}}
        with swap(td, "run", lambda m, kws: m(**kws).float()):       # tq.run сам подаёт пустые transformer_options
            out, n = td.patched_run(mod, hot, k, st)
        return out, n["attention"], st
    base = go(0, [1.0], orig)[0]
    f32 = go(0, [1.0], attn32=True)[0]
    a, n, st = go(0.0, [1.0])
    check("порог 0: побитно прежний узел, всё внимание fp16", torch.equal(a, base) and set(n) == {"float16"}
          and st.attn_calls["fp32"] == 0, n)
    a, n, st = go(0.95, [0.9559])
    check("сигма 0.9559 >= 0.95: внимание fp32, побитно как V1 из Q1b", torch.equal(a, f32) and set(n) == {"float32"}
          and st.attn_calls["fp16"] == 0, n)
    a, n, st = go(0.95, [0.9029])
    check("сигма 0.9029 < 0.95: побитно прежний узел", torch.equal(a, base) and set(n) == {"float16"}, n)
    check("КОНТРОЛЬ: fp32 и fp16 внимание дают разный выход", not torch.equal(f32, base))
    check("порог ровно равен сигме -> fp32", set(go(0.5, [0.5])[1]) == {"float32"})
    check("в батче решает наибольшая сигма", set(go(0.95, [0.1, 1.0])[1]) == {"float32"} and set(go(0.95, [0.1, 0.2])[1]) == {"float16"})
    check("сигмы нет -> fp32 и одно предупреждение", set(go(0.95, None)[1]) == {"float32"} and go(0.95, None)[2]._warned)

    class Counted:
        reads = 0

        def __init__(self, v):
            self.v = v

        def max(self):
            Counted.reads += 1
            return self.v
    st = td.state()
    st.attn_sigma = 0.95
    t1, t2 = Counted(1.0), Counted(0.3)
    seen = [st.attn32({"sigmas": t}) for t in (t1, t1, t1, t2, t2, t1)]
    check("одно чтение на шаг, смена шага замечается в обе стороны", seen == [True] * 3 + [False] * 2 + [True] and Counted.reads == 3, (seen, Counted.reads))

    th = qs._sigma_threshold
    env = qs.SIGMA_ENV
    os.environ.pop(env, None)
    check("порог из параметра", th(0.95) == 0.95 and th(0) == 0 and th(1) == 1)
    got = {}
    for v in ("0.7", "0", "off", "OFF", ""):
        os.environ[env] = v
        got[v] = th(0.95)
    check("переменная сильнее параметра, пустая не считается", got == {"0.7": 0.7, "0": 0.0, "off": 0.0, "OFF": 0.0, "": 0.95}, got)
    bad = []
    for v in ("yes", "1.5", "-1", "nan"):
        os.environ[env] = v
        bad.append(raises(lambda: th(0.95)))
    os.environ.pop(env)
    check("КОНТРОЛЬ: непонятная переменная -> ошибка с её именем", all(b and env in b for b in bad), bad[0])
    check("КОНТРОЛЬ: параметр вне 0..1 -> ошибка", all(raises(lambda v=v: th(v)) for v in (1.5, -0.1, float("nan"), None)))
    it = qs.Cmp50QwenSafe.INPUT_TYPES()
    check("параметр в узле на прежнем месте, по умолчанию 0.95 (старые графы грузятся)", list(it["optional"])[-2] == "attn_fp32_sigma"
          and it["optional"]["attn_fp32_sigma"][1]["default"] == 0.95 == qs.SIGMA_DEFAULT)


# ---------------------------------------------------------------- сценарий

def scenario(node_src, *extra, files=None, keep=None):
    d = tempfile.mkdtemp(prefix="q1crun_")
    node = os.path.join(d, "qwen_safe.py")
    with open(node, "w", encoding="utf-8", newline="\n") as f:
        f.write(node_src)
    qb.T0 = time.time()
    buf = io.StringIO()
    old = signal.getsignal(signal.SIGTERM)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = rc1.main(["--comfy", ".", "--dit", "x", "--vae", "x", "--out", d, "--node", node, "--steps", "8",
                           "--dump-blocks", "0,1", *extra], tb.TinyBackend)
        if files is not None:
            files += os.listdir(d)
        if keep is not None:
            keep.update({f: torch.load(os.path.join(d, f), weights_only=True) for f in os.listdir(d) if f.startswith("dump_")})
        with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
            return rc, json.load(f), buf.getvalue()
    finally:
        signal.signal(signal.SIGTERM, old)
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def swap(obj, name, val):
    old = getattr(obj, name)
    setattr(obj, name, val)
    try:
        yield
    finally:
        setattr(obj, name, old)


def scenario_tests(src):
    os.environ[qs.MODE_ENV] = "sigma"           # сценарий Q1c проверяет запасной режим узла
    def mut(a, b):
        assert src.count(a) == 1, (src.count(a), a)
        return src.replace(a, b)
    print("\n-- сценарий: верный ход")
    rc1.efficient_lse = exact_lse
    import comfy.ldm.modules.attention as ca
    import comfy.ldm.qwen_image.model as qm
    qm.optimized_attention_masked = ca.attention_pytorch          # как на сервере; на CPU ComfyUI сам берёт attention_sub_quad
    files, dumps = [], {}
    rc, r, log = scenario(src, files=files, keep=dumps)
    if rc:
        print(log[-9000:])
    for k, g in r["gates"].items():
        print("      ", {True: "PASS", False: "FAIL", None: "SKIP"}[g["ok"]], k, g["info"][:200])
    print("\n".join("       " + s[:230] for s in log.splitlines() if s.startswith(("TABLE", "Q1C")) or "INFO" in s))
    check("верный узел -> PASS, V8 PASS, код 0", rc == 0 and r["verdict"] == r["v8"] == "PASS" and log.rstrip().endswith("Q1C_V8 PASS\nQ1C_VERDICT PASS"),
          (r["not_passed"], r["v8_not_passed"]))
    want = ["ref_steps1-2", "node_steps1-2", "V7_steps1-2", "off_steps1-1", "V8_steps1-2", "V8x_steps1-1", "ref_steps3-4", "node_steps3-4",
            "V7_steps3-4", "V8_steps4-4", "ref_steps5-8", "node_steps8-8", "V7_steps8-8", "V8_steps8-8", "V9_steps1-2"]
    check("этапы в заданном порядке, без пропусков", list(r["stages"]) == want and not r["skipped"], list(r["stages"]))
    v = r["variants"]
    check("узел и V7 измерены на шагах 1,2,3,4,8; V8 на 1,2,4,8", list(v["node"]["err"]) == list(v["V7"]["err"]) == ["1", "2", "3", "4", "8"]
          and list(v["V8"]["err"]) == ["1", "2", "4", "8"], {k: list(x["err"]) for k, x in v.items()})
    att = {k: s["types"]["attention"] for k, s in r["stages"].items()}
    check("типы внимания узла: шаги 1-2 только fp32, дальше только fp16", set(att["node_steps1-2"]) == {"float32"}
          and set(att["node_steps3-4"]) == set(att["node_steps8-8"]) == set(att["off_steps1-1"]) == {"float16"}, att["node_steps3-4"])
    check("таблица показателей общая: на шагах 3, 4, 8 узел ничего не пересчитывает", all(
        att[s]["float16"] == tq.LAYERS * n for s, n in (("node_steps3-4", 2), ("node_steps8-8", 1))))
    check("веса ни разу не перезагружались", not any(s["weights_reloaded"] for s in r["stages"].values()))
    d0 = dumps.get("dump_b00_step1.pt", {})
    check("выгрузка: блоки 0 и 1, q/k/v и ответ fp32, ответ ядра fp16", sorted(dumps) == ["dump_b00_step1.pt", "dump_b01_step1.pt"] and [
        str(d0[x].dtype) for x in ("q", "k", "v", "out32", "out16")] == ["torch.float32"] * 4 + ["torch.float16"], {k: tuple(d0[k].shape) for k in ("q", "out16")})
    e, _ = exact_lse(d0["q"], d0["k"], d0["v"])
    e = e.transpose(1, 2).reshape(d0["out32"].shape)
    check("выгруженный ответ fp32 = точный ответ по выгруженным q/k/v (маски нет, масштаб обычный)", rc1.rel(d0["out32"], e) < 1e-5, rc1.rel(d0["out32"], e))
    check("имя ядра и число вызовов с маской записаны", "с_маской': 0" in log and "_scaled_dot_product" in log,
          [s for s in log.splitlines() if "'ядро'" in s][:1])

    print("\n-- сценарий: отрицательные контроли")
    rc, r, log = scenario(mut("        return self._sigma[1] >= self.attn_sigma\n", "        return False\n"))
    check("порог в узле не действует -> FAIL", rc == 1 and "node.считал_как_заявлено_шаги_1-2" in r["not_passed"], r["not_passed"])
    rc, r, log = scenario(mut("        return self._sigma[1] >= self.attn_sigma\n", "        return True\n"))
    check("порог всегда включён -> FAIL на шагах 3-4 и 8", rc == 1 and r["not_passed"] == ["node.считал_как_заявлено_шаги_3-4", "node.считал_как_заявлено_шаги_8-8"], r["not_passed"])
    rc, r, log = scenario(mut("        if self._sigma[0] is not t:", "        if self._sigma[0] is None:"))
    check("сигма прочитана один раз и застыла -> FAIL", rc == 1 and "node.считал_как_заявлено_шаги_3-4" in r["not_passed"], r["not_passed"])
    rc, r, log = scenario(mut("        return y if b is None else y.add_(b)\n", "        return y\n"))
    check("смещение потеряно -> FAIL по V7 на каждом шаге", rc == 1 and {"узел<=V7_шаг_%d" % k for k in (1, 2, 3, 4, 8)} <= set(r["not_passed"]), r["not_passed"])
    off = r0 = scenario(src)[1]["variants"]["off"]["err"]["1"]
    rc, r, log = scenario(src, "--expect-off", "%.6g" % off)
    check("сверка с прежней ошибкой без порога: верное число -> PASS", rc == 0, r["gates"]["КОНТРОЛЬ.порог_выключен_как_в_Q1b"])
    rc, r, log = scenario(src, "--expect-off", "%.6g" % (r0 * 1.2))
    check("сверка: число на 20 % другое -> FAIL ровно по ней", rc == 1 and r["not_passed"] == ["КОНТРОЛЬ.порог_выключен_как_в_Q1b"], r["not_passed"])

    class Same(rc1.Split):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.wrong = False
    with swap(rc1, "Split", Same):
        rc, r, log = scenario(src)
    check("контроль неверных весов не портит -> V8 FAIL, вердикт узла PASS", rc == 0 and r["v8"] == "FAIL"
          and r["v8_not_passed"] == ["V8.КОНТРОЛЬ_неверные_веса_портят"], r["v8_not_passed"])
    with swap(rc1, "efficient_lse", lambda q, k, v: (exact_lse(q, k, v)[0], exact_lse(q, k, v)[1] * 0.9)):
        rc, r, log = scenario(src)
    check("ядро вернуло неверный logsumexp -> формула весов FAIL", r["v8"] == "FAIL" and "V8.формула_весов_точна" in r["v8_not_passed"], r["v8_not_passed"])
    with swap(rc1, "efficient_lse", REAL_LSE):
        rc, r, log = scenario(src)
    check("ядра нет (CPU) -> V8 SKIP с причиной, узел измерен, PASS", rc == 0 and r["v8"] == "SKIP" and "SKIP V8" in log
          and "Q1C_SKIPPED V8" in log, r["skipped"])
    rc, r, log = scenario(src, "--no-v8", "--no-v9")
    check("--no-v8 --no-v9 -> ни одного их этапа", rc == 0 and not any(s.startswith(("V8", "V9")) for s in r["stages"]) and r["v8"] == "SKIP")
    files = []
    rc, r, log = scenario(src, "--dump-max-gib", "0.0000001", files=files)
    check("предел выгрузки соблюдён: файлов нет, FAIL названа", rc == 1 and r["not_passed"] == ["выгрузка.все_блоки"]
          and not any(f.startswith("dump_") for f in files), r["not_passed"])
    rc, r, log = scenario(src, "--budget", "0.1")
    check("бюджет исчерпан -> SKIP и FAIL, не ложный PASS", rc == 1 and {"узел<=V7_шаг_1", "узел<=V7_шаг_8"} <= set(r["not_passed"]) and r["v8"] == "SKIP", r["not_passed"])
    with swap(tb, "HOOK", {"decode": lambda: signal.raise_signal(signal.SIGTERM)}):
        rc, r, log = scenario(src)
    check("SIGTERM от timeout -> таблица и вердикт напечатаны", rc == 1 and "TABLE V8" in log and "Q1C_VERDICT FAIL" in log, r["not_passed"])
    os.environ[qs.SIGMA_ENV] = "off"
    rc, r, log = scenario(src)
    check("переменная порога, оставшаяся в окружении, на сценарий не влияет", rc == 0 and qs.SIGMA_ENV not in os.environ, r["not_passed"])
    rc, r, log = scenario(mut("    return F.linear(x16, w16)\n", "    return F.linear(x16.to(torch.bfloat16), w16.to(torch.bfloat16)).to(torch.float16)\n"))
    check("bf16 в умножении -> остановлен до счёта", rc == 1 and "запрещённый на CMP тип" in r["gates"]["без_исключений"]["info"], r["gates"]["без_исключений"]["info"])

    # маска: V8 обязан отказаться, а не посчитать молча неверно
    sp = rc1.Split(qs, 4, 4)
    x = torch.randn(1, 2, 8, 16)
    check("КОНТРОЛЬ: V8 с маской отказывается", raises(lambda: sp(None, x, x, x, 2, torch.zeros(1, 1, 8)), NotImplementedError))
    check("КОНТРОЛЬ: V8 с неверным числом токенов отказывается", raises(lambda: sp(None, x[:, :, :7], x, x, 2, None), RuntimeError))


# ---------------------------------------------------------------- разборщик

def make_dump(kind, n_txt=16, n=700, heads=2, dh=64):
    """Выгрузка с известной причиной ошибки; «ядро» — та же арифметика, что в описании ядра."""
    g = torch.Generator().manual_seed(1)
    R = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    q, k, v = R(1, heads, n, dh) * 2, R(1, heads, n, dh) * 2, R(1, heads, n, dh) + 3
    if kind == "общая часть k":
        k = R(1, heads, n, dh) * 0.02 + R(1, heads, 1, dh) * 60
        q = R(1, heads, n, dh) * 60
    sv = 4.0
    sc = 1 / math.sqrt(dh)
    qd, kd, vd = q.double(), k.double(), v.double()
    out32 = (torch.softmax(qd @ kd.transpose(-1, -2) * sc, -1) @ vd).float()
    a = ad.r16(qd) @ ad.r16(kd).transpose(-1, -2) * sc
    out16 = (ad.softmax16(a) @ ad.r16(vd / sv)).to(torch.float16)
    if kind == "чужая ошибка":
        out16 = out16 * 1.05
    f = lambda t: t.transpose(1, 2).reshape(1, n, -1)  # noqa: E731
    return {"block": 7, "step": 1, "n_txt": n_txt, "heads": heads, "sv": sv, "torch": "t", "kernel16": ["x"],
            "q": q, "k": k, "v": v, "out32": f(out32), "out16": f(out16)}


def analyze_tests():
    print("\n-- разборщик на выгрузках с известной причиной")
    e, st = ad.analyse(make_dump("обычная"), rows=200)
    x = {m: e[m]["всё"] for m in e}
    check("обычная: ядро fp32 сходится с точным, «всё вместе» равно ядру fp16", x["ядро fp32"] < 1e-6 and abs(x["всё вместе"] / x["ядро fp16"] - 1) < 0.02, {k: "%.1e" % v for k, v in x.items()})
    check("обычная: вывод «ОБЪЯСНЯЮТ»", "ОБЪЯСНЯЮТ" in ad.conclusion(e) and "НЕ объясняют" not in ad.conclusion(e), ad.conclusion(e))
    e, st = ad.analyse(make_dump("общая часть k"), rows=200)
    c = ad.conclusion(e)
    check("большая общая часть k: первой названа k, вычитание среднего снимает >= 3/4 ошибки", "по убыванию: k " in c
          and e["V9"]["всё"] < 0.25 * e["всё вместе"]["всё"], c)
    e, st = ad.analyse(make_dump("чужая ошибка"), rows=200)
    check("КОНТРОЛЬ: ошибка не от округлений -> «НЕ объясняют»", "НЕ объясняют" in ad.conclusion(e), ad.conclusion(e))
    d = make_dump("обычная")
    sc, f = 1 / math.sqrt(64), lambda t: t.transpose(1, 2).reshape(1, 700, -1)
    w = ad.softmax16(ad.r16(d["q"]) @ ad.r16(d["k"]).transpose(-1, -2) * sc, True)
    d["out16"] = f((w @ ad.r16(d["v"].double() / 4)).to(torch.float16))
    c = ad.conclusion(ad.analyse(d, rows=200)[0])
    check("карта, обнуляющая малые веса, распознана", c.startswith("карта ОБНУЛЯЕТ малые веса"), c)
    d = make_dump("обычная")
    d["out32"] = d["out32"].roll(1, dims=1)
    check("КОНТРОЛЬ: ответ от чужих строк виден в «ядро fp32»", ad.analyse(d, rows=200)[0]["ядро fp32"]["всё"] > 0.05)
    with tempfile.TemporaryDirectory(prefix="q1cdump_") as t:
        p = os.path.join(t, "dump_b07_step1.pt")
        torch.save(make_dump("обычная"), p)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ad.main([p, "--rows", "50"])
        import gc
        gc.collect()
    check("запуск из файла печатает таблицу и ВЫВОД", "ВЫВОД блок 7" in buf.getvalue() and "масса ключей" in buf.getvalue())


def main():
    orig = td.load(td.ORIG)
    with open(tq.ARGS.node, encoding="utf-8") as f:
        src = f.read()
    with torch.inference_mode():
        node_tests(orig)
        analyze_tests()
    scenario_tests(src)
    print("\nИТОГ: %d/%d" % (sum(OK), len(OK)), "PASS" if all(OK) else "FAIL")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
