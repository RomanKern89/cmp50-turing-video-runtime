# -*- coding: utf-8 -*-
"""Самопроверка Q1d на CPU: вычитание среднего из ключей (математика, узел, режимы, страж) и сценарий q1d_run.py на маленькой модели.
Запуск: PYTHONUTF8=1 CUDA_VISIBLE_DEVICES= python test_q1d_cpu.py
"""
import contextlib
import hashlib
import importlib.util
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
import test_q0b_run_cpu as tb  # noqa: E402
import test_diag_cpu as td  # noqa: E402
import torch  # noqa: E402
import comfy.ldm.modules.attention as ca  # noqa: E402
import comfy.ldm.qwen_image.model as qm  # noqa: E402
import q0b_run as qb  # noqa: E402
import q1d_run as rd  # noqa: E402

tq = tb.tq
qs = tq.qs
OK = []
L = tq.LAYERS
CASES = (("обычный", {}), ("батч 2 (CFG)", {"bs": 2}), ("маска текста", {"mask": True}), ("референс (index_timestep_zero)", {"refs": True}),
         ("всё сразу", {"bs": 2, "refs": True, "mask": True}))


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("%s  %s   %s" % ("PASS" if cond else "FAIL", name, str(info)[:600]), flush=True)


@contextlib.contextmanager
def swap(obj, name, val):
    old = getattr(obj, name)
    setattr(obj, name, val)
    try:
        yield
    finally:
        setattr(obj, name, old)


def raises(fn, kind=ValueError):
    try:
        fn()
    except kind as e:
        return str(e)
    return None


# ---------------------------------------------------------------- математика

def math_tests():
    print("-- softmax не меняется от вычитания среднего ключей (float64)")
    g = torch.Generator().manual_seed(1)
    R = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    b, h, n, nt, d = 2, 3, 90, 20, 16
    q, k, v = R(b, h, n, d), R(b, h, n, d) + 3 * R(b, h, 1, d), R(b, h, n, d)      # общая часть своя у головы и примера
    soft = torch.zeros(b, 1, 1, n, dtype=torch.float64)
    soft[0, ..., 15:nt] = torch.finfo(torch.float16).min                          # примеры скрывают разное число ключей
    soft[1, ..., 9:nt] = torch.finfo(torch.float16).min
    part = soft.clone()
    part[0, ..., 3] = -1.5                                                        # мягкая маска, не только 0 и -бесконечность

    def att(q, k, m):
        a = q @ k.transpose(-1, -2) / math.sqrt(d)
        return torch.softmax(a if m is None else a + m, -1) @ v
    for nm, m in (("без маски", None), ("с маской", soft), ("с мягкой маской", part)):
        ref = att(q, k, m)
        e = tq.rel(att(q, qs._center_keys(k), m), ref)
        check("%s, батч 2, 3 головы: ответ тот же" % nm, e < 1e-12, "%.1e" % e)
        c = torch.cat((k[:, :, :nt].mean(2, True).expand(-1, -1, nt, -1), k[:, :, nt:].mean(2, True).expand(-1, -1, n - nt, -1)), 2)
        e = tq.rel(att(q, k - c, m), ref)
        check("КОНТРОЛЬ %s: своё среднее у текста и у картинки -> ответ другой" % nm, e > 1e-2, "%.1e" % e)
    c = qs._center_keys(k)
    check("среднее своё у каждой головы и примера, по оси ключей", c.shape == k.shape and float(c.mean(2).abs().max()) < 1e-14
          and float((k - c - (k - c)[:, :, :1]).abs().max()) < 1e-14 and float((k - c)[0, 0, 0].sub((k - c)[1, 0, 0]).abs().max()) > 0.1)


# ---------------------------------------------------------------- узел

def shared_keys(m, amp=40.0):
    """Ключи с огромной общей частью, как у блока 0 Qwen-Image: RoPE не трогает её там, где у оси все номера равны (время)."""
    g = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for blk in m.transformer_blocks:
            a = blk.attn
            u = torch.randn(tq.DIM, generator=g)
            for lin in (a.to_k, a.add_k_proj):
                lin.bias.data = u * lin.weight.data.float().norm(dim=1).mean() * 300
            for nm in (a.norm_q, a.norm_k, a.norm_added_q, a.norm_added_k):
                nm.weight.data = nm.weight.data * (amp if nm in (a.norm_k, a.norm_added_k) else 1.0)
    return m


def node_tests(orig):
    def go(model, kw, center=False, mod=qs, to=None, **on):
        assert set(on) <= set(qs.DIAG_ENV), on         # опечатка в имени переключателя раньше проходила молча
        st = td.state(mod, **on)
        if mod is qs:
            st.center = center
        k = {**kw, "transformer_options": to or {}}
        with swap(td, "run", lambda m, kws: m(**kws).float()):
            out, n = td.patched_run(mod, model, k, st)
        return out, n["attention"], st

    print("\n-- режимы узла: побитно прежнее, счётчики")
    hot = tq.build(True)
    for nm, a in CASES:
        kw = tq.inputs(**a)
        new, n, st = go(hot, kw)
        check("off, %s: побитно исходный узел v1" % nm, torch.equal(new, go(hot, kw, mod=orig)[0]) and set(n) == {"float16"} and st.centered == 0, n)
        c, n, st = go(hot, kw, True)
        ref = tq.run(hot, kw)
        check("center, %s: всё внимание fp16, всё с вычтенным средним, отн. L2 <= 1 %%" % nm, set(n) == {"float16"}
              and st.centered == st.attn_calls["fp16"] == n["float16"] >= L and st.attn_calls["fp32"] == 0 and st.fallbacks == 0
              and tq.rel(c, ref) <= tq.GATE and not torch.equal(c, new), "err=%.2e (off %.2e)" % (tq.rel(c, ref), tq.rel(new, ref)))

    print("\n-- ключи с большой общей частью: ошибка одного внимания (линейные слои в fp32)")
    sh = shared_keys(tq.build(False))
    flat = lambda: swap(qm, "apply_rope1", lambda x, r: x)  # noqa: E731 — без RoPE общая часть ключей общая точно
    for nm, a in CASES:
        kw = tq.inputs(**a)

        def errs():
            ref = go(sh, kw, lin32=True, attn32=True)[0]
            return ref, *(tq.rel(go(sh, kw, c, lin32=True)[0], ref) for c in (False, True))
        ref, e_off, e_on = errs()
        check("%s: с настоящим RoPE (общая часть поворачивается) не хуже, чем без вычитания" % nm, e_on < e_off, "без %.2e, со средним %.2e" % (e_off, e_on))

        def two(k, nt=9):
            return torch.cat((k[:, :, :nt] - k[:, :, :nt].mean(2, True), k[:, :, nt:] - k[:, :, nt:].mean(2, True)), 2)
        with swap(qs, "_center_keys", two):
            e = tq.rel(go(sh, kw, True, lin32=True)[0], ref)
        check("КОНТРОЛЬ %s: разный сдвиг у текста и картинки портит" % nm, e > 10 * e_off, "%.2e" % e)
        with flat():
            ref, e_off, e_on = errs()
        check("%s: общая часть не повёрнута — ошибка внимания падает хотя бы вдвое" % nm, e_on < 0.5 * e_off, "без %.2e, со средним %.2e" % (e_off, e_on))

    print("\n-- не помещается в fp16 (линейные слои в fp32, чтобы видеть одно внимание)")
    cold, kw = tq.build(False), tq.inputs()

    def patch(fn):
        """Заплатка внимания: её видит и узел, и штатный код (он же ответ-эталон)."""
        to = {"patches": {"attn1_patch": [lambda q, k, v, **x: dict(zip("qk", fn(q.clone(), k.clone())))]}}
        with torch.inference_mode():
            return to, cold(transformer_options=to, **kw).float()

    def spoil(which, val):
        def fn(q, k):
            (q if which == "q" else k)[:, :, 12, 3] = val
            return q, k
        return fn
    for which, val in (("k", 3e5), ("k", -3e5), ("q", 3e5), ("k", float("nan"))):
        to, ref = patch(spoil(which, val))
        out, n, st = go(cold, kw, True, to=to, lin32=True)
        if val == val:
            check("%s содержит %g: каждый под-блок внимания ушёл в штатный fp32, ответ верен" % (which, val), st.fallbacks == L
                  and tq.rel(out, ref) < 1e-5, "err=%.1e fallbacks=%d" % (tq.rel(out, ref), st.fallbacks))
        else:
            check("k содержит NaN: страж видит, дальше штатный код (он тоже даёт NaN)", st.fallbacks >= L and not tq.fin(ref) and not tq.fin(out))

    def quiet(q, k):              # у одного ключа -inf после округления, а вклад в логит на деле мал: вес пропал бы молча
        q[..., 3] = 2e-5
        k[:, :, 12, 3] = -3e5
        return q, k
    with flat():
        to, ref = patch(quiet)
        out, n, st = go(cold, kw, True, to=to, lin32=True)
        e1, f1 = tq.rel(out, ref), st.fallbacks
        with swap(qs._Runner, "fits", lambda self, *a: None):
            out, n, st = go(cold, kw, True, to=to, lin32=True)
        e2, f2 = tq.rel(out, ref), st.fallbacks
        check("тихая потеря ключа: проверка операндов ловит, ответ верен", f1 == L and e1 < 1e-5, "err=%.1e" % e1)
        check("КОНТРОЛЬ: без проверки операндов ответ конечен, но неверен, и страж молчит", f2 == 0 and tq.fin(out) and e2 > 100 * e1, "err=%.1e" % e2)

        to, ref = patch(lambda q, k: (q, k + 1e5))               # k в fp16 не влезает, k - c влезает
        out, n, st = go(cold, kw, True, to=to, lin32=True)
        plain = cold(transformer_options={}, **kw).float()
        check("k + 100000: после вычитания счёт остаётся в fp16 и равен ответу без добавки", st.fallbacks == 0 and tq.rel(out, plain) < tq.GATE,
              "к ответу без добавки %.1e; сам fp32 с добавкой ошибается на %.1e" % (tq.rel(out, plain), tq.rel(ref, plain)))
        st = go(cold, kw, False, to=to, lin32=True)[2]
        check("КОНТРОЛЬ: тот же случай без вычитания -> fp32", st.fallbacks == L, st.report())

    print("\n-- чужая подмена внимания")
    got = []

    def override(func, q, k, v, *a, **kwx):
        got.append((q.dtype, k.dtype, float(k.float().mean(2).abs().max())))
        return func(q, k, v, *a, **kwx)
    for mode, c, s in (("center", True, 0.0), ("sigma", False, 0.95), ("off", False, 0.0)):
        got.clear()
        st = td.state()
        st.center, st.attn_sigma = c, s
        k = {**kw, "transformer_options": {"optimized_attention_override": override, "sigmas": torch.tensor([1.0])}}
        with swap(td, "run", lambda m, kws: m(**kws).float()):
            out, _ = td.patched_run(qs, cold, k, st)
        check("%s: подмена получает fp16 (fp32 она могла бы перевести в bf16)" % mode, len(got) == L and all(
            a == b == torch.float16 for a, b, _ in got) and (max(x[2] for x in got) < 1e-2) == c, got[0])

    print("\n-- параметр и переменная")
    env = qs.MODE_ENV
    os.environ.pop(env, None)
    am = qs._attn_mode
    res = {}
    for v in ("sigma", " OFF ", "center", ""):
        os.environ[env] = v
        res[v] = am("center")
    check("переменная сильнее параметра, пустая не считается", list(res.values()) == ["sigma", "off", "center", "center"], res)
    os.environ[env] = "centre"
    msg = raises(lambda: am("center"))
    os.environ.pop(env)
    check("КОНТРОЛЬ: непонятное значение -> ошибка с именем источника", msg and env in msg and "attention_mode" in (raises(lambda: am("x")) or ""), msg)
    it = qs.Cmp50QwenSafe.INPUT_TYPES()["optional"]
    check("новый параметр последний, по умолчанию center; прежние на местах", list(it)[-2:] == ["attn_fp32_sigma", "attention_mode"]
          and it["attention_mode"][1]["default"] == "center" == it["attention_mode"][0][0])
    base = tb.TinyBackend(None).model()

    def patch(*a, **k):
        with swap(qs, "_scale_file", lambda: os.path.join(tempfile.gettempdir(), "q1d_no_such.json")):
            st = qs.Cmp50QwenSafe().patch(base, "fp16-safe", True, "m", *a, **k)[0].get_attachment("cmp50_qwen_state")
        return st.center, st.attn_sigma
    check("patch(): по умолчанию center; старый граф с порогом — тоже center; sigma и off как заявлено",
          patch() == patch(0.95) == (True, 0.0) and patch(0.9, "sigma") == (False, 0.9) and patch(0.9, "off") == (False, 0.0))
    os.environ[qs.SIGMA_ENV] = "0.7"
    a = patch(), patch(0.9, "sigma")
    os.environ.pop(qs.SIGMA_ENV)
    check("переменная порога действует только в режиме sigma", a == ((True, 0.0), (False, 0.7)), a)


# ---------------------------------------------------------------- v4 с выключенными весами = v3

def weights_tests():
    """В Q1d здесь проверялось, что точки подключения Q1w ложатся на узел v3. Теперь они в узле: сверяем v4 с самим v3 из Q1d."""
    print("\n-- узел v4 с выключенными весами против узла v3 (Q1d, только чтение)")
    old = td.load(os.path.join(HERE, "..", "Q1d", "qwen_safe.py"))
    m = tq.build(True)
    check("загружены разные версии", (old.VERSION, qs.VERSION) == (3, 4), (old.VERSION, qs.VERSION))
    for nm, a in CASES:
        for center in (True, False):
            out, st = [], []
            for x in (old, qs):
                st.append(td.state(x))
                st[-1].center = center
                out.append(td.patched_run(x, m, tq.inputs(**a), st[-1])[0])
            check("%s, %s: побитно v3, таблица и счётчики те же" % (nm, "center" if center else "off"), torch.equal(*out) and st[0].exp == st[1].exp
                  and st[0].report() == st[1].report() and st[1].ext is None and (st[1].centered > 0) is center)


# ---------------------------------------------------------------- сценарий

def scenario(main, node_src, *extra, keep=None, before=None):
    d = tempfile.mkdtemp(prefix="q1drun_")
    node = os.path.join(d, "qwen_safe.py")
    with open(node, "w", encoding="utf-8", newline="\n") as f:
        f.write(node_src)
    qb.T0 = time.time()
    buf = io.StringIO()
    old = signal.getsignal(signal.SIGTERM)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = main(["--comfy", ".", "--dit", "x", "--vae", "x", "--out", d, "--node", node, "--steps", "8", *extra], tb.TinyBackend)
        with open(os.path.join(d, "result.json"), encoding="utf-8") as f:
            r = json.load(f)
        if keep:
            shutil.copytree(d, keep)
        r["files"] = sorted(os.listdir(d))
        return rc, r, buf.getvalue()
    finally:
        signal.signal(signal.SIGTERM, old)
        shutil.rmtree(d, ignore_errors=True)


def scenario_tests(src):
    def mut(a, b):
        assert src.count(a) == 1, (src.count(a), a)
        return src.replace(a, b)

    def has(r, *names):
        return set(names) <= set(r["not_passed"])
    print("\n-- сценарий: верный ход")
    # маленькая модель: общая часть ключей большая, как у настоящего блока 0, иначе режимы неразличимы
    fill = tq.fill
    tq.fill = lambda m, hot, seed=11, bias_k=1.0: shared_keys(fill(m, hot, seed, bias_k), 4.0)
    qm.optimized_attention_masked = ca.attention_pytorch
    go = lambda s, *x, **k: scenario(rd.main, s, *x, **k)  # noqa: E731
    rc, r, log = go(src)
    if rc:
        print(log[-9000:])
    for k, g in r["gates"].items():
        print("      ", {True: "PASS", False: "FAIL", None: "SKIP"}[g["ok"]], k, g["info"][:200])
    print("\n".join("       " + s[:230] for s in log.splitlines() if s.startswith(("TABLE", "Q1D")) or "INFO" in s))
    check("верный узел -> PASS, код 0", rc == 0 and r["verdict"] == "PASS" and log.rstrip().endswith("Q1D_VERDICT PASS"), r["not_passed"])
    want = ["ref_steps1-2", "node_steps1-2", "off_steps1-1", "bad_steps1-1", "V7_steps1-2", "ref_steps3-4", "node_steps3-4", "V7_steps3-4",
            "ref_steps5-8", "node_steps8-8", "V7_steps8-8", "free_steps1-8"]
    check("этапы в заданном порядке, без пропусков", list(r["stages"]) == want and not r["skipped"], list(r["stages"]))
    v = r["variants"]
    check("узел и V7 измерены на шагах 1,2,3,4,8", list(v["node"]["err"]) == list(v["V7"]["err"]) == ["1", "2", "3", "4", "8"])
    check("веса ни разу не перезагружались", not any(s["weights_reloaded"] for s in r["stages"].values()))
    check("картинки свободного прогона и PSNR записаны", {"final_ref.png", "final_node.png", "pair_final_ref_node.png"} <= set(r["files"])
          and 20 < r["free"]["psnr"] < 200 and len(r["free"]["pass_s"]) == len(r["free"]["x0_rel"]) == 8, r["free"])
    check("свободный прогон свободен: ошибка x0 шага 1 та же, что ведомая, дальше другая",
          r["free"]["x0_rel"][0] > 0 and r["stages"]["free_steps1-8"].get("err") is None)

    print("\n-- сценарий: отрицательные контроли")
    rc, r, log = go(mut("    center = run.st.center and not attn32\n", "    center = False\n"))
    check("центрирование не действует -> FAIL", rc == 1 and has(r, "node.среднее_вычиталось_шаги_1-2", "КОНТРОЛЬ.разный_сдвиг_портит"), r["not_passed"])
    rc, r, log = go(mut("    return k - k.mean(dim=2, keepdim=True)\n", "    return k - k.mean(dim=3, keepdim=True)\n"))
    check("среднее не по той оси -> FAIL по V7", rc == 1 and has(r, "узел<=V7_шаг_1"), r["not_passed"])
    rc, r, log = go(mut("        return y if b is None else y.add_(b)\n", "        return y\n"))
    check("смещение потеряно -> FAIL по V7 на каждом шаге", rc == 1 and has(r, *["узел<=V7_шаг_%d" % k for k in rd.CHECKED]), r["not_passed"])
    rc, r, log = go(mut("    return F.linear(x16, w16)\n", "    return F.linear(x16.to(torch.bfloat16), w16.to(torch.bfloat16)).to(torch.float16)\n"))
    check("bf16 в умножении -> остановлен до счёта", rc == 1 and "запрещённый на CMP тип" in r["gates"]["без_исключений"]["info"])
    rc, r, log = go(src, "--expect-off", "0.5")
    check("ошибка off не та, что в Q1b -> FAIL ровно по ней", rc == 1 and r["not_passed"] == ["КОНТРОЛЬ.режим_off_как_в_Q1b"], r["not_passed"])
    rc, r, log = go(src, "--bad-min", "1e9")
    check("порог контроля сдвига действует", rc == 1 and r["not_passed"] == ["КОНТРОЛЬ.разный_сдвиг_портит"], r["not_passed"])
    rc, r, log = go(src, "--budget", "0.1")
    check("бюджет исчерпан -> SKIP и FAIL, не ложный PASS", rc == 1 and has(r, "узел<=V7_шаг_1", "свободный_прогон.конечен_без_fp32"), r["not_passed"])
    with swap(tb, "HOOK", {"decode": lambda: signal.raise_signal(signal.SIGTERM)}):
        rc, r, log = go(src)
    check("SIGTERM от timeout -> таблица и вердикт напечатаны", rc == 1 and "TABLE V7" in log and "Q1D_VERDICT FAIL" in log, r["not_passed"])
    for var, val in ((qs.MODE_ENV, "off"), (qs.SIGMA_ENV, "0.9")):
        os.environ[var] = val
    rc, r, log = go(src)
    check("переменные режима, оставшиеся в окружении, на сценарий не влияют", rc == 0, r["not_passed"])

    print("\n-- V7 из прогона Q1c: настоящий Q1c на той же модели и прежнем узле, затем Q1d")
    root = tempfile.mkdtemp(prefix="q1dold_")
    try:
        old = os.path.join(root, "q1c")
        with open(os.path.join(HERE, "..", "Q1c", "qwen_safe.py"), encoding="utf-8") as f:
            node2 = f.read()
        import q1c_run
        scenario(q1c_run.main, node2, "--dump-blocks", "0,%d" % (L - 1), "--no-v8", "--no-v9", keep=old)

        def env(qb_sum=None):
            with open(os.path.join(old, "env.txt"), "w", encoding="utf-8", newline="\n") as f:
                f.write("START x\n1 2 3\n%s  /s/q0b_run.py\n%s  /s/comfy/ldm/qwen_image/model.py\n" % (
                    qb_sum or hashlib.md5(open(qb.__file__, "rb").read()).hexdigest(), hashlib.md5(open(qm.__file__, "rb").read()).hexdigest()))
        env()
        rc, r, log = go(src, "--q1c", old)
        fresh = v["V7"]["err"]
        check("входы совпали -> V7 взята, ни одного прохода V7, PASS", rc == 0 and not any(s.startswith("V7") for s in r["stages"])
              and "из Q1c" in log and r["gates"]["V7_из_Q1c.эталон_последнего_шага_тот_же"]["ok"] is True, (r["not_passed"], r["info"].get("входы те же, что в Q1c")))
        check("взятые числа = пересчитанным заново, бит в бит", r["variants"]["V7"]["err"] == fresh, r["variants"]["V7"]["err"])

        def refused(name, undo=None, **k):
            rc, r, log = go(src, "--q1c", old, *k.get("extra", ()))
            check("КОНТРОЛЬ: %s -> V7 пересчитана" % name, "V7_steps1-2" in r["stages"] and "V7_steps8-8" in r["stages"], r["info"]["входы те же, что в Q1c"])
        env("0" * 32)
        refused("другой q0b_run.py")
        env()
        refused("другой сид", extra=("--seed", "7"))
        p = os.path.join(old, "result.json")
        raw = open(p, "rb").read()
        j = json.loads(raw)
        j["variants"]["off"]["err"]["1"] *= 1 + 1e-12
        with open(p, "w", encoding="utf-8") as f:
            json.dump(j, f)
        refused("ошибка off отличается в 12-м знаке")
        with open(p, "wb") as f:
            f.write(raw)
        p = os.path.join(old, "dump_b%02d_step1.pt" % (L - 1))
        d = torch.load(p, weights_only=True)
        good = d["v"].clone()
        d["v"][0, 0, 0, 0] = torch.nextafter(d["v"][0, 0, 0, 0], torch.tensor(1e9))
        torch.save(d, p)
        refused("одно число в v последнего блока на 1 ULP другое")
        d["v"] = good
        torch.save(d, p)
        from PIL import Image
        p = os.path.join(old, "pair_step8_ref_node.png")
        im = Image.open(p).convert("RGB")
        x = im.getpixel((5, 5))
        im.putpixel((5, 5), (x[0] ^ 1, x[1], x[2]))
        im.save(p)
        rc, r, log = go(src, "--q1c", old)
        check("КОНТРОЛЬ: эталон шага 8 отличается на 1 в одном пикселе -> FAIL ровно по нему", rc == 1 and r["not_passed"] == [
            "V7_из_Q1c.эталон_последнего_шага_тот_же"], r["not_passed"])
        os.remove(os.path.join(old, "dump_b%02d_step1.pt" % (L - 1)))
        refused("выгрузки нет")
    finally:
        shutil.rmtree(root, ignore_errors=True)
        tq.fill = fill


def main():
    for var in (qs.MODE_ENV, qs.SIGMA_ENV):
        os.environ.pop(var, None)
    orig = td.load(td.ORIG)
    with open(tq.ARGS.node, encoding="utf-8") as f:
        src = f.read()
    with torch.inference_mode():
        math_tests()
        node_tests(orig)
        weights_tests()
    scenario_tests(src)
    print("\nИТОГ: %d/%d" % (sum(OK), len(OK)), "PASS" if all(OK) else "FAIL")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    sys.exit(main())
