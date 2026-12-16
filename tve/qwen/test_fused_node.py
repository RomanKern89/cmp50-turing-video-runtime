# -*- coding: utf-8 -*-
"""Узел Q1f с CMP50_QWEN_FUSED=1 против узла v4 (Q1e, только чтение) на маленькой Qwen-Image со слоями GGUF и LoRA: бит в бит.
Карта, до 1 ГБ, меньше минуты:
  PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=0 python test_fused_node.py --cubin test_bin/gguf_dequant_sm86.cubin
Ядра Q1f берутся рядом с --cubin: qwen_elem_sm86.cubin либо qwen_elem_sm75.ptx.
"""
import os
import sys
import warnings

import test_weights as tw

tq, td, HERE = tw.tq, tw.td, tw.HERE
import torch  # noqa: E402

os.environ["CMP50_ELEM_CUBIN"] = tw.CUB.replace("gguf_dequant", "qwen_elem")
v5, check = tq.qs, tq.check
v4 = td.load(os.path.join(HERE, "..", "Q1e", "qwen_safe.py"))
CASES = (("обычный", {}), ("маска текста", {"mask": True}), ("референс", {"refs": True}), ("батч 2", {"bs": 2}),
         ("батч 2, маска, референс", {"bs": 2, "mask": True, "refs": True}))
L = tq.LAYERS


def state(mod, fused, center=True, lora=True, kernel=True, **diag):
    env = {tw.ENV["lora"]: lora, tw.ENV["kernel"]: kernel, "CMP50_QWEN_FUSED": fused, **{mod.DIAG_ENV[k]: v for k, v in diag.items()}}
    os.environ.update({k: "1" if v else "0" for k, v in env.items()})
    os.environ["CMP50_GGUF_CUBIN"] = tw.CUB
    try:
        return mod._State("t/", persist=False, center=center)
    finally:
        for k in env:
            del os.environ[k]


def go(mod, m, st, kw):
    """Проход маленькой модели узлом mod; запрещённые типы ловит td.rb.Types."""
    kw = {k: (v.to(tw.DEV) if torch.is_tensor(v) else [r.to(tw.DEV) for r in v] if k == "ref_latents" else v) for k, v in kw.items()}
    if st.ext:
        st.ext.hook(m)
    with st.ext.scope() if st.ext else v5.contextlib.nullcontext():
        return td.patched_run(mod, m, kw, st)


def equal(a, b):
    na, nb = torch.isnan(a), torch.isnan(b)
    return torch.equal(na, nb) and torch.equal(a.contiguous().view(torch.int32)[~na], b.contiguous().view(torch.int32)[~nb])


def seen(st):
    return {k: getattr(st, k) for k in ("exp", "calls", "recomputes", "fallbacks", "fp16_calls", "fp32_layer_calls", "peak_in", "peak_out", "centered",
                                        "attn_calls", "fp32_keys")}


def formula(st):
    """Запусков каждого ядра на проход без пересчётов. На блок: внимание — 3 + 3 проекции и 2 выходных слоя, MLP — два по 2 слоя."""
    e = lambda b, *ks: len({st.e("b%d.%s" % (b, k)) for k in ks})  # noqa: E731  — fp16-копий входа столько, сколько разных показателей
    n = L if not hasattr(st, "blocks") else st.blocks
    casts = sum(e(b, "attn.to_q", "attn.to_k", "attn.to_v") + e(b, "attn.add_q", "attn.add_k", "attn.add_v") for b in range(n))
    return {"absmax": 7 * n, "scale_cast": casts + 4 * n, "center_cast": n, "maxes": 2 * n, "out_true": 10 * n, "gelu_scale": 2 * n}


def main():
    print("карта:", torch.cuda.get_device_name(tw.DEV), "torch", torch.__version__, os.environ["CMP50_ELEM_CUBIN"])
    for hot in (True, False):
        m = tw.gguf_model(hot)
        for nm, a in CASES:
            for opt in ({}, {"center": False}, {"lora": False, "kernel": False}):
                if opt and (a or not hot) and not (a.get("bs") and a.get("mask")):
                    continue
                kw, o, s = tq.inputs(**a), [], []
                for mod, fused in ((v4, False), (v5, False), (v5, True)):
                    st = state(mod, fused, **opt)
                    r = [go(mod, m, st, kw)[0] for _ in range(2)]
                    o.append(r)
                    s.append(st)
                name = "%s, %s%s" % ("горячая" if hot else "обычная", nm, "".join(", %s=%d" % kv for kv in opt.items()))
                check(name + ": без переменной — узел v4 бит в бит", all(equal(x, y) for x, y in zip(o[0], o[1])) and seen(s[0]) == seen(s[1])
                      and s[1].fused is None)
                f = s[2].fused
                want = {"absmax: not contiguous"} if a.get("bs") else set()
                check(name + ": слитные ядра — ответ, таблица, максимумы и счётчики те же", all(equal(x, y) for x, y in zip(o[0], o[2]))
                      and seen(s[0]) == seen(s[2]) and {"%s: %s" % k for k in f.why} == want and f.n["out_true"] > 0, "пересчётов %d; %s" % (
                          s[2].recomputes, f.report()))
    m, kw = tw.gguf_model(True), tq.inputs()

    print("\n-- счётчики, чтения с карты, память")
    st = state(v5, True)
    go(v5, m, st, kw)
    st.fused.n = dict.fromkeys(st.fused.n, 0)
    r0 = st.recomputes
    go(v5, m, st, kw)
    check("проход без пересчётов: запусков ровно по формуле", st.recomputes == r0 and st.fused.n == formula(st), (st.fused.n, formula(st)))
    syncs, peak = {}, {}
    for name, mod, fused in (("v4", v4, False), ("слитный", v5, True)):
        st = state(mod, fused)
        go(mod, m, st, kw)
        go(mod, m, st, kw)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.set_sync_debug_mode(1)
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            go(mod, m, st, kw)
        torch.cuda.set_sync_debug_mode(0)
        syncs[name], peak[name] = sum("synchroniz" in str(w.message) for w in got), torch.cuda.max_memory_allocated() / 2 ** 20
    check("чтений с карты не больше, чем у v4", 0 < syncs["слитный"] <= syncs["v4"], syncs)
    check("пик памяти не выше v4 (сверх — только ячейки максимумов, 16 КиБ)", peak["слитный"] <= peak["v4"] + 4 * 4096 / 2 ** 20 + 0.001, {k: round(v, 3) for k, v in peak.items()})

    print("\n-- страж и запасные пути")
    base = state(v4, False)
    good = go(v4, m, base, kw)[0]
    bad = tq.inputs()
    bad["context"][0, 2, 3] = float("inf")
    r = []
    for mod, fused in ((v4, False), (v5, True)):
        st = state(mod, fused)
        r.append((go(mod, m, st, bad)[0], seen(st)))
    check("inf во входе: страж увёл под-блоки в fp32 там же, где v4", equal(r[0][0], r[1][0]) and r[0][1] == r[1][1] and r[1][1]["fallbacks"] > 0,
          "fallbacks=%d" % r[1][1]["fallbacks"])
    for nm, diag, exp in (("внимание в fp32", {"attn32": True}, {}), ("текст в fp32", {"txt32": True}, {}), ("все слои в fp32", {"lin32": True}, {}),
                          ("fc2 и to_out отданы в fp32", {}, {"b0.img_mlp.fc2": 16, "b1.attn.to_out": 16, "b2.txt_mlp.fc1": 16})):
        r = []
        for mod, fused in ((v4, False), (v5, True)):
            st = state(mod, fused, **diag)
            st.exp.update(exp)
            r.append((go(mod, m, st, kw)[0], seen(st)))
        check("%s: ответ и счётчики как у v4" % nm, equal(r[0][0], r[1][0]) and r[0][1] == r[1][1])

    print("\n-- отрицательные контроли: каждая порча обязана изменить ответ либо пройти мимо стража")
    F = sys.modules[type(state(v5, True).fused).__module__].Fused

    def spoil(name, attr, make, want="ответ"):
        real = getattr(F, attr)
        setattr(F, attr, make(real))
        try:
            st = state(v5, True)
            st.exp.update(base.exp if want == "ответ" else {})
            out = go(v5, m, st, kw)[0]
        finally:
            setattr(F, attr, real)
        if want == "ответ":
            check("КОНТРОЛЬ: %s -> ответ другой" % name, not equal(out, good), "отн. L2 %.1e" % tq.rel(out, good))
        else:
            check("КОНТРОЛЬ: %s -> страж молчит, ответ испорчен" % name, st.recomputes < base.recomputes and not equal(out, good),
                  "пересчётов %d против %d, конечен: %s" % (st.recomputes, base.recomputes, tq.fin(out)))
    spoil("показатель на 1 больше", "cast", lambda f: lambda self, x, s=None: f(self, x, None if s is None else s * 2))
    spoil("смещение не прибавлено", "out", lambda f: lambda self, p, s, b: f(self, p, s, None))

    def flip(f):
        def pending(self, *a):
            p = f(self, *a)
            p.c = None if p.c is None else -p.c
            return p
        return pending
    spoil("знак c перевёрнут", "pending", flip)

    def order(f):
        def out(self, p, s, b):
            y, top = f(self, p, s, None)
            return (y if b is None else y.add_(b * s)), top
        return out
    spoil("смещение раньше масштаба", "out", order)
    spoil("GELU разделён не на тот pre", "gelu", lambda f: lambda self, p, s, b, pre, n: f(self, p, s, b, pre * 2, n))

    def deaf(f):
        def out(self, p, s, b):
            y, top = f(self, p, s, b)
            return y, torch.nan_to_num(top, 0.0, 1.0, 1.0)
        return out
    spoil("inf не дошёл до стража", "out", deaf, "страж")
    print("пик видеопамяти %.0f МиБ" % (torch.cuda.max_memory_reserved() / 2 ** 20))
    print("\nИТОГ: %d/%d" % (sum(tq.RES), len(tq.RES)), "PASS" if all(tq.RES) else "FAIL")
    return 0 if all(tq.RES) else 1


if __name__ == "__main__":
    sys.exit(main())
