"""Facts about torch.inference_mode that the RT3 threads rely on (prints one line per fact, exit 1 if an expectation fails)."""
import concurrent.futures as cf
import sys

import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BAD = []


def fact(name, fn, expect_ok):
    try:
        fn()
        ok, msg = True, "ok"
    except Exception as e:  # noqa: BLE001
        ok, msg = False, "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:90])
    good = ok == expect_ok
    print("%s %-62s -> %s" % ("PASS" if good else "FAIL", name, msg), flush=True)
    if not good:
        BAD.append(name)


def in_thread(fn):
    with cf.ThreadPoolExecutor(1) as ex:
        return ex.submit(fn).result()


print("torch", torch.__version__)
with torch.inference_mode():
    inf = torch.zeros(8)          # inference tensor (made under inference_mode)
    src = torch.ones(8)
    fact("thread w/o inference_mode: inf.copy_ (the gate failure)", lambda: in_thread(lambda: inf[:4].copy_(src[:4])), False)
    fact("thread w/o inference_mode: inf.add_", lambda: in_thread(lambda: inf.add_(1)), False)
    mode = torch.is_inference_mode_enabled()

    def fixed():
        with torch.inference_mode(mode):
            inf[:4].copy_(src[:4])
    fact("thread with inference_mode(captured=%s): inf.copy_" % mode, lambda: in_thread(fixed), True)
    fact("thread w/o inference_mode: inf[:4].numpy() (read only)", lambda: in_thread(lambda: inf[:4].numpy().sum()), True)
    with torch.inference_mode(False):
        normal = torch.zeros(8)   # normal tensor made with inference_mode disabled
    fact("main under inference_mode: normal view .copy_", lambda: normal[:4].view(torch.int32).copy_(src[:4].view(torch.int32)), True)
    fact("thread w/o inference_mode: normal.copy_(inf)", lambda: in_thread(lambda: normal.copy_(inf)), True)
fact("outside inference_mode: inf.copy_ (main thread)", lambda: inf.copy_(src), False)
print("RESULT %s %s" % ("PASS" if not BAD else "FAIL", BAD))
sys.exit(1 if BAD else 0)
