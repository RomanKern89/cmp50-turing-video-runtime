# -*- coding: utf-8 -*-
"""RT8: append 3 ERROR_LOG entries (IDs = max+1 at write time) and their lessons to EXTENDED_MEMORY (binary, atomic)."""
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EL = os.path.expanduser("~/.claude/ERROR_LOG.md")
EM = os.path.expanduser("~/.claude/EXTENDED_MEMORY.md")
DATE = "2026-12-08"

ENTRIES = [
    ("Импорт comfy.ops в CPU-процессе (CUDA_VISIBLE_DEVICES=) падает «No CUDA GPUs are available»",
     "окружение", "LOW",
     "cmp50-studio RT8, `rt8_sig.py` / `rt8_bench.py --dry` на lmserver под `CUDA_VISIBLE_DEVICES=`.",
     "`import comfy.ops` -> `comfy/model_management.py:364 get_torch_device()` -> `torch.cuda.current_device()` -> "
     "RuntimeError: No CUDA GPUs are available; первая версия dry-прогона по той же причине не посчитала окна внимания.",
     "ComfyUI как библиотека берёт аргументы по умолчанию (`options.args_parsing=False` -> `parse_args([])`), где "
     "`args.cpu=False`, и при импорте model_management сразу спрашивает CUDA-устройство.",
     "До первого `import comfy.*`: `import comfy.cli_args; comfy.cli_args.args.cpu = True` (только для CPU-проверок); "
     "чистую арифметику (функции окон) копировать в свой скрипт и сверять с настоящими в прогоне, где импорт возможен.",
     "CPU-импорт любого модуля ComfyUI, тянущего model_management, — только после `comfy.cli_args.args.cpu = True`; "
     "в GPU-прогоне этого не делать (прод идёт с аргументами по умолчанию).",
     "`CUDA_VISIBLE_DEVICES= python -c \"import sys;sys.path.insert(0,'/opt/ai/ComfyUI');import comfy.ops\"` падает; "
     "с предварительным `args.cpu=True` — импорт проходит (`rt8_sig.py`: SIG ALL OK).",
     "ERR-143828"),
    ("Классификатор ядер по регуляркам: «dequantize» попал в категорию квантования — общий шаблон стоял раньше частного",
     "логика", "LOW",
     "cmp50-studio RT8, `rt8_bench.py` `CATS`/`classify()` (разбор таблицы torch.profiler по категориям).",
     "самотест классификатора: `dequantize_int8_linear_kernel<__half>` -> `act_quant` вместо `dequant`.",
     "категории проверяются по порядку до первого совпадения; шаблон `quantize` (act_quant) — подстрока «dequantize» и "
     "стоял выше шаблона `dequantize`.",
     "категорию `dequant` поставил перед `act_quant`; самотест PASS.",
     "в цепочке «первое совпадение» частный шаблон всегда раньше общего, если общий — подстрока частного; на каждую "
     "категорию — минимум один случай в самотесте, самотест прогонять до использования.",
     "`rt8_bench.py --dry` -> `classifier selftest PASS`; перестановка категорий обратно даёт FAIL на dequantize.",
     ""),
    ("Строка с «%%», подставленная через %s, печатается с двойным процентом",
     "инструменты", "LOW",
     "cmp50-studio RT8, `rt8_bench.py summary()`, текст ворот DECISION_rule60.",
     "в синтетическом прогоне summary() ворота вывели «BELOW 60 %% -> …».",
     "«%%» превращается в «%» только в самой строке-шаблоне оператора `%`; во вставляемом значении (`%s`) остаётся "
     "как есть. Обратная сторона ERR-1246.",
     "во вставляемых строках одиночный «%».",
     "«%%» писать только в строке-шаблоне слева от `%`; во вставляемых значениях — одиночный «%»; любой текст отчёта "
     "прогонять на синтетических данных и читать глазами до боевого запуска.",
     "`python -c \"print('a %s' % '60 %%')\"` печатает «60 %%»; `print('a %s' % '60 %')` — «60 %».",
     "ERR-1246"),
]


def main():
    el = open(EL, "rb").read()
    em = open(EM, "rb").read()
    el_cr0, em_cr0 = el.count(b"\r"), em.count(b"\r")
    nxt = max(int(x) for x in re.findall(rb"^### ERR-(\d+)", el, re.M)) + 1
    blocks, lessons = [], []
    for i, (title, cat, sev, ctx, sym, cause, fix, lesson, check, rel) in enumerate(ENTRIES):
        eid = "ERR-%d" % (nxt + i)
        txt = "\n".join([
            "### " + eid + " · " + title + " · " + DATE,
            "- **Категория:** " + cat,
            "- **Серьёзность:** " + sev,
            "- **Контекст:** " + ctx,
            "- **Симптом:** " + sym,
            "- **Корневая причина:** " + cause,
            "- **Фикс:** " + fix,
            "- **Урок / правило на будущее:** " + lesson,
            "- **Как проверить, что не повторяется:** " + check,
            "- **Повторов:** 0",
            "- **Связи:** " + (("[[" + rel + "]]") if rel else "—"),
            "", ""])
        blocks.append(txt)
        lessons.append("- " + eid + ": " + lesson + "\n")
    # insert newest-first right before the current first entry; newest = highest id first
    anchor = re.search(rb"^### ERR-\d+", el, re.M).start()
    new_el = el[:anchor] + "".join(reversed(blocks)).encode("utf-8") + el[anchor:]
    head = "### \U0001F6AB Уроки из разобранных ошибок — НИКОГДА не повторять\n".encode("utf-8")
    assert em.count(head) == 1, "lessons heading not unique"
    pos = em.index(head) + len(head)
    new_em = em[:pos] + "".join(reversed(lessons)).encode("utf-8") + em[pos:]
    assert len(new_el) > len(el) and len(new_em) > len(em)
    for p, data in ((EL, new_el), (EM, new_em)):
        tmp = p + ".tmp_rt8"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
    el2, em2 = open(EL, "rb").read(), open(EM, "rb").read()
    print("ids", nxt, "..", nxt + len(ENTRIES) - 1)
    print("ERROR_LOG size", len(el), "->", len(el2), "CR", el_cr0, "->", el2.count(b"\r"))
    print("EXTENDED_MEMORY size", len(em), "->", len(em2), "CR", em_cr0, "->", em2.count(b"\r"))
    ids = re.findall(rb"^### ERR-(\d+)", el2, re.M)
    print("dup ids", sorted({x for x in ids if ids.count(x) > 1}))


if __name__ == "__main__":
    main()
