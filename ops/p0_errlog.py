#!/usr/bin/env python3
"""Add one ERR entry (top of ERROR_LOG.md) and its lesson line (EXTENDED_MEMORY.md). Binary mode, all texts built first."""
import os, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EL = "C:/Users/ONYX/.claude/ERROR_LOG.md"
EM = "C:/Users/ONYX/.claude/EXTENDED_MEMORY.md"

el = open(EL, "rb").read()
em = open(EM, "rb").read()
if "p0_analyze.py, раздел «Journal»".encode("utf-8") in el:
    print("already present, nothing to do"); sys.exit(0)
nid = max(int(x) for x in re.findall(rb"^### ERR-(\d+)", el, re.M)) + 1

entry = """### ERR-@@ID@@ · P0: строки журнала ComfyUI сопоставлены с prod4k.log по порядковому номеру — пары сдвинуты · 2026-12-08
- **Категория:** логика
- **Серьёзность:** MEDIUM
- **Контекст:** G:/Multfilm/episodes/ep01/prod/ops4k/p0_analyze.py, раздел «Journal»: экспорт journalctl comfyui@N начинался позже «pass C start», а строки «ok» в prod4k.log шли с начала прохода.
- **Симптом:** i-я строка «Prompt executed» сопоставлялась с i-й строкой ok, поэтому кадры и время в паре были от разных шотов. Первая версия модели «executed-in vs frames» и метки «7B disk load» относились не к тем шотам. Ошибка нашлась, когда время внутри пары разошлось на минуты, а не на секунды.
- **Корневая причина:** два журнала с разной точкой начала сопоставлялись по индексу. Вторая ошибка в том же разделе: в модель добавлен регрессор «число чанков DiT», который является функцией длины окна. Из-за коллинеарности вышли бессмысленные коэффициенты −20,9 + 5,644·w − 13,76·c.
- **Фикс:** пары строятся по времени (ok-строка prod4k.log в окне [te−2, te+15] с от конца промпта), в таблице печатается флаг «pair ok». Журнал экспортируется от min(первое событие ws − 900 с, pass C start − 60 с). Регрессор чанков убран, вместо него примечание о коллинеарности.
- **Урок / правило на будущее:** события из разных журналов сопоставлять только по времени с допуском и печатать флаг «пара сошлась». Сопоставление по индексу допустимо, только если доказано, что оба журнала начинаются с одного и того же события. В регрессию не включать величину, которая является функцией другого регрессора.
- **Как проверить, что не повторяется:** в таблице Journal «pair ok» = True во всех строках, разница «win s − executed-in» ≤ 3 с. Независимый пересчёт той же модели (p0_se.py) совпадает с анализатором.
- **Повторов:** 0
- **Связи:** checkpoint_2026_12_08_wave1_reports

""".replace("@@ID@@", str(nid)).encode("utf-8")

lesson = ("- ERR-@@ID@@: события из разных журналов (journalctl, prod-лог, ws) сопоставлять по времени с допуском и флагом "
          "«пара сошлась», а не по порядковому номеру. В регрессию не включать величину, которая является функцией другого регрессора "
          "(число чанков DiT зависит от длины окна).\n").replace("@@ID@@", str(nid)).encode("utf-8")

m = re.search(rb"^### ERR-\d+", el, re.M)
new_el = el[:m.start()] + entry + el[m.start():]
hdr = "### 🚫 Уроки из разобранных ошибок — НИКОГДА не повторять\n".encode("utf-8")
k = em.find(hdr)
if k < 0:
    print("lessons header not found; abort"); sys.exit(2)
k += len(hdr)
new_em = em[:k] + lesson + em[k:]

for p, data in ((EL, new_el), (EM, new_em)):
    tmp = p + ".tmp_p0"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)
print("ERR id", nid, "EL", len(el), "->", len(new_el), "EM", len(em), "->", len(new_em))
print("CR EL", el.count(b"\r"), "->", new_el.count(b"\r"), "CR EM", em.count(b"\r"), "->", new_em.count(b"\r"))
