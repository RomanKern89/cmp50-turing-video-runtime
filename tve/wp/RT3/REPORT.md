# RT3 + RT4 — «кадры на карте» (cmp50rt, RUNTIME-DRIVER-PLAN 3.1) — ОТЧЁТ

Исполнитель Opus 5.5, 2026-12-08 18:45Z — 2026-12-09 05:10Z. GPU-окна на CMP 50HX запускал ведущий, я — только код, сборку и CPU-тесты; RTX 3070 — лёгкие проверки. В прод ничего не выкатывалось. Журнал: `<repo>/tve/wp/RT3/CHECKPOINT.md`.

Разделы 1–3 — без изменений из версии 2026-12-08; разделы 4–7 переписаны 2026-12-09 по итогам GPU-ворот, пост-шага и подготовки комплекта выката.

**Итог.**
- Склейка плиток VAE, Lanczos ×2, LAB, RIFE и квантование в u16 совпадают со стоком **бит в бит**: значения, форма, dtype и шаги.
- На CMP 50HX (карта 1, путь RT6, окружение прода) ворота **RT3_GATE PASS**: upscale 68/68 кадров, VAE decode 69/69, сырой мастер 202/202 — байт в байт. Рендер шота 040: 242.3 → 219.3 с (−9.5 %); заменённые этапы 2.734 → 2.370 с/кадр; пик памяти −160 МиБ.
- Пост-шаг **RT3_POST PASS**: сырые кадры стока и RT3, закодированные стоковым кодером, совпадают с прод-мастером RT6 по пакетам ProRes (202/202).
- Комплект выката в прод готов и проверен на CPU. Ставит его ведущий по своей команде, после того как пользователь посмотрит результаты.

## 1. Факты (a): переходы хост↔карта на кадр окна

Источники: P0 (dmon, 4.649 с/кадр) и код прод-дерева; копии исходников в `tve/wp/RT3/ref/`, md5 совпадают с `/opt/ai/ComfyUI`. Кадр 1440×2560: fp32 44.2 МБ, fp16 и u16 по 22.1 МБ. Вход 720p fp32 — 11.1 МБ.

**Время и PCIe по узлам (P0)**

| узел | с/кадр | загрузка | rx / tx, МБ/кадр |
|---|---|---|---|
| ImageScaleBy (lanczos) | 0.109 | GPU 0 %, CPU 162 % | 0.3 / 0.3 |
| Preprocess | 0.012 | | |
| VAEEncodeTiled | 0.815 | GPU 96–98 % | 49.8 / 11.7 |
| KSampler | 0.587 | | 302.6 / 45.9 (поток весов DiT) |
| VAEDecodeTiled | 2.074 | GPU 99 % | 27.6 / 60.6 |
| PostProcessing (lab) | 0.132 | GPU 49 %, CPU 544 % | 89.7 / 69.5 |
| FrameInterpolate ×3 | 0.161 | GPU 67–69 % | 19.1 / 109.6 |
| SaveVideo | 0.748 | | 1.5 / 1.8 |
| весь шот | 4.649 | | 476.7 / 275.8 |

**Сток по коду.** Все копии pageable:

| этап | что переходит | кто тратит время |
|---|---|---|
| lanczos | ничего, работает PIL на CPU | CPU |
| encode | H2D fp16 22.1 МБ | CPU готовит `x*2-1` |
| decode | плитки D2H fp16 26.5 МБ (площадь ×1.198) | склейка fp32 и `(x+1)/2` на CPU |
| post | H2D content 44.2 + style 44.2, D2H 44.2 | арифметика на CPU, LAB на карте |
| RIFE | H2D fp16 22.1 (перевод на CPU), D2H 2 кадра fp32 = 88.5 | карта и CPU |
| SaveVideo | квантование 3 кадров | CPU |

**С RT3**

| этап | что переходит | как |
|---|---|---|
| lanczos | H2D 11.1, D2H 44.2 | через pinned |
| encode | как в стоке | склейка на карте |
| decode | D2H fp32 44.2 + парковка открытых клеток ≈ 8.7 МБ (в геометрии теста) | кольцо pinned-слотов 3 × 64 МБ |
| Tail | H2D 88.5, D2H 3 кадра u16 = 66.4 | через pinned-кольцо |

Байтов через PCIe не становится меньше. Выигрыш в другом: с CPU уходит работа, а копии идут через pinned-память. Decode и так загружает карту на 99 %. Остаток dmon сверх видимого в коде (encode rx 49.8 против 22.1, decode tx 60.6 против 26.5) я не разложил.

Держать декодированные кадры на карте до Tail нельзя: нужно ~1.5 ГБ на 68 кадров, а пик режима C — 19.5 из 19.9 ГБ. На будущее остаётся объединённый decode + Tail по темпоральному чанку.

## 2. Реализация

**Склейка.** `tve/rt3/rt3_patch.py` вставляет `tve/rt3/rt3_blend_block.py` в `vae.py`; `tve/tve_patch.py` я не трогал.
- В `tiled_vae` добавлены аргументы `rt3` и `rt3_out`; без них работает прежнее тело.
- Формула и порядок сложения — как в стоке; деление — тензор на тензор.
- Режим парковки по умолчанию `CMP50_RT3_PARK=all`: пик VRAM как у стока. При OOM — стоковое тело.
- На CPU-тензорах блок работает только с `CMP50_RT3_ALLOW_CPU=1`; этот переключатель нужен только тестам.
- Прод-`vae.py` 22b1da26 → `tve/wp/RT3/out/vae_live_rt3.py` c5db76ea (совпадает с серверной копией). Выход V1 → `vae_v1_rt3.py` dcb26866.

**Узлы.** `comfy_nodes/cmp50_turing/rt3_core.py`:
- Lanczos — точная целочисленная копия Pillow;
- `quant_u16`;
- `PinnedStager`.

`comfy_nodes/cmp50_turing/rt3_nodes.py`:
- `Cmp50RT3ImageScaleBy`;
- `Cmp50RT3VAEEncodeTiled`;
- `Cmp50RT3VAEDecodeTiled` — выходной шаг на карте;
- `Cmp50RT3Tail` — LAB + RIFE + u16, пишет сырой мастер S2 (`.rgb48` + `.json`);
- для ворот: `Cmp50RT3DumpStock`, `Cmp50RT3Probe`.

**Строка регистрации для `__init__.py`** (вставляет владелец s1s2):
```python
try:  # RT3 (2026-12-08): frames on the card
    from .rt3_nodes import register as _rt3_register
    _rt3_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_turing: RT3 nodes not registered")
```

**Изменения графа** (зона `sr4k.py`, не моя; так граф собирают ворота):
- у трёх узлов меняется `class_type`;
- PostProcessing и FrameInterpolate удаляются;
- добавляется `Cmp50RT3Tail(images=decode, original_resized_images=upscale, interp_model=loader, multiplier=3, fps=60, path=…)`;
- ProRes кодирует финализатор S2.

**md5.** Локальные совпадают с серверными в `/data/ep01/ops4k/RT3/`, сверено в 20:19Z.

| файл | md5 |
|---|---|
| rt3_blend_block.py | 1386ccc289abe0da58645923725eb6de |
| rt3_patch.py | f92f8254076b96fc718d873e56d3b447 |
| rt3_core.py | b462d139572599e0691e774f526ef7c7 |
| rt3_nodes.py | 68a3ed58e5290c6ced39844d4a37ec2e |
| rt3_gate.sh | 48d1c5de75ab160019a8997e78f75288 |
| rt3_gate_post.sh | 7c1ffa7c945d988918280d6e9f07ae63 |
| rt3_gate_run.py | 44c26193658ab58e95543befba41253f |
| rt3_verdict.py | f452c87f105d098aa1fefa7bb5187c51 |
| rt3_bw.py | 4505c865528acfdcd0789bbae3bce7f2 |
| rt3_master_cmp.py | d4d46c191888c3d534b71b191854c051 |
| rt3_gate_init.py | 58df273610e99780f1efc40ce4b9d3a4 |

Тесты:
- test_blend_cpu e772aeca;
- test_lanczos_cpu 185c4a29;
- test_tail_cpu 43127231;
- test_vae_nodes_cpu 8ca868d5;
- test_gate_cpu 0cc03c1c;
- test_master_cpu e4546c37;
- test_post_cpu 0cdbb808;
- check_3070 700707ad.

## 3. CPU- и 3070-ворота — все PASS

Логи — `/data/ep01/ops4k/RT3/logs/`. Запуск — `rt3_cpu_run.sh` (`CUDA_VISIBLE_DEVICES=`, nice 19, 4 потока).

| ворота | что сравнивается | итог | лог |
|---|---|---|---|
| склейка | сток `tiled_vae` из прод-`vae.py` против блока RT3: 11 случаев + режимы парковки | 17 PASS | 201717Z |
| склейка на 3070 CUDA | то же на карте | PASS | `tve/wp/RT3/logs/test_blend_3070_20261208T201721Z.log` |
| узлы VAE, настоящие веса | через настоящие nodes.py/sd.py: decode с плитками 128/32 (6 плиток) и 96/24 (15), encode с 6 плитками; путь узла `rt3` | 9 PASS | 201218Z |
| Lanczos | против PIL на 6 настоящих кадрах 040 + синтетика | 16 PASS | 202005Z |
| Tail | настоящие color_fix, nodes_seedvr и IFNet, 6 случаев: post sha, float, u16, шаги | 17 PASS | 202026Z |
| 3070 | шаги, fp16, quant_u16, lanczos на CUDA, стейджер 7.9 ГБ/с (pageable 6.1) | PASS | `check_3070_20261208T193431Z.log` |
| сравнение мастеров | RawFrames и пакеты ProRes | 7 PASS | 200006Z |
| пост-шаг ворот | PASS / FAIL / SKIP на подложенных данных | 5 PASS | 202037Z |
| драйвер и вердикт | мок ComfyUI + настоящие Probe/RawWriter | 27 PASS | 201820Z |
| preflight 040 full | установка в мок-дерево dev и откат с проверкой md5 | PASS | preflight_20261208T201728Z |

Первый прогон теста узлов VAE (200722Z) упал на проверке пути. Блок отказывался от CPU-тензоров, и узел молча уходил в запасной путь, хотя выход совпадал со стоком. Поэтому ворота проверяют путь узла, а не только выход.

**Отрицательные контроли — все пойманы**

| ворота | контроль | результат |
|---|---|---|
| склейка | плитка сдвинута на 1 px | 432054 элемента расходятся |
| | вес +1 ulp | 81 |
| | обратный порядок сложения | 66211 |
| | умножение на обратное вместо деления | 66390 |
| | плохая форма плитки | запасной путь |
| узлы VAE | латент +1e-2 | 271508 |
| | без переключателя | путь `rt3-fallback`, выход равен стоку |
| Lanczos | коэффициент +1 | 1 из 66.4 млн |
| | отводы сдвинуты на 1 px | 54 млн |
| | bicubic вместо lanczos | пойман |
| | округление вместо усечения | пойман |
| Tail | fp16 content перед LAB | пойман |
| | LAB +1 ulp | пойман |
| | округление вместо усечения | пойман |
| | шаг RIFE +1e-3 | пойман |
| | перестановка кадров | поймана |
| | RawWriter: чужой путь, неверная форма | отклонены |
| вердикт | raw_byte, raw_missing | G_RAW |
| | dec_hash | G_DEC |
| | up_stride | G_UP |
| | path_stock | G_PATH |
| | run_error | G_RUNS |
| | bw_corrupt, bw_no_gain, bw_slow | G_BW |
| | mem_over, mem_grow_300MB | G_MEM |
| | post_hash | G_POST |
| | rt3only_short | G_RAWOK |
| | full_no_stock | падает 6 проверок |

Положительный контроль mem_grow_200MB даёт PASS.

## 4. Результаты GPU-ворот

Окно ведущего 2026-12-09 04:36–04:45Z, карта 1, путь RT6 (vae.py f366b4ba + drop-in `50-rt6.conf`), окружение pass C прода. Каталог ворот: `/data/ep01/ops4k/RT3/gate_20261209T043634Z`.

| проверка | итог |
|---|---|
| G_ENV (оба запуска) | PASS: dev ComfyUI с окружением прода (pass C + RT6) |
| G_UP | 68/68, форма, dtype и шаги совпадают |
| G_DEC | 69/69 |
| G_RAW | 202/202, сырые кадры байт в байт |
| время рендера шота 040 | сток 242.3 с → RT3 219.3 с (−23 с, −9.5 %) |
| заменённые этапы | 2.734 → 2.370 с/кадр (−0.364) |
| пик памяти | −160 МиБ |
| upscale (окно 2026-12-08) | 0.143 → 0.017 с/кадр |

Выигрыш оказался больше прежней оценки (0.2–0.3 с/кадр по P0 и коду).

**Пост-шаг** (ведущий, юнит `rt3-post`, журнал `/data/ep01/ops4k/RT3/logs/post_040_rt6.log`):
- эталон — `/data/ep01/sr4k_rt6ab/g0/040/sr.mov` (воркер 0, RT6, окно [9, 77], чанк 21/1, async);
- сток: `RT3_MASTER PASS 040 stock: packets 202/202 equal`;
- RT3: `RT3_MASTER PASS 040 rt3: packets 202/202 equal`;
- итог `RT3_POST PASS`. Эталон сделан на карте 0, ворота шли на карте 1 — результат от карты не зависит.

**G_BW (замер, не проверка).**
- D2H: pinned 6.78 ГБ/с, pageable 6.69 (×1.01). H2D: 6.79 / 6.65.
- Посылка плана (pinned заметно быстрее pageable) опровергнута. Выигрыш RT3 — от переноса работы на карту и разгрузки CPU, а не от скорости копий.

**Решения ведущего, действуют:**
- U8-TRUNC: сток режет 12-битный источник до uint8 в lanczos. RT3 повторяет это бит в бит, без отдельного float-lanczos.
- Входящий трафик KSampler (~281 МБ/кадр) — это подкачка весов DiT, вне задачи RT3.

## 5. Что чинилось по ходу

1. **Окно 2026-12-08 ~20:25Z упало: inference_mode.**
   - Поток стейджера писал в выход узла вне `torch.inference_mode`. Он потоколокальный, а ComfyUI исполняет узлы под ним.
   - Исправление `rt3_blend_block.py` dc0a2ebc: режим вызывающего передаётся в поток, буферы создаются под `inference_mode(False)`.
   - CPU-тест с потоковым стейджером под inference_mode: мутант падает, исправление проходит.
2. **Вердикт.** Если запуск не завершился, времена печатаются как «TIMES NOT VALID». Отношение pinned/pageable в G_BW — только информация (`rt3_verdict.py` ae494605).
3. **Окно 2026-12-09 02:45Z упало по времени.**
   - Dev ComfyUI шёл без окружения pass C, сток считался 549 с против 316 с в проде.
   - Исправление:
     - `devcomfy_rt3.sh` 04e2c0e9: копия devcomfy.sh fea37771 плюс `DEVCOMFY_ENV_ADD`.
     - `rt3_envcheck.py` 0ab6af41: проверка G_ENV по pid dev-процесса.
     - `rt3_gate.sh` 8316cf6e: честный раздел бюджета между рендерами и отказ на preflight, если бюджет не вмещает оба рендера.
   - Разбор — ERR-143847.
4. **Пост-шаг:** у `rt3_gate_post.sh` (b5b87295) появился `--ref` / `RT3_POST_REF`; скрипт печатает, с каким эталоном сравнивал.
5. **Перепроверка на CPU поверх прод-vae.py RT6 f366b4ba:** RT3_RT6_CPU PASS.
   - Патч даёт 001cb014.
   - Узлы VAE совпадают со стоком.
   - Склейка: мутант падает, исправленный блок проходит, синхронный стейджер проходит.

## 6. Комплект выката (CPU, ничего не установлено)

**Где лежит.**
- Комплект: `/data/ep01/ops4k/RT3/deploy/` (сумма каждого файла — в `KIT.md5`), копия — `<repo>/tve/rt3/deploy/`:

  | файл | md5 |
  |---|---|
  | rt3_deploy.sh | d1ab29c4 |
  | rt3_postcheck.sh | c3acfaad |
  | rt3_switch.sh | 40599717 |
  | build_pkg.sh | a2fac1b1 |
  | rt3_pkg_patch.py | 05d86285 |
  | test_sr4k_graph.py | 6c0d1812 |
  | sandbox_test.sh | ebfca557 |

- Пакет `/data/ep01/ops4k/RT3/deploy_pkg` (MANIFEST.md5 12e9fbbc) собран `build_pkg.sh` из живых прод-файлов.

**Что меняет `--apply`.**

| файл | было → станет | что это |
|---|---|---|
| `comfy/ldm/seedvr/vae.py` | f366b4ba → 001cb014 | блок склейки; работает только при rt3=True от узла |
| `custom_nodes/cmp50_turing/rt3_core.py` | новый, b462d139 | узлы RT3 |
| `custom_nodes/cmp50_turing/rt3_nodes.py` | новый, 68a3ed58 | узлы RT3 |
| `cmp50_turing/__init__.py` | 097f3855 → fff8be13 | блок регистрации после блока S2 |
| `/home/lmserver/mf1207/sr4k.py` | 44ba49a5 → fb4a0ed3 | переключатель `SR4K_RT3` / `M/sr4k_rt3.gN`, по умолчанию off |

Блок регистрации, который комплект добавляет в конец `__init__.py`:
```python
try:  # RT3 (2026-12-09): frames on the card (bit-exact twins of ImageScaleBy, VAEEncodeTiled, VAEDecodeTiled + tail)
    from .rt3_nodes import register as _rt3_register
    _rt3_register(NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
except Exception:  # noqa: BLE001
    LOG.exception("cmp50_turing: RT3 nodes not registered")
```

**Почему так.**
- **Переключатель в sr4k.py.**
  - Без правки графа узлы RT3 никогда не используются.
  - Когда он on, async-шоты получают граф с тремя переименованными узлами и Cmp50RT3Tail вместо PostProcessing + FrameInterpolate + Cmp50ProResRaw. Это то же преобразование, что делали ворота.
  - Хвост пишет тот же raw и sidecar для того же финализатора S2. Шоты с RT3 получают в win.json `"rt3": "on"`; up_to_date и verify_masters лишний ключ игнорируют (проверено по коду).
  - Комплект откатывается на стоковый граф (со строкой SR4K_RT3_OFF), если:
    - шот в sync-режиме;
    - у воркера нет какого-то из узлов RT3;
    - `SR4K_RAW_DIR` — не `/dev/shm/cmp50sr`;
    - граф не такой, как ожидалось.
- **Узлы обязаны лежать в cmp50_turing:** хвост вписывает в sidecar «finalizer» как `prores_async.py` из своего же каталога.
- **Drop-in не нужен:** узлам RT3 окружение не нужно. Комплект останавливается, если находит `CMP50_RT3*` в drop-in или в окружении воркеров.

**Как работает.**
- **Проверка md5:** пять файлов пакета закреплены по md5. `prores_async.py` 68578a49 и `cmp50_video.py` 7fe4debd должны быть неизменны. При неизвестном md5 любого целевого файла — остановка до первой записи.
- **Бэкапы:** рядом с оригиналами, `<file>.bak-rt3-<TS>`.
- **Скрипт отката:** `deploy/rollback_<TS>.sh` пишется до первой установки. Он возвращает три файла, уносит файлы узлов и переключателя в `deploy/removed_<TS>`; воркеры потом перезапускает ведущий.
- **Установка атомарная:** временный файл + mv, владелец и права — как у заменяемого файла.
- Устаревшие .pyc удаляются.
- Повторный запуск безопасен. Комплект ничего не перезапускает и не включает переключатель.

**Проверки.**

| проверка | итог |
|---|---|
| SR4K_GRAPH_TEST (main() обоих sr4k.py на шоте 040, рендер заглушен) | PASS |
| RT3_SANDBOX (копии трёх каталогов, root) | 33/33 PASS |
| прод `rt3_deploy.sh --check` | CHECK_OK, ничего не записано |
| прод postcheck до выката | POSTCHECK_FAIL, как и должно быть |

- **SR4K_GRAPH_TEST:**
  - Переключатель off или не задан: граф совпадает с исходным, в async и sync.
  - Переключатель on: граф совпадает с rt3-графом ворот (каноническое сравнение, пробы выброшены).
  - Стоковый прод-граф совпадает со стоковым графом ворот.
  - Откаты и отказы проходят; отрицательные контроли ловят неверную связь.
- **RT3_SANDBOX:**
  - Проверка, установка, повторная установка, откат, повторный выкат после отката.
  - Сбой, вставленный после vae.py, плюс откат: дерево вернулось к прод-md5.
  - Отрицательные случаи: подменённый пакет, неизвестный md5, drop-in с CMP50_RT3, чужой rt3_nodes.py, изменённый prores_async.py, испорченный бэкап (ROLLBACK FAIL).
  - Переключатель и все ветки postcheck, включая настоящий ffprobe по мастеру RT6 (202 пакета).
- **Postcheck на проде до выката:** реальный object_info прочитан (узлов RT3 нет, старые узлы на месте), заголовок pyc у vae.py совпадает с текущим файлом.

Журналы: `/data/ep01/ops4k/RT3/deploy/logs/` (build_pkg, test_sr4k_graph, sandbox, check_prod, postcheck_predeploy).

**Порядок по команде ведущего (root):**
```
cd /data/ep01/ops4k/RT3/deploy
bash rt3_deploy.sh --check
bash rt3_deploy.sh --apply
systemctl restart comfyui@0 comfyui@1
bash rt3_postcheck.sh            # ожидается PASS при выключенном переключателе
bash rt3_switch.sh on 1          # сначала одна карта
# один шот SR4K на карте 1
bash rt3_postcheck.sh            # строки узлов RT3, пакеты sr.mov, нет ENCODE_FAILED
bash rt3_switch.sh on all
```
Откат: `sudo bash /data/ep01/ops4k/RT3/deploy/rollback_<TS>.sh`, затем `systemctl restart comfyui@0 comfyui@1`.

## 7. Не проверено
1. Регистрация узлов через `cmp50_turing/__init__.py` в настоящем процессе ComfyUI. В воротах узлы жили в отдельном dev-пакете `cmp50_rt3_gate`. После перезапуска это проверит postcheck по object_info.
2. Финализатор S2 на raw от Cmp50RT3Tail. Пост-шаг кодировал через `rt3_master_cmp.py`. Поля sidecar сверены с `prores_async.dump`, raw совпадает байт в байт. Первый шот на карте 1 + postcheck — это и будет проверка.
3. Ни одного прод-шота с включённым RT3.
4. Разгрузка CPU не измерена числом.
5. Цена парковки `all` отдельно не измерена: она входит в общее время ворот.
6. Остаток трафика encode/decode сверх видимого в коде по dmon не разложен.

Закрыты пункты прежнего «Не проверено»:
- прогоны на CMP: равенство на sm_75, пик памяти, скорость копий, время заменённых этапов;
- хвост на CUDA и узлы VAE в fp16 на карте: покрыты G_RAW и G_DEC;
- прод-мастер с другой карты: совпадает по пакетам;
- пост-шаг опробован;
- патч ложится на линию K1/RT6 (прод-vae.py f366b4ba).

Каталог drop-in без `40-sr4kx.conf` вне прогонов SR4K — так задумано: скрипты SR4K ставят и убирают его сами (подтвердил ведущий).

---

Основные файлы:
- `<repo>/tve/rt3/` — патч, ворота, тесты; `tve/rt3/deploy/` — комплект выката;
- `<repo>/comfy_nodes/cmp50_turing/rt3_core.py`, `rt3_nodes.py`;
- `<repo>/tve/wp/RT3/out/vae_live_rt3.py`, `vae_v1_rt3.py`;
- `<repo>/tve/wp/RT3/CHECKPOINT.md`;
- сервер: `/data/ep01/ops4k/RT3/{code,tests,logs,deploy,deploy_pkg}`, `rt3_gate.sh`, `rt3_gate_post.sh`.

Чекпоинт в памяти: `<home>/.claude/projects/G--PearlCoin-cmp50hx-unlock/memory/checkpoint_2026_12_08_rt3_frames.md`.
