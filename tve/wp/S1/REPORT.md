<!-- saved by main agent from transcript of s1s2-pipeline, message 2026-12-08T19:31:41.691Z (subagents may not write REPORT files: hook) -->

## Отчёт S1 — клиентские правки

- **S1.1** выкачен предшественником в 17:49Z (cmp50_video.py 7fe4debd). Бэкап — `/data/ep01/ops4k/rollback_20261208T174904Z/`.
- **S1.2** в кандидате sr4k.py 44ba49a5: хвост 4n+1 за переключателем `M/sr4k_tail`, по умолчанию 4 — то есть старое окно. Готовность шота теперь считается по покрытию плана.
  - Офлайн-проверка `check_s12.py`, подогнанная под переключатель, прошла по 182 шотам:
    - при `SR4K_TAIL=4` старое окно воспроизводится 182 из 182;
    - `final_cut_4k` принимает новые окна 182 из 182 и отвергает окна на кадр короче 182 из 182;
    - кадров меньше на 1,02 % (с дополнением до 4n+1 — на 2,03 %).
  - Отрицательный контроль: копия со сдвигом хвоста на кадр даёт FAIL по 93 шотам.
  - GPU-часть S1.2 входит в ворота S2 (рендер N). Длинный шот туда не вошёл — ему нужно ещё 6–8 минут окна.
  - `masters.json` в этой проверке старый: в нём 10 готовых шотов.
  - Поведение SeedVR2Preprocess на окнах не кратных 4n+1 я заново не проверял — опираюсь на запись предшественника.
- **S1.3** (ровные чанки) — без изменений относительно базы.
- **S1.4** — переключатель `SR4K_MASTER` / `M/sr4k_master.gN`, по умолчанию sync.
- **Учтите при выкате:** замена sr4k.py действует сразу на **обе** карты с их следующего шота. При настройках по умолчанию поведение прежнее, но в `win.json` появятся три новых поля: `master`, `graph_seconds`, `tail`.

---

Файлы:
- Код: `G:\PearlCoin\cmp50-studio\comfy_nodes\cmp50_turing\prores_async.py`, `G:\PearlCoin\cmp50-studio\comfy_nodes\cmp50_turing\__init__.py`, `G:\PearlCoin\cmp50-studio\tve\wp\S1\sr4k.py`, `G:\PearlCoin\cmp50-studio\tve\wp\S1\verify_masters.py`, `G:\PearlCoin\cmp50-studio\tve\wp\S1\check_s12.py`
- Ворота и тесты: `G:\PearlCoin\cmp50-studio\tve\wp\S2\s2_gate.sh`, `G:\PearlCoin\cmp50-studio\tve\wp\S2\s2_verdict.py`, `G:\PearlCoin\cmp50-studio\tve\wp\S2\s2_cpu_test2.py`, `G:\PearlCoin\cmp50-studio\tve\wp\S2\s2_gate_mock.py`
- Выкат: каталог `G:\PearlCoin\cmp50-studio\tve\wp\S2\d1\` (`s2_deploy.sh`, `s2_rollback.sh`, `s2_d1lib.sh`, `s2_d1_mock.py`) и `G:\PearlCoin\cmp50-studio\tve\wp\S2\stage\`
- Чекпоинт: `G:\PearlCoin\cmp50-studio\tve\wp\S2\CHECKPOINT.md`
- Журналы на сервере: `/data/ep01/ops4k/S2/{cpu2.log, mock.log, d1mock.log}`

