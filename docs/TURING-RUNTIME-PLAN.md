# Видео/мультфильмы на lmserver и своё ПО «Turing Runtime» для BF16/FP8 — разбор и план (2026-12-06)

Задачи пользователя (2026-12-06):
1. «посмотри профессионально — какие модели можно установить для создания качественных студийных клипов (с качеством как
   в кино) и профессиональных мультфильмов с превосходным качеством для системы Lmserver».
2. «и потом подумай как можно оптимизировать (написать свое профессиональное П.О) для работы на данных картах Turing BF16 и
   FP8 — желательно без большой потери производительности».

Статус: разбор и план. На lmserver ничего не ставилось и не запускалось (утреннее указание: сервер занят LLM — не трогать).

**Обновление 2026-12-06 вечер (разрешено «тестировать и настраивать»):** Ф0, Ф1 (без обновления ComfyUI — в 0.43 всё нужное уже есть)
и Ф2 для H3 выполнены и замерены. Итог, установка, замеры и откат — в `VIDEO-STACK.md`. Кратко: H3 штатно 515 с/шаг → своё М1
`Cmp50HalfSafe` + INT8-внимание + int8_convrot + turbo-LoRA = 42 с/шаг, клип 5 с со звуком за 351 с (оценка ниже «4.5–7 мин» подтвердилась);
точность М1 против FP32 — 1–1.6 % отн. L2, отрицательный контроль (FP16 без масштаба) даёт NaN. Wan2.2 720p×81: 997 с → 457 с (INT8-внимание).
Ф3 (FP8/NVFP4 через Humming) и Ф4 (своё ядро внимания) не начинались: INT8-внимание ComfyUI-kitchen качество устроило (кадры просмотрены).
SeedVR2-апскейл: 95 % времени — VAE; тайл 1024 вместо 512 — быстрее на 38 % и ближе к эталону «весь кадр». fp16-накопление
comfy-kitchen (CUTLASS conv3d) на sm_75 ПАДАЕТ (Xid 43) — для CMP закрыто. Подробно — `VIDEO-STACK.md` §3а, §5.

## 1. Проверенные факты (проверял сам, источник указан)

| Факт | Источник |
|---|---|
| Лицензия MiniMax H3: «Applicable Territory = worldwide, excluding EU, UK, Republic of Korea, USA»; §V.4 запрещает use/reproduce/distribute/**display** Works «or any of their Outputs» вне территории; AUP п.12 — публиковать только с явной пометкой «machine-generated»; заявка на лицензию для исключённых стран — https://platform.minimax.io/h3-license | `MiniMaxAI/MiniMax-H3` LICENSE (стр. 3–10, 42, 76) + docs/QA-about-License.md |
| ComfyUI master: fp16 разрешён Wan (все варианты: T2V/I2V/VACE/HuMo/S2V/Animate/Animate2/SCAIL/SCAIL2/RelayVSR/WanDancer), HunyuanVideo15, Flux/Flux2, Anima, SeedVR2, LongCatImage, MiniMaxMusic3; **только bf16/fp32**: MiniMaxH3, LTXV/LTXAV, QwenImage/QwenImage21, Flux3, ZImage, Kandinsky5, HunyuanVideo 1.0 → на Turing они считаются в FP32 | `comfy/supported_models.py`, `supported_inference_dtypes` |
| int8_convrot (int8_tensorwise) = W8A8, активации квантуются внутри ядра, ConvRot (Адамар, группа 256); ядра CUTLASS/cuBLASLt IMMA **SM ≥ 7.5**; иначе деквант | comfy-quants `docs/formats/int8_tensorwise.md` |
| comfy-kitchen INT8-внимание: `_NATIVE_MINIMUM_CAPABILITY = (7, 5)`; сборка по умолчанию Linux `75-real;80-real;89;90a-real;100f;120f`; Apache-2.0 | `comfy_kitchen/sage_attention.py:24`, `setup.py:84`, GitHub API |
| ComfyUI: флаг `--use-ck-attention`; узел `ModelComputeDtype` (fp32/fp16/bf16) | `comfy/cli_args.py:153`, `comfy_extras/nodes_model_advanced.py:355` |
| Triton (main): при CC < 80 `tl.dot` «MMA … deprecated, falls back to FMA» — тензорных ядер на sm_75 нет; PR #5066 влит 2024-11-05 | `lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp:518-521`, GitHub API |
| Humming (vllm-project, Apache-2.0): GEMM смешанной точности, активации FP16 × веса INT1–8 / любой FP ≤8 бит (e4m3, e5m2, e2m1) — **SM75+** | README Humming |
| Marlin для Turing влит в vLLM 2025-12-16 (PR #29901) | GitHub API |
| RTX 3090 FE: FP16 тензорные с FP32-накоплением 71 TFLOPS, BF16 71, FP16 с FP16-накоплением 142; TITAN RTX (TU102, 72 SM): 130.5 / 130.5 | NVIDIA GA102 whitepaper, приложение (стр. 44 PDF) |
| CMP 50HX (наш замер, разблокировка): FP16 тензорные ~85 TFLOPS с FP32-накоплением, FFMA ~12.9 TFLOPS, DP4A ~54 TIOPS, D2D ~499 ГБ/с | память проекта / docs |
| Лицензии HF: Wan2.2 T2V/I2V A14B — apache-2.0; Kandinsky-6.0-Pro — MIT; LTX-2.5 и HunyuanVideo-1.5 — other; репозитории hyperflow-h3-flash, Pika-H3-Flex, larryvrh/MiniMax-H3-Turbo-Lora, coolthor/H3-Super-Acceleration-Turing существуют | HF API |
| GitHub-лицензии: comfy-kitchen Apache-2.0, Humming Apache-2.0, star7 H3 fp16 loader MIT; **comfyui-turing-utils и flash-attention-turing — лицензии нет** (код брать нельзя, только как образец/спросить автора) | GitHub API |

Со слов исследователей (источники у них, сам не перепроверял): рейтинг Artificial Analysis open weights (H3 1163, Hyperflow H3 1155,
Pika H3 Flex 1121, LTX-2.5 ~937; Wan 2.5–3.0 закрыты); арена turbo-LoRA H3 (6–8 шагов ≈ база 28; 4 шага −50…−190 Elo; лучший —
larryvrh v4, 6 шагов); H3 int8 на 2080 Ti 22G работает (88.9 с/шаг при 960×540×362, Triton 3.2 + torch 2.6 + Sage 1.0.6);
LTX-2.5 int8_convrot на Turing → NaN; H3 pruned int8 = 19.53 GiB (в 20 ГБ целиком не влезает).

## 2. Рекомендуемый набор моделей для lmserver

Основа — семейство Wan (Apache-2.0, без территориальных ограничений, в ComfyUI на Turing идёт в FP16 штатно).

| Этап | Модель | Почему |
|---|---|---|
| Видео (основа) | Wan2.2 T2V A14B (есть) + **I2V A14B** (докачать, GGUF Q6/Q8) | fp16, Apache; I2V от ключевого кадра = контроль композиции |
| Видео (макс. качество) | MiniMax H3 (есть) | лучший открытый; на CMP по умолчанию FP32 (медленно), лицензия — см. §1 |
| Кадры/раскадровка | FLUX.2 klein 4B (Apache, fp16) | мульти-референс, 4 шага, ~13 ГБ |
| Правка кадров | Qwen-Image-Edit-2511 (Apache) | на Turing FP32 → только int8/GGUF |
| Единый герой | Bernini-R int8 (Apache, на Wan2.2), Wan VACE; LoRA персонажа — обучать на 3090 | |
| Пение/липсинк | Wan2.2-S2V-14B (пение — по карточке), InfiniteTalk, LongCat-Video-Avatar 1.6 (MIT, аниме) | |
| Танец/движение | Wan-Animate-2 (int8 16.65 ГБ), Wan-Dancer-14B, SCAIL-2 (MIT) | |
| Мультфильмы | AnimeGen-T2V (Apache, тюн Wan2.2), Index-AniSora V3.2 (Apache), Anima (кадры аниме) | |
| Голоса | ZONOS3-Mini (Apache, рус), CosyVoice3 0.5B (Apache), Higgs TTS 3 4B (рус+каз; лицензия non-commercial + Creator grant — проверить) | |
| Звуки | MOSS-SoundEffect v2 (Apache), HunyuanVideo-Foley (лицензия Tencent — проверить) | |
| Финиш | SeedVR2 3B/7B (fp16, Apache), RelayVSR (int8 5.2 ГБ), RIFE 4.26 (ядро ComfyUI); кодирование libx264 на CPU (NVENC нет) | |

Не ставить на lmserver: LTX-2.5 (int8 → NaN на Turing, качество ниже), Kandinsky 6 (Q4 23.7 ГБ > 20 ГБ, запусков на Turing нет),
MAGI-2 (8× Hopper), Open-H3-Regenerate-2K (плотное внимание 1440p), Viggle-Animate (≥96 ГБ).

## 3. Почему карты сейчас медленные (корень)

1. bf16-модели (H3, LTX, Qwen-Image, Z-Image, Flux3, Kandinsky5, LM ACE-Step) ComfyUI на Turing считает в FP32 на FFMA (~12.9 TFLOPS) вместо
   тензорных ядер FP16 (~85) — до ~6.5× по вычислениям.
2. Внимание: FlashAttention/cuDNN на sm_75 нет; SDPA mem-efficient — только fp16/fp32 (bf16 → math → OOM).
3. Triton ≥3.3 на sm_75 без тензорных ядер → torch.compile/Triton-ядра (Sage 1.x и др.) медленные.
4. fp8-веса — эмуляция (поканальный апкаст), выигрыш только в памяти.
По сырому счёту CMP (85 TFLOPS FP16/FP32acc) не уступает 3090 (71 BF16) — потери программные.

## 4. План ПО «CMP Turing Runtime» (ComfyUI custom node + CUDA-расширение)

Брать готовое (лицензии чистые): comfy-kitchen (INT8 GEMM W8A8 + INT8-внимание sm75), Humming (FP16 × FP8/FP4/INT веса, SM75+, FP32-аккумулятор),
star7 H3 fp16 loader (MIT, образец fp32-резидуала для H3), Marlin-SM75 (vLLM) — только как образец (на Turing там FP16-аккумулятор — риск переполнения).

Модули:
- **М1 «fp16-safe» для BF16-моделей (главный выигрыш).** Резидуальный поток, нормы, модуляции, редукции — FP32; матмулы и внимание —
  FP16 тензорные с FP32-накоплением (у разблокированной CMP FP32-накопление на полной скорости — штрафа нет). Калибровка диапазонов
  хуками на 1–2 шагах FP32-эталона на РАЗНООБРАЗНЫХ реальных промптах (урок dlssg: синтетика 21–26 дБ против 37–40 на реальных данных);
  где |x| > 65504 — масштаб степенью двойки (точен), вносится в веса/эпилог. Проверка: латенты против FP32 (конечность, отн. ошибка),
  отрицательный контроль (снять масштаб с известного слоя → должен дать inf). Порядок моделей: H3 → Qwen-Image/Z-Image → LTX → LM ACE-Step.
- **М2 форматы весов.** BF16 → FP16 при загрузке, с проверкой диапазона по тензору (точно в [2^-14, 65504], иначе масштаб 2^k);
  FP8 e4m3/e5m2 хранить 8-битными в VRAM и разворачивать в FP16 внутри GEMM (конверсия точная; e5m2 = старший байт fp16; e4m3 — приём
  Marlin lop3/prmt, sm_75 ok); NVFP4: e2m1×e4m3 точно в FP16, глобальный FP32-масштаб — в эпилоге. Цель — 14–33B модели целиком в 20 ГБ
  без подкачки по PCIe Gen2. Ядро — Humming.
- **М3 внимание.** Сначала comfy-kitchen INT8 (`--use-ck-attention`), замерить качество; при нехватке точности — своё FA2-подобное
  FP16-ядро под sm_75 (mma m16n8k8, онлайн-softmax в FP32, head dim 64/128, маски). Опыт sm_75 IMMA-ядер есть (pearl-cuda).
- **М4 два уровня как в dlssg:** «Точность» (FP16/FP32acc, М1) и «Скорость» (INT8 W8A8 ConvRot на IMMA там, где калибровка показала
  приемлемую ошибку) + переключение A/B для сравнения.
- **М5 две карты.** Текстовый энкодер и VAE — на вторую карту (штатные узлы Select Device), два плана параллельно, эксперты Wan hi/lo
  на разных картах. Тензорный параллелизм по Gen2 — позже и только по замеру (оценка исследователя для H3 USP: 1.4–1.7×, не проверено).
- **Не тратить силы:** Triton/torch.compile на sm_75 (без тензорных ядер с 3.3); TensorRT для видео-DiT (ComfyUI_TensorRT заброшен с 2024-10).

Этапы и ворота:
- Ф0 (короткое окно ≤ 20 мин, когда сервер свободен): один шаг H3 в реальной форме — по умолчанию / `ModelComputeDtype` fp16 /
  `--use-ck-attention`; шаг Wan2.2 720p; микробенч int8_linear и внимания в реальных формах. Узнать, какое внимание стоит на 3090.
- Ф1 (без кода): обновить ComfyUI 0.43→master и comfy-kitchen, включить ck-attention, Wan в fp16, TE/VAE на вторую карту. Ворота: нет NaN,
  латенты против эталона.
- Ф2: М1 + калибратор (H3 первым). Ворота: отн. ошибка латентов против FP32 в пределах порога, A/B на глаз, отрицательный контроль.
- Ф3: М2 (FP8/NVFP4 в VRAM через Humming). Ворота: деквант бит-в-бит против torch, скорость.
- Ф4: М3 своё ядро внимания (если ck-attention не устроит по качеству).
- Ф5: встроить в студию (PLAN.md, этапы 3–4).
Исполнители — агенты Opus 5.5; Fable 5.2 — только руководитель/приёмка (метка lead).

Оценки (расчёт исследователя, НЕ замер): H3 1344×768×124, 8 шагов на одной CMP — по умолчанию ≥25 мин; fp16 + int8 линейные 8–13 мин;
ck-attention + int8 4.5–7 мин (+5–15 % подкачка). На 3090 — 410 с. Две CMP = два окна параллельно.
