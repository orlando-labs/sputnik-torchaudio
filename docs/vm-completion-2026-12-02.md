# MFCC и дешёвые операции VM: 2 декабря 2026

Последние полные прогоны — 180 рабочих сценариев и отдельный no-op контроль,
1/4 CPU-треда, 3 независимых процесса на режим/profile, 3 прогрева и 7 повторов.
Все режимы используют один CPU LibTorch binary. CPU и реальный MPS проверены
в VM/native, `PYTORCH_ENABLE_MPS_FALLBACK=0`. Full native без bytecode fallback.

[Подготовленный dispatch, все строки](../build/comparison-constructor-prepared-2026-12-02/report.md) ·
[Прежний routed dispatch](../build/comparison-constructor-routed-2026-12-02/report.md) ·
[Prepared raw/provenance](../build/comparison-constructor-prepared-2026-12-02/results.json) ·
[Routed raw/provenance](../build/comparison-constructor-routed-2026-12-02/results.json).

## Причины и исправления

- MFCC: dB/log и DCT projection объединены за одной native-границей. Окно, mel/DCT buffers, device/dtype и autograd остаются живыми; динамическая проверка stateful children сохранена.
- Preemphasis/Vol/gain: короткие contiguous CPU float32/64 без записи графа используют один проход и одну allocation. Noncontiguous, autograd, другие dtype/devices и tracing сохраняют ATen-путь.
- Нулевой gain возвращает исходный Tensor, как Python; первый sample preemphasis копируется напрямую.
- Tensor-конструктор избавлен от сравнения `null === ready`; проверка live TensorCore и raw-data fallback сохранены.
- VM распознаёт доказанный успешный путь конструктора с EXISTING_HANDLE leaf. Не зависит от имён Tensor/функции. Сохраняет live dispatch, field barrier, after_init!, fallback для wrong-tag/tombstone, typed/default/rest/capture/handler/budget paths.
- Один cached native leaf ABI v4 эксперимент дал лишь 1–2% на публичных вызовах и был полностью исключён. Альтернативное TaskLocal чтение и принудительные value reads дали лишь десятки ns; они тоже не включены.

## Один CPU-тред: подготовленный вызов

Время — мкс на публичную операцию, без вычитания no-op. Prepared режим выбирает
операцию один раз вне таймера в обеих реализациях; Module.call/stateful checks остаются.

| Сценарий | Python | VM | Native | VM/Python |
|---|---:|---:|---:|---:|
| mfcc_short | 41.333 | 36.680 | 24.555 | 0.89 |
| mfcc_speech | 505.986 | 499.694 | 486.458 | 0.99 |
| preemphasis_short | 4.357 | 2.536 | 0.758 | 0.58 |
| vol_short | 2.305 | 2.581 | 0.729 | 1.12 |
| gain_short | 1.078 | 1.940 | 0.573 | 1.80 |
| mel_scale_short | 4.219 | 5.674 | 3.227 | 1.35 |
| spectrogram_short | 15.255 | 10.518 | 7.495 | 0.69 |
| resample_cached_short | 18.302 | 14.570 | 11.159 | 0.80 |
| feature_plan_short | 60.872 | 60.586 | 36.836 | 1.00 |
| decode_full_wav_s24_long | 606.000 | 296.986 | 309.070 | 0.49 |
| harness_noop | 0.016 | 0.229 | 0.028 | 14.34 |

## Проверки и остатки

Оба dispatch режима прошли DSP/lossless и all-element проверки на обоих thread
profiles, включая complex STFT, integer μ-law и backward. AAC/MP3 backend differences
остаются явно отмеченными; их speed ratios подавлены. Native coverage проверено.
На самых дешёвых gain/Vol и маленьком mel matmul остаётся фиксированная стоимость
VM вызовов, TaskLocal и allocation результата. Отставание не считается устранённым
по всем строкам. На длинных DSP-задачах доминирует общий LibTorch.

Полный VM suite, C ABI suite, native call-buffer VM/native fixture и Tensor
materialization/task-local Torch tests пройдены. Добавлены проверки float32/64
равенства inference/AD paths, readonly, empty, noncontiguous, состояния дочернего
модуля и autograd. CPU/MPS логи и A/B лежат в `build/vm-completion-2026-12-02/`.
Внешний training worker на хосте не останавливался; CV всех процессов сохранён.
Небольшие различия и строки с высоким CV не доказывают ускорения.

[Constructor A/B](../build/vm-completion-2026-12-02/constructor-ab/results.json):
20% меньшее время создания Tensor wrapper; gain примерно на 8%, Vol на 6% быстрее
с одинаковыми текущими source/adapter inputs и чередованием compiler lanes.
[Дополнительные hashes compiler и header](../build/comparison-constructor-prepared-2026-12-02/compiler-provenance.json).
Снимок проверенной версии, executable, dylibs и переносимый VM manifest сохранены
в `build/vm-completion-2026-12-02/optimized-snapshot/` перед расширением API.
