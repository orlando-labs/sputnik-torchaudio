# Устранение отставания от Python, 2 декабря 2026

## Причины

На длинных CPU-тензорах доминирует общий LibTorch; на коротких клипах —
обвязка Sputnik. Профиль старого `Spectrogram` за 5004 вызова показывает
5005 dtype, 5005 rank, 15014 shape, 15014 generic unary, 5007 binary и 5006
audio kernel вызовов, включая небольшой постоянный setup. Это примерно
десять native-переходов на один STFT, с промежуточными Tensor-обёртками,
списками, closure/map и повторным чтением task execution mode.
Публичный `DType` дополнительно создавал служебную map; чтение метаданных
не должно требовать создания такого объекта внутри DSP.

После оптимизации тот же профиль даёт ровно 5004 `sta_spectrogram`; dtype,
rank, shape и generic unary/binary исчезают из повторяющегося пути. Оставшиеся
единичные вызовы относятся к подготовке и описанию результата. Проверки внутри
самого DSP не удалялись; границы укрупнены. Логи обоих профилей хранятся в
`build/optimization-2026-12-02/profile-{before,after}-stft.log`.

Другие существенные причины:

- μ-law использовал blocking `Tensor.to` ради CPU-cast, проходя через worker.
- Mel/DCT projection создавал три промежуточные обёртки на transpose/matmul.
- `FeaturePlan` всегда делал `.to` и `execution_batch`, в том числе для уже
  размещённого CPU float32, хотя CPU kernels выполняются inline.
- WAV PCM24 оставался в scalar-цикле с выбором формата и типа результата на
  каждом отсчёте; PCM16/32 уже имели специализированные пути.

## Исправления

`native/dsp.cpp` объединяет ATen-операции одного DSP-примитива за одной
проверяемой native-границей. Composition модулей, выбор параметров, вычисление
GCD/геометрии sinc, mel frequency policy, sample rate и device policy остаются
в Sputnik. Построение тензора sinc, triangular filters и SNR scale также
объединено за одной границей вместо цепочки мелких Tensor-вызовов. Спектрограммы
обычных mono/stereo форм не требуют pack/unpack; дополнительные batch-оси
сохраняются через reshape. Transform кэширует стабильные options, а registered
окно/матрица остаётся живым Tensor, в том числе после `load_state_dict!` и `.to!`.

Новые пути используют прежний TensorCore, `ExecutionGuard`, обработку ошибок
и ATen autograd. Пустой resample сохраняет readonly alias; preemphasis создаёт
собственную копию. Сохраняются dtype и порядок арифметики μ-law, в том числе
точные целочисленные коды. Настройки FFT, качество sinc и benchmark tolerances
не ослаблены. PCM24 получает отдельные SIMD-доступные циклы для float32 и
левовыровненного int32 с сохранением точного знака и нормализации.

## Проверки корректности

`tools/test` проходит в VM и full native; bytecode fallback запрещён. Добавлены
noncontiguous batched STFT/ISTFT round trips для трёх normalization modes,
readonly/empty, no_grad/inference и восстановление grad mode, live registered
window после загрузки состояния, dB clamp gradient на границе, prefix-length
noise energy и его autograd. C++-проверки
PCM24 покрывают крайние signed-коды и переход через 32768-sample chunk.
PCM8/16/24/32, float32/64, AAC и FLAC regression suite также проходит.

Градиент dB на самой границе clamp проверен по установленному Python/LibTorch
эталону; он равен нулю. Независимые scalar DFT/sinc oracles остаются в suite.

## Методика измерения

Полный трёхсторонний benchmark: 180 сценариев, 1/4 CPU-треда, три независимых
процесса на lane/profile, три прогрева, семь повторов. Все lane загружают один
и тот же `libtorch_cpu.dylib` из Python wheel, проверяемый по SHA256.
Хост — Apple M4, 10 CPU-ядер; hardware metadata сохранены в
`build/optimization-2026-12-02/hardware.txt`.
Проверяются все элементы выходов, complex, integer codes и градиенты.
Lossy CoreAudio/FFmpeg differences не считаются численной эквивалентностью;
ratios для них подавляются.

Снимок старой версии хранится в `build/optimization-2026-12-02/before/`:
исходники, VM manifest, native executable, native build log и обе dylib.
Дополнительный чередующийся A/B использует этот снимок и новые исполняемые
файлы, проверяет numerical outputs и hashes до/после запуска. Для коротких
DSP-клипов выполняется 500 iterations в каждом повторе; остальные настройки
совпадают с полной матрицей. Профилирование и компиляция не идут одновременно
с измерениями.

Во время первого промежуточного прогона на хосте обнаружен сторонний notebook
training worker. Перед итоговым прогоном он завершился; процесс отсутствует в
`host-before-final.txt`. Разброс между процессами сохранён в JSON. Небольшие
изменения при большом CV не следует трактовать как подтверждённое ускорение.

## Измеренный эффект

Чередующийся A/B, один CPU-тред; время в микросекундах. Старая и новая версии
проверены по всем элементам выходов, hashes исходников/бинарников/fixtures неизменны.

| Сценарий | VM до | VM после | Ускорение VM | Native до | Native после | Ускорение native |
|---|---:|---:|---:|---:|---:|---:|
| spectrogram_short | 37.39 | 12.54 | 2.98× | 14.68 | 8.30 | 1.77× |
| resample_functional_short | 146.36 | 42.12 | 3.47× | 53.80 | 28.83 | 1.87× |
| resample_cached_short | 46.77 | 16.54 | 2.83× | 19.31 | 11.56 | 1.67× |
| setup_resample | 109.40 | 40.93 | 2.67× | 42.05 | 28.66 | 1.47× |
| setup_linear | 65.28 | 22.64 | 2.88× | 24.49 | 15.24 | 1.61× |
| setup_dct | 64.00 | 14.72 | 4.35× | 21.68 | 11.26 | 1.93× |
| mfcc_short | 125.84 | 44.56 | 2.82× | 46.98 | 27.62 | 1.70× |
| amplitude_db_short | 54.66 | 12.23 | 4.47× | 16.17 | 7.36 | 2.20× |
| mu_law_encode_short | 51.08 | 12.72 | 4.02× | 25.47 | 8.61 | 2.96× |
| add_noise_short | 42.84 | 8.70 | 4.92× | 13.02 | 5.18 | 2.51× |
| preemphasis_short | 23.51 | 7.26 | 3.24× | 7.71 | 3.60 | 2.14× |
| spectral_centroid_short | 63.70 | 18.62 | 3.42× | 23.90 | 11.98 | 2.00× |
| feature_plan_short | 167.73 | 62.15 | 2.70× | 73.85 | 36.30 | 2.03× |
| decode_full_wav_s24_long | 2244.22 | 288.04 | 7.79× | 2222.00 | 283.25 | 7.84× |

Для 4 тредов STFT ускорился в 1.98×/1.40× (VM/native), functional resample — 3.19×/1.75×, PCM24 — 7.69×/7.55×.

[Все A/B времена, CV, hashes и численные проверки](../build/optimization-2026-12-02/matched-final/results.json).
[Полный итоговый Python/VM/native отчёт](python-benchmark-results.md).

Воспроизведение после полного comparative run (из корня torchaudio):

```sh
build/python-benchmark/bin/python build/optimization-2026-12-02/compare_versions.py \
  build/comparison-final-2026-12-02 build/optimization-2026-12-02/matched-rerun
```

Первый A/B (`matched/`) остановлен финальным audit: inventory ошибочно включал
автоматически изменяемый `.sputnik/vm` cache. Источники, бинарники и fixtures
оставались неизменны. Генерируемый cache исключён; A/B полностью повторён в
`matched-final/`, включая numerical и integrity gates. Итог использует только этот повтор.

Остаётся фиксированная стоимость динамического вызова и Tensor-обёртки в VM
на самых дешёвых операциях; она видна в gain/preemphasis и не скрывается агрегатом.
На длинных операциях доминирует LibTorch. Дополнительная native-граница сокращает
обвязку, но не превращает композицию модулей в единственный fused GPU kernel.
