# Производительность и проверка

Исторические микрозамеры ниже. [Актуальный полный Python/VM/native отчёт](python-benchmark-results.md)
содержит 252 сценария, численные проверки, CV и оставшееся отставание.

Методика: `tools/build bench/audio.s`, затем `build/bin/torchaudio.benchmark`.
Десять секунд mono float32, 48 kHz; WAV PCM16. По три прогрева, девять измерений,
медиана wall time. Отдельные строки 10ms проверяют выигрыш кэша на коротких клипах. Checksum вычисляется вне измеряемого интервала. Повторный
запуск читает файл из OS page cache: это декодирование и выделение Tensor,
а не проверка скорости диска. `resample_functional` включает подготовку ядра;
`resample_cached` использует заранее подготовленный `Resample`.
`pipeline_modules` и `feature_plan` используют одинаковые параметры и float32-ядро;
checksum позволяет проверить соответствие результатов.

## Устройство быстрых путей

- PCM WAV: `ifstream` с прямым seek к нужным кадрам; без декодирования префикса.
- Integer WAV без normalize и float32 WAV читаются сразу в storage Tensor.
- PCM16/24/32 → float32: формат выбирается вне внутреннего цикла, что позволяет SIMD.
- Для packed PCM24 отдельно выделены float32 и int32 пути без per-sample dispatch.
- Compressed macOS: ExtAudioFile читает float32 прямо в storage Tensor,
  без subprocess, JSON, base64 и списков отсчётов Sputnik.
- `channels_first` — view transpose, а не обязательное копирование всех samples.
- `Decoder` повторно использует открытый контейнер; `stream` ограничивает память.
- STFT/ISTFT, применение sinc, mel/DCT projection, dB, deltas, μ-law,
  preemphasis и clipping выполняют один DSP-оператор за одной native-границей.
  Проверки Tensor, autograd/inference context и обработка ошибок сохранены.
- Построение тензора sinc, triangular filters, noise energy/scale и spectral
  moment reduction также обходятся без цепочки generic FFI-вызовов. Параметры
  и композиция преобразований задаются в Sputnik.
- `transforms` кэшируют окна/матрицы/ядро. `FeaturePlan` дополнительно
  пропускает ненужный `.to` и выполняет CPU-операторы inline; для accelerator
  сохраняется `execution_batch` вокруг передачи и вычислений.

Это не доказательство превосходства над Python torchaudio: там также нативные
кодеки и LibTorch. Сравнение с Python должно использовать тот же codec/backend,
размеры, dtype, quality, число тредов, warm cache и отдельные холодные запуски.
Для сравнений обязателен [трёхсторонний benchmark](../bench/README.md):
180 сценариев, одинаковый LibTorch binary, проверки всех выходных элементов,
независимые повторные процессы и отдельные VM/Python, native/Python ratios.
Python используется внешним benchmark runner и не является зависимостью пакета
или `tools/test`. Предыдущие односторонние числа ниже получены с Homebrew
LibTorch; их нельзя смешивать с новым сравнительным прогоном на wheel provider.

## Проверки

`tests/audio.cpp`: PCM8/16/24/32, float32/64, RIFF padding, integer bit-exact
round trip, metadata, EOF/empty, ranges/channels_last, invalid offsets и
truncated input. Независимый CoreAudio decoder сравнивается с PCM16-путём.
`tools/test` генерирует AAC/M4A и FLAC через системный `afconvert` и проверяет
sample-accurate seek; внешняя программа используется только для тестовых файлов.
macOS sandbox может скрывать registry кодеков: compressed-проверки нужны
в обычном пользовательском процессе.

`tests/core.s`: VM и full native, STFT round trip, normalization, gradients,
resample length, transform/functional parity, mel/MFCC, dB floor, deltas,
preemphasis, μ-law, load dtype, PCM ranges, stream и FeaturePlan.
`tests/semantics.s`: независимые scalar DFT и sinc oracles, batch axes, double,
Kaiser, registered buffers/placement, per-batch dB, DCT, noise SNR, lifetime,
early stream exit и rate mismatch.

CPU macOS arm64, LibTorch 2.15.0. CUDA/ROCm/MPS performance не проверены.

## Измеренное декодирование, 1 декабря 2026

macOS 26.6.2 arm64, LibTorch 2.15.0, OMP_NUM_THREADS=1. Нативный C++ driver
`audio_bench`: 10 секунд mono 48 kHz, три прогрева, девять повторов.
Время включает open + decode + allocation, checksum после таймера.

| Формат | Медиана | Секунд аудио за секунду |
|---|---:|---:|
| WAV PCM16 | 0.180 мс | 55 581 |
| AAC/M4A | 3.702 мс | 2 701 |
| FLAC | 3.341 мс | 2 993 |

AAC — lossy, checksum отличается от WAV/FLAC. Параметры кодеков — defaults
системного `afconvert`; эти числа не сравнивают качество разных форматов.

Итоговая проверка native: `native_bytecode_fallback=false`,
`native_graph_vm_fallback_code_count=0`, `native_graph_body_coverage_full=true`.
Весь Sputnik suite выполнен с `PATH=/nonexistent`; DYLD log проверен на
отсутствие libpython, Python.framework и libtorch_python. Соседние `torch` и
`sputnik-lang` не изменены. Полные локальные логи: `build/logs/`.

Исходные checkout: Torch `5c27be1`, Sputnik `ddb9061` (оба без локальных diff).

## Преобразования в full native

Те же 10 секунд mono 48 kHz, один CPU-тред. Эти числа получены из
`bench/audio.s`, а не из C++ driver. Единица времени — миллисекунды.

| Операция | Медиана, мс |
|---|---:|
| WAV open + decode через Sputnik | 0.208 |
| WAV повторный decoder | 0.157 |
| Resample 48→16 kHz, functional | 4.577 |
| Resample 48→16 kHz, cached | 4.483 |
| Spectrogram, FFT400 / hop160 | 3.903 |
| MelSpectrogram, 80 mel | 5.012 |
| MFCC, 40 coefficients, FFT400 / hop200 | 4.532 |
| Цепочка подготовленных модулей | 6.714 |
| FeaturePlan, mono + 48→16 kHz + mel + dB | 6.670 |

На коротком **10ms** клипе functional resample: 0.0549 мс, cached: 0.0217 мс,
или примерно 2.53× быстрее. На длинном клипе доминирует свёртка, поэтому выигрыш
кэширования меньше. Разница checksum functional/cached обусловлена контрактом
upstream: functional строит float32-ядро, transform по умолчанию вычисляет
ядро в double и сохраняет float32. Отдельно проверена численная погрешность.

У pipeline_modules и FeaturePlan checksum совпадает (122917856). Разница
времени около 0.7% недостаточна для заявления ускорения от execution_batch;
практический выигрыш FeaturePlan здесь — переиспользование, явный device/dtype
и проверка sample rate. План ещё не является fused mel/STFT kernel.

## Обязательное сравнение с Python

[Итоговый прогон Python / VM / native](python-benchmark-results.md) после
[устранения накладных расходов](optimization-2026-12-02.md) содержит 180 сценариев
на 1 и 4 CPU-тредах, numerical gates, отдельные ratios и ограничения результатов.
Все режимы используют один wheel LibTorch. Отдельный чередующийся A/B проверяет
эффект правок на 37 сценариях. Предыдущие односторонние Homebrew-числа и baseline
1 декабря остаются историческими.
