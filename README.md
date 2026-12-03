# torchaudio для Sputnik

Ядро torchaudio поверх Sputnik Torch/LibTorch: быстрое декодирование в Tensor,
дифференцируемые преобразования и два интерфейса — совместимый с Python и
отдельный API Sputnik, хранящий sample rate вместе с сигналом.

**0.1.0.** [Покрытие и точная семантика](docs/compatibility.md).
[Обоснование API Sputnik и следующие этапы](docs/api-design.md).
[Обязательный бенчмарк Python / VM / full native](bench/README.md).
[Результаты полного сравнительного прогона](docs/python-benchmark-results.md).
[Актуальные причины и оптимизации](docs/kernel-optimization-2026-12-02.md).
[Повторный benchmark MFCC и дешёвых операций](docs/vm-completion-2026-12-02.md).
[Карта покрытия актуального API 2.11.1](docs/api-coverage.md).
[Расширенный DSP, Kaldi и найденные ошибки](docs/dsp-port-2026-12-02.md).
[DeepSpeech, Wav2Letter, Conformer и ConvTasNet](docs/models-port-2026-12-02.md).
[WaveRNN и согласование поведения с Python](docs/consistency-2026-12-02.md).
Пакет не вызывает Python и не запускает внешние декодеры. На macOS сжатое аудио
декодируется через CoreAudio; PCM WAV имеет собственный прямой путь. На других
ОС этот вариант поддерживает PCM WAV и NIST SPHERE PCM16.

## Установка из реестра

Готовый пакет: macOS 26+ на Apple Silicon, Sputnik 1.1.3+.
Он использует точные зависимости `slowpilot/torch@0.1.10` и `csv@0.1.0`.
Пакет Torch включает проверенный LibTorch 2.15.0 и требует разрешения на
native-пакеты размером больше 64 МБ.

```sh
sputnik pkg install torchaudio --version 0.1.0 --allow-native --allow-native-large
```

```yaml
requires:
  sputnik: ">=1.1.3 <2.0.0"
dependencies:
  torchaudio: "0.1.0"
  slowpilot/torch: "0.1.10"
  csv: "0.1.0"
```

В Notebook установите `torchaudio` версии `0.1.0` через панель зависимостей
Sputnik и разрешите native-код для листа. Книга
`examples/Datasets.sputnikbook` загружает YESNO в собственные `resources`.
В публичном репозитории книга не содержит путей к машине разработчика.

`tools/test-installed tests/all.s vm` и `tools/test-installed tests/all.s native`
проверяют установленные пакеты. Они не подставляют исходники CSV или Torch
вместо зависимостей; пакетные источники берутся из `SPUTNIK_PKG_HOME`.

## Сборка из checkout

Нужны соседние `torch`, `csv` и `sputnik-lang`, C++20, CMake/Ninja, LibArchive, OpenSSL 3 и LibTorch,
поддержанный пакетом Torch. Проверенный host и результаты будут записаны в
[отчёте производительности](docs/performance.md).

```sh
./tools/test
./tools/bench
```

Перед заявлениями об ускорении требуется полный сравнительный прогон:
`./tools/compare --output build/comparison-full`. Он проверяет одинаковый
LibTorch binary, численные результаты и сохраняет отдельные VM/Python и
native/Python ratios. Python требуется только этому внешнему benchmark runner.

Пути задаются `SPUTNIK_ROOT`, `TORCH_ROOT`, `LIBTORCH_PREFIX`.
`tools/build entry.s --run-vm` запускает VM; без флага создаёт полностью
нативный executable в `build/bin/`. Все вызовы Sputnik build выполняются
последовательно. Сборка не меняет соседние репозитории и не публикует пакет.

## Совместимый API

```sputnik
from torchaudio import load
from torchaudio.transforms import Resample, MelSpectrogram

(waveform, sample_rate) = load("speech.m4a")
resampler = Resample(orig_freq: sample_rate, new_freq: 16000)
mel = MelSpectrogram(sample_rate: 16000, n_mels: 80)
features = mel(resampler(waveform))
```

`load` следует torchaudio >=2.9 и всегда возвращает float32. `save` принимает
1D/2D float32 и записывает PCM16 WAV; legacy-настройки разрядности игнорируются.
Для прежней семантики используйте `torchaudio.legacy.load/save`; для явной
записи PCM — `save_pcm` или `Audio.save`.
`Spectrogram`, `InverseSpectrogram`, `Resample`, `MelScale`, `MelSpectrogram`,
`MFCC`, `AmplitudeToDB`, `ComputeDeltas`, `Preemphasis`, `Vol` и μ-law доступны
в `torchaudio.transforms` вместе с GriffinLim, masking, LFCC, MVDR и остальными
36 текущими transforms. Все 60 публичных functional имён представлены;
`torchaudio.compliance.kaldi` содержит отдельные Kaldi spectrum/fbank/MFCC.
Проверенные случаи и оставшиеся ограничения указаны в карте покрытия.

## Альтернативный API Sputnik

```sputnik
from torchaudio import read, stream, FeaturePlan

audio = read("speech.m4a", offset: 16000, frames: 48000)
mono16k = audio.mono.resampled(16000)
print mono16k.duration

plan = FeaturePlan(source_rate: audio.sample_rate, sample_rate: 16000,
  n_fft: 400, hop_length: 160, n_mels: 80)
features = plan(audio)

stream("long-recording.flac", frames: 65536) |chunk|:
  print chunk.frames
```

`Audio` связывает Tensor с частотой, предоставляет `mono`, `resampled`,
`gained`, `slice`, `to`, `through`, `save`. Операции возвращают новые значения;
`slice` — view с обычной alias-семантикой Torch, `samples` — обычный Tensor,
поэтому это не обещание глубокой неизменяемости.

`FeaturePlan` проверяет исходную частоту, кэширует окна, mel-фильтры и sinc-ядро,
переносит buffers один раз и пропускает ненужные transfer. CPU-граф выполняется
inline; на accelerator передача и вычисления объединены через `execution_batch`.
Это сокращает повторную подготовку и переходы между FFI workers. Для batch
обработки обычные transforms принимают дополнительные ведущие измерения.

`stream` закрывает decoder при завершении, `break` и исключении; память
ограничена размером блока плюс выходом декодера. Блоки независимы по памяти.
Независимый вызов resample/STFT на каждом блоке **не равен** непрерывному
преобразованию: для него потребуются перенос filter history/overlap и
согласование границ. Этот контракт пока не предлагается.

Для повторных диапазонов одного файла используйте `Decoder` с `seek!` и
`read!`, затем `close!` в `ensure`. Расширенный `read!(normalize: false)`
сохраняет integer PCM8/16/24/32 как uint8/int16/int32. PCM24 упаковывается
в старшие 24 бита int32, как в традиционном torchaudio.

## Датасеты в книге

Все 22 класса `torchaudio.datasets` доступны с Python-параметрами и ленивым
чтением аудио. Для sputnikbook: `resources().fetch!("YESNO")` сохраняет набор
в `resources/datasets` текущей книги; `open` переоткрывает его, `import!`
копирует локальный корпус. [Примеры, подготовка книги и границы](docs/datasets.md).

Не перенесённые семейства Wav2Vec2, HuBERT, WavLM и связанные bundles
исключены из обязательного плана. Уже реализованные модели сохранены.

CSV/TSV-метаданные датасетов читает отдельный пакет [csv](../csv/README.md):
потоковое чтение, кодировки, quoting и независимая VM/full-native проверка.
