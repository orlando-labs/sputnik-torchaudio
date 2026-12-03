# Обязательное сравнение с Python

Сравнительный benchmark — отдельный внешний инструмент; сборка пакета и
`tools/test` сохраняют независимость от Python.

Проверяются три реализации: **Python torchaudio, Sputnik VM, full native**.
Один CPU LibTorch binary используется во всех трёх: runner берёт provider из
эталонного Python wheel, проверяет фактически загруженный путь и SHA256.
Одинаковой строки версии для допуска недостаточно. Параметр ONNX namespace
официального wheel учитывается при сборке адаптера.

```sh
/opt/homebrew/bin/python3.14 -m venv build/python-benchmark
build/python-benchmark/bin/python -m pip install --only-binary=:all: -r bench/requirements.txt
build/python-benchmark/bin/python bench/compare.py --output build/comparison-full
```

По умолчанию: 255 рабочих сценариев и отдельный `harness_noop`, 1 и 4 CPU threads, 3 независимых процесса для
каждого режима и thread count, 3 прогрева и 7 замеров внутри процесса.
Порядок Python/VM/native циклически меняется. Между измерениями ничего не
компилируется; другие benchmarks и тесты не должны работать одновременно.
`--smoke` сокращает матрицу для разработки; такой запуск не заменяет полный.

На macOS нужен обычный пользовательский процесс с доступом к системным
аудиокодекам: sandbox может скрыть CoreAudio codec registry. Shared FFmpeg из
PyAV wheel подключается через локальные SONAME symlinks под output directory;
системные библиотеки и установленные wheels не изменяются.

## Покрытие

- PCM WAV16/24/float32, FLAC, AAC/M4A и MP3: open+decode, диапазон у конца,
  channels_last, повторное использование decoder.
- 10 мс, 1 с, 10 с; mono, stereo, batch 8×2; 16, 44.1, 48 kHz.
- Основные transforms и соответствующие functional controls,
  STFT complex/inverse/normalization, mel HTK/Slaney, MFCC dB/log.
- Sinc Hann/Kaiser, up/downsampling, cached и functional, float32/64.
- Отдельная подготовка окна, resample kernel, mel/linear banks и DCT.
- Forward и backward STFT, resample, mel.
- Составной pipeline, FeaturePlan и decode→mono→resample→mel→dB.
- Свёртки, lfilter/filtfilt/biquad, CMN, phase vocoder, Griffin–Lim,
  masking/SpecAugment, LFCC/inverse mel, PSD/MVDR и Kaldi spectrum/fbank/MFCC.
- RNNT, VAD, pitch, pitch shift и loudness на отдельных коротких/длинных входах.
- WaveRNN forward/infer: 16/128 спектральных кадров, upsample 4, GRU hidden 16,
  одинаковые параметры и входы. Измеряется также autoregressive Sputnik/Python loop;
  это небольшая модель для сравнения накладных расходов, не production vocoder.
- Pitch shift: 2 полутона, отдельные 8 kHz WAV 1/10 секунд. Первичный случай
  48 kHz сохранён как диагностика расхода многогигабайтного sinc-ядра,
  но не повторяется в основной матрице; это ограничение явно описано в отчёте.
- Эффекты dither/phaser/flanger/overdrive, forced alignment и дополнительные
  варианты проверены численно в `tests/fixtures/dsp-current.json`; текущая
  скоростная матрица ещё не покрывает каждый публичный метод и параметр.

`--dispatch prepared` выбирает операцию до таймера с обеих сторон.
`--dispatch routed` дополнительно измеряет selector benchmark harness.
Публичные Module.call/stateful checks сохраняются. No-op никогда не вычитается.

## Проверка результатов

Перед замерами все выходные тензоры сохраняются за пределами таймера в
little-endian float64 (complex — real/imag). Сравнивается каждый элемент,
а не только checksum: shape, dtype, finite values, абсолютная/относительная
погрешность. Integer companding codes требуют точного совпадения. Градиенты
сравниваются тем же способом. При провале speed ratios не публикуются.
Допуски хранятся в каждой строке config/results, все ошибки — в validation.

## Артефакты и границы интерпретации

`results.json` хранит настройки, исходные времена каждого повтора, setup,
first call, wall time и peak RSS процесса, версии, hashes исходников/корпуса/
библиотек, команды и результаты точной численной проверки. `report.md`
показывает отдельные VM/Python и native/Python ratios. `raw.json` обновляется
в процессе, включая неуспешный запуск; остаются полные логи и binary outputs.
`--skip-build` разрешён только при совпадении build stamp и native coverage.

DSP сравнивается на одинаковых библиотеках и данных. I/O — продуктовое
сравнение разных backend: Python TorchCodec/FFmpeg и Sputnik CoreAudio/PCM-WAV;
его разрыв нельзя приписывать только VM, языку или FFI. Для retained decoder
Python использует `AudioDecoder.get_all_samples()` + sample-index slice,
как `torchaudio.load`; time-range API TorchCodec имеет другую MP3 priming origin.

DSP, lossless и shape/dtype/finite checks обязательны: их провал останавливает
запуск. У AAC/MP3 CoreAudio и FFmpeg могут выдавать разные samples; такие пары
остаются в отчёте с полными численными ошибками, **без speed ratio**. Допуск
автоматически не расширяется. `--strict-backends` останавливает запуск и при
любом таком расхождении. Наличие таблицы времён не означает равенства всех
выходов; статус хранится в `checks` и `validation` каждого thread profile.

Чтение идёт из прогретого OS cache. `first_call` — первый вызов конкретного
case в процессе, после других cases; это не disk-cold тест. `setup_seconds`
включает полную подготовку workload (загрузку входа, buffers и подготовку
входного спектра, когда требуется), а не только конструктор transform.
Peak RSS относится ко всему процессу, а не отдельной операции. Проверка
артефактов и startup не входят в operation timers; wall time отражает полный
worker с вводом/выводом, импортами и завершением.

Дополнение для датасетов: после `tools/build tests/datasets.s` выполните
`build/bin/torchaudio.datasets_test --benchmark true`. VM использует тот же manifest
с `-- --benchmark true`; внешний Python oracle —
`bench/datasets_reference.py --benchmark`. В обоих режимах доступны
`--iterations` и `--repeats` (по умолчанию 300 и 7), пять прогревочных чтений.
Проверяйте `threads=1` и используйте один LibTorch/одни fixture во всех lanes.
Эти случаи измеряют создание индексов 28 конфигураций и чтение очень коротких
PCM fixtures; они дополняют полный DSP/codec benchmark и не заменяют его
длинные записи, реальные FLAC/AAC/MP3 и проверку численных выходов.

Результаты датасетов 3 декабря 2026: [таблица всех случаев](../docs/dataset-benchmark-2026-12-03.md).
Сырые повторы, snapshot и provenance: `build/dataset-comparison-2026-12-03/`.
