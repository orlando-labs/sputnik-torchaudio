# Согласование с Python TorchAudio 2.11.1

Этот этап добавляет WaveRNN и исправляет поведение существующего API.
Целевой контракт — установленный TorchAudio 2.11.1/PyTorch 2.15.0; Python остаётся
необязательным внешним oracle/benchmark инструментом. Сборка и Sputnik tests
читают статические JSON и не запускают Python.

## WaveRNN и компоненты

Добавлены `models.WaveRNN` и публичные компоненты модуля `models.wavernn`:
`ResBlock`, `MelResNet`, `Stretch2d`, `UpsampleNetwork`. Сохранены forward,
autograd, BatchNorm buffers, имена parameters и seeded `infer(specgram, lengths)`.
GRU исполняется fused ядром LibTorch, как в Python. Модель, upsampling,
остаточные связи, autoregressive loop и управление длинами остаются на Sputnik.

26 CPU fixtures проверяют float32/64, training/eval, все элементы выходов и
input gradients, выборки gradients каждого parameter, начальные веса, расход
глобального RNG и buffers. `infer` проверяет samples и состояние RNG точно,
включая отсутствие lengths, неполные длины, n_classes=6 и training BatchNorm.
Отдельно проверены пустой Stretch2d и особый kernel_size=1 у UpsampleNetwork:
upstream срез `[0:-0]` возвращает пустой основной output, что сохранено.

MPS differential охватывает float32 forward/backward и training buffers.
Случаи с multinomial sampling не сравниваются с CPU RNG stream. Полная матрица
возможных конфигураций, GPU sampling, CUDA и ROCm здесь не заявлены.

## Аргументы и callable window_fn

Конструкторы существующих моделей и transforms принимают позиционные,
именованные и смешанные аргументы по порядку Python. Неизвестные/повторные
имена и отсутствующие обязательные параметры отклоняются. `Resample.dtype`
остаётся keyword-only. Общий binder вызывается на этапе конструктора;
DSP forward сохраняет прямой вызов.

Сигнатуры 36 transforms сверены с Python. Для каждой создаются экземпляры
с позиционными и именованными параметрами и сравниваются все state buffers.
Callable `window_fn` передаётся как значение до явного вызова с размером окна;
проверка `null` больше не запускает функцию. `MelSpectrogram.onesided`
принимается и игнорируется, как в текущем upstream. Предупреждения об
игнорируемых/deprecated параметрах пока не эмитируются. Явный `window_fn: null`
пока сохраняет прежний смысл Hann по умолчанию; это отличается от явного
`None` в Python и остаётся пунктом дальнейшего согласования.

Это совместимость поведения вызовов, а не Python `inspect.signature`:
Sputnik introspection видит rest/keyword wrapper. Не все functional overloads
и forward keyword combinations уже получили такой binder.

## Перенос устройства и состояние

`to!(dtype: …)` сохраняет устройство каждого Tensor; раньше default `cpu`
неожиданно перемещал модель или transform с MPS. Общий путь переносит параметры
и buffers, сохраняет parameter leaves и integer dtype счётчиков BatchNorm.
Проверены вложенные buffers MFCC и перенос dtype без смены MPS.

`state_dict` возвращает detached writable aliases, как Python. `keep_vars: true`
сохраняет исходные Tensor objects. Для независимого защищённого снимка доступен
явный Sputnik API `snapshot_state_dict`: он копирует storage и защищает копии.

`load_state_dict!` копирует значения с приведением dtype/device и возвращает
объект с `missing_keys`/`unexpected_keys` и индексами `[0]`/`[1]`. `strict: false`
позволяет несовпадающие имена, но не несовместимые shapes или не-Tensor значения.
При ошибке успешно загруженные параметры остаются изменёнными, как upstream.
Восстановлены имена `Spectrogram.window` у LFCC и
`MelSpectrogram.spectrogram.window`/`MelSpectrogram.mel_scale.fb` у MFCC.
Порядок GRU/RNN parameters приведён к Python.

Восемь отдельных Python fixture проверяют полную/частичную загрузку, cast,
strict errors и их побочные изменения, shape/type errors, старые checkpoints
BatchNorm и scalar buffers из одноэлементного Tensor. Формат state — Map без
Python `_metadata`. Hooks, `assign=True`, lazy/meta tensors и Python pickle
checkpoint files пока не реализованы. Классы исключений используют Sputnik
иерархию: ошибки загрузки агрегируются в ValueError, а не Python RuntimeError;
тексты исключений не обещаны побайтно одинаковыми.

## Проверки и измерения

VM и full native прошли весь CPU/MPS suite: 229 DSP, 24 RNNT, 14 прежних
модельных конфигураций, 26 WaveRNN, восемь state cases и 36 конструкторов на CPU;
на MPS — прежний DSP differential, 12 прежних моделей, 11 WaveRNN и четыре
state cases. Native bytecode fallback — ноль. [Логи и provenance](../build/consistency-2026-12-02/provenance.json).
[Полный Python/VM/native benchmark](python-benchmark-results.md) завершён: 256 сценариев,
1/4 потока, три процесса и семь повторов. Все DSP/lossless проверки пройдены;
AAC/MP3 расхождения backend явно помечены без speed ratios. Скоростная матрица расширена четырьмя сценариями
WaveRNN: forward и infer на 16/128 спектральных кадрах, GRU hidden size 16.
Все другие модели пока не включены в скоростную матрицу.

Оставшиеся модели, datasets, pipelines, decoder API и современный I/O ещё
нужно переносить; наличие этого отчёта не означает завершённый порт всей библиотеки.

Бенчмарк фиксирует и оставшееся отставание: WaveRNN infer примерно 2.9× времени
Python в VM и 1.6× в native на одном потоке; forward длинного случая около
1.06× и 1.01×. Конструктор Resample тоже остаётся медленнее в VM. Семантическое
согласование не заявлено завершённой оптимизацией всех горячих путей.
