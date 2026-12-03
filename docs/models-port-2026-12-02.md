# Первый блок моделей TorchAudio 2.11.1

Это отчёт первого блока моделей. [Позднейшее согласование state dict, placement,
конструкторов и WaveRNN](consistency-2026-12-02.md) описывает текущее поведение.

Реализованы `DeepSpeech`, `Wav2Letter`, `Conformer`, `ConvTasNet` и
`conv_tasnet_base`. Композиция моделей написана на Sputnik. C++ содержит
тонкие ATen helpers для placement, глобального RNG, dropout и SDPA.
Первые четыре класса проверяются по статическому внешнему Python-эталону;
`conv_tasnet_base` задаёт upstream defaults той же реализации ConvTasNet.
Полный default-size factory пока не имеет отдельной поэлементной fixture.

## Проверки

`tests/fixtures/model-current.json` содержит 14 конфигураций с версиями и hashes
исходников Python TorchAudio. Генератор `bench/model_oracle.py` необязателен;
пакет, сборка и Sputnik tests Python не запускают.

- DeepSpeech: inference и training с dropout; parameter names, двунаправленная
  RNN и суммирование направлений.
- Wav2Letter: waveform, power spectrum и MFCC inputs.
- Conformer: BatchNorm/GroupNorm, оба положения convolution module,
  CPU training с dropout и training BatchNorm без dropout.
- ConvTasNet: нечётные/чётные encoder kernels, выровненные/невыровненные
  длины, sigmoid/relu masks.
- Все элементы выходов, градиенты входов под неравномерным probe, выборки
  градиентов каждого parameter, начальные weights и расход глобального RNG.
- BatchNorm buffers, lengths identity, state loading и перенос на CPU float64
  с сохранением parameter leaves. Float64 forward проверен у DeepSpeech;
  это не полная float64-матрица всех моделей.

CPU допускает 2e-6 + 2e-5 × abs(reference), MPS differential —
2e-5 + 2e-4 × abs(reference); проверяется каждый сохранённый элемент.
Граничный тест hardtanh требует точного совпадения. MPS выполняется с
`PYTORCH_ENABLE_MPS_FALLBACK=0`. GPU dropout streams не сравниваются с CPU:
из MPS differential исключены только два training случая с ненулевым dropout;
training BatchNorm без dropout включён.

VM и full native прошли 14 CPU и 12 MPS конфигураций, а также 229 DSP и 24 RNNT
проверки. Native bytecode fallback — ноль. [Логи и hashes](../build/models-port-2026-12-02/provenance.json). Полный DSP benchmark зафиксирован отдельно,
перед добавлением моделей; он не измеряет скорость этих моделей.

## Исправления семантики

Attention должен возвращать contiguous `[time, batch, dimension]`, как upstream
MHA. Транспонированный view даёт те же inference values, но меняет физический
порядок seeded dropout masks. Этот случай обнаружен training fixture и исправлен
без расширения допуска.

DeepSpeech использует hardtanh, а не clamp: CPU gradient точно в верхней
границе должен быть нулём. В проверенном PyTorch 2.15 MPS этот gradient равен
единице; независимый Python MPS oracle фиксирует именно поведение устройства.
Порт использует тот же ATen kernel. Combined MPS → CPU/float64 transfer в этом
wheel выдаёт `Undefined type Double` и в Python. Для placement-проверки модель,
state и вход сначала переводятся на CPU, затем меняется dtype.

## Использование

```sputnik
from torchaudio.models import DeepSpeech, Conformer, ConvTasNet

model = DeepSpeech(80, n_hidden: 256, n_class: 32).eval!
log_probabilities = model(features)

model.train!
training_output = model.call!(features)
model.to!(device: "mps")
state = model.state_dict
model.load_state_dict!(state)
```

Сохраняется контракт существующего Sputnik `torch.Module`: `eval!`, `train!`,
`call!` для изменения buffers/RNG, `to!`, `load_state_dict!`. Это не реализация
всего Python `torch.nn.Module`: hooks, произвольная Python introspection и
Python checkpoint file formats здесь не заявлены. Parameters/buffers names
и shapes проверяются, но все ошибки, нулевые feature sizes, overloads и
сочетания устройств ещё не исчерпаны. CUDA/ROCm не проверены.

WaveRNN и другие модели остаются следующими семействами. Заготовки в build
не являются публичным API. Datasets, pipelines и decoder API ещё не перенесены.

## Воспроизведение

На проверенном provider из Python wheel (пути LIBTORCH_* см. benchmark report):

```sh
./tools/build tests/current.s --prepare-vm
../sputnik-lang/build/sputnik run build/torchaudio.current_tests.build.json --grant ffi --grant fs.read --grant fs.write -- --device cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 ../sputnik-lang/build/sputnik run build/torchaudio.current_tests.build.json --grant ffi --grant fs.read --grant fs.write -- --device mps
./tools/build tests/current.s
PATH=/nonexistent ./build/bin/torchaudio.current_tests --device cpu
PYTORCH_ENABLE_MPS_FALLBACK=0 PATH=/nonexistent ./build/bin/torchaudio.current_tests --device mps
```

Сборки последовательны; MPS-команды требуют реального поддержанного GPU.
