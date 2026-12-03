# Два API

Совместимый слой сохраняет привычное разделение waveform/sample_rate и
`functional`/`transforms`. Его назначение — перенос существующего кода с
явной фиксацией версии I/O. Численные алгоритмы выражены тензорными операциями
Sputnik; C++ остаётся на границе LibTorch kernels, кодеков и владения storage.

Предлагаемый основной интерфейс Sputnik уже реализован отдельно:

```sputnik
from torchaudio import read, FeaturePlan

audio = read("voice.flac")
plan = FeaturePlan(source_rate: audio.sample_rate, sample_rate: 16000,
  n_fft: 400, hop_length: 160, n_mels: 80)
features = plan(audio)
```

`Audio` не позволяет потерять частоту при mono/trim/gain/resample. Частота
нового значения меняется вместе с Tensor, срез измеряется в кадрах, длительность
вычисляется из rate и frames. Все канальные оси имеют один порядок. Доступ к
`samples` остаётся обычным доступом к Tensor и его alias-семантике.

`FeaturePlan` представляет подготовленный набор преобразований. Он хранит
ровно один исходный sample rate, проверяет вход до вычислений и подготавливает
buffers/device/dtype в конструкторе. План не меняет статистику, RNG или buffers
на каждом вызове и может использоваться в обычном Torch Dataset/DataLoader.
Для разных исходных частот нужны разные планы; скрытого глобального кэша нет.

`Decoder` выделяет состояние контейнера и курсор в явный объект. `seek!`,
`read!`, `close!` помечают мутацию; обычные преобразования `Audio` возвращают
новое значение. `read` подходит для разовой загрузки, `Decoder` — для повторных
диапазонов, `stream` — для ограниченной памяти и детерминированного закрытия.
Один decoder предназначен для одного последовательного потребителя; несколько
потоков должны иметь собственные decoder/cursor.

Следующий этап этого API — отдельный stateful `StreamPlan`, который переносит
sinc history и STFT overlap между блоками, считает timestamps в целых кадрах и
выполняет flush только на конце потока. Называть независимый вызов `FeaturePlan`
на каждом блоке непрерывным stream transform было бы неверно: такой API
пока не реализован. Другие последующие этапы — FFmpeg backend на Linux,
bounded parallel decode и SpecAugment с явным Generator. IIR и актуальный DSP
уже представлены в совместимом слое; отдельный streaming-контракт ещё нужен.

Пакет сейчас запускается из checkout через `tools/build`. Registry manifests,
provider requirements, relocatable packaging и notebook installation ещё не
подготовлены; опубликованной установки `sputnik pkg install torchaudio` нет.
