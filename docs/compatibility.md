# Совместимость и границы

Версия порта 0.1.0, development. Реализованы ядро обработки аудио и первый набор моделей;
полная экосистема моделей, datasets и pipelines ещё не перенесена. Python не нужен для сборки,
выполнения и тестов. Используется тот же Tensor, autograd и LibTorch, что в
соседнем пакете `torch`; преобразования сохраняют граф градиентов.

## Зафиксированная семантика

Целевой DSP API — torchaudio 2.11.1 без legacy. `load` следует контракту torchaudio
>=2.9: возвращает `(Tensor float32, sample_rate)`, по умолчанию `[channels, time]`;
`normalize`, `format`, `buffer_size`, `backend` принимаются для совместимости и
не влияют на результат. `normalize` никогда не нормализует громкость.
`frame_offset` и `num_frames` измеряются в **кадрах**, а не отдельных отсчётах
каналов. `num_frames=-1` читает остаток; запрос за концом возвращает пустой
Tensor. `channels_first=false` возвращает `[time, channels]`.

`info` и `AudioMetaData` сохранены как полезное расширение прежнего API.
`save` для поддержанного WAV-выхода следует >=2.9: принимает 1D/2D float32,
игнорирует `format`, `encoding`, `bits_per_sample`, `buffer_size`, `backend`;
формат определяется расширением пути. WAV записывается как PCM16.
Предупреждения об игнорируемых параметрах пока не эмитируются.
`load_with_torchcodec` и `save_with_torchcodec` — алиасы этих контрактов,
сами Python/TorchCodec не загружаются. Сжатая запись пока отсутствует.

`torchaudio.legacy.load/save` сохраняют поддержанное WAV-поведение 2.8:
`normalize=false` возвращает integer PCM, `encoding` и `bits_per_sample`
управляют записью. `save_pcm` и `Audio.save` предоставляют тот же явный
контроль разрядности в API Sputnik.

Файлоподобные Python-объекты, сетевые URL и `Bytes` как источник не реализованы;
источник — локальный путь. Ошибки native I/O передаются через native fault Torch.

| Область | Реализовано |
|---|---|
| I/O | load, save WAV, info; legacy.load/save; Decoder с seek/read и закрытием |
| WAV | RIFF little-endian PCM unsigned8, signed16/24/32, float32/64; extensible с полным valid-bit depth |
| Сжатое аудио macOS | CoreAudio: форматы, установленные в системе; AAC/M4A и FLAC проверяются тестом |
| Другие ОС | нативный PCM WAV; сжатые форматы требуют будущего FFmpeg-провайдера |
| STFT | Spectrogram, InverseSpectrogram, соответствующие functional; complex или power, batch dimensions, window/frame_length normalization |
| Изменение частоты | Resample / functional.resample, bandlimited sinc, Hann/Kaiser, ceil длины |
| Признаки | MelScale, MelSpectrogram, MFCC, AmplitudeToDB, ComputeDeltas, spectral_centroid |
| Companding | MuLawEncoding, MuLawDecoding |
| Сигнал | Preemphasis, Vol, gain, add_noise |
| Строительные функции | hann_window, hamming_window, melscale_fbanks, linear_fbanks, create_dct |
| Дополнительный DSP | convolve/fftconvolve, phase_vocoder/TimeStretch, GriffinLim, CMN, LFCC/inverse mel, Fade, masking/SpecAugment, Speed/SpeedPerturbation |
| Фильтры и эффекты | lfilter/filtfilt/biquad, семейство SoX-compatible biquad формул, deemphasis, dither/dcshift/overdrive/phaser/flanger |
| Анализ | pitch/pitch_shift, loudness, VAD, Frechet distance |
| Распознавание | RNNT loss, forced_align, merge_tokens/TokenSpan, edit_distance |
| Несколько микрофонов | PSD/RTF/MVDR functions и transforms, включая online buffers |
| Kaldi | spectrogram/fbank/mfcc, mel conversion, VTLN и get_mel_banks |

Не экспортируются заглушки для отсутствующих функций. Все 60 имён functional,
36 transforms и 10 публичных функций Kaldi представлены. 229 внешних DSP случаев и 24 дополнительных RNNT случая
проверяют значения, dtype/shape, градиенты выбранных операций, RNG, изменение
входов и три последовательных шага online MVDR. Это не заявление полной
совместимости каждой комбинации параметров. PitchShift пока не воспроизводит
lazy kernel cache upstream. Перенесены DeepSpeech, Wav2Letter, Conformer, ConvTasNet и WaveRNN;
[проверки и ограничения](models-port-2026-12-02.md). Остальные ASR/TTS-модели,
pipelines, datasets и вложенный decoder API ещё не перенесены. Удалённая подсистема `sox_effects` не входит в
целевой API; текущие одноимённые DSP-функции входят.

## Tensor и Module

[Согласование аргументов, state dict, placement и WaveRNN](consistency-2026-12-02.md)
описано отдельно. Конструкторы transforms принимают позиционные и именованные
аргументы, включая callable window_fn. State dict использует detached writable
aliases; `snapshot_state_dict` даёт независимую защищённую копию. `to!(dtype:)`
сохраняет устройство. Не все functional/forward keyword overloads уже унифицированы.


Преобразования принимают `[..., time]`; mel/STFT возвращают
`[..., frequency, frames]`. Окно periodic Hann, FFT 400, hop равен половине окна;
MFCC по умолчанию использует dB с top_db=80, а не натуральный логарифм.
`normalized=true` — нормализация энергией окна, а не размером FFT.
Mel поддерживает `htk` и `slaney`, нормировку `null`/`slaney`.
`AmplitudeToDB(top_db:)` объединяет каналы при вычислении порога и разделяет
элементы batch так же, как upstream.

Классы преобразований наследуют `torch.nn.Module`, имеют buffers/state_dict,
составляются с другими модулями. Унаследованная мутация явно называется `to!`
в стиле Sputnik: `transform.to!(device: "cpu", dtype: "float64")`.
Перенос и преобразование dtype не происходят скрыто на каждом forward.
Float64-вход требует float64-окна/фильтров. Конструктор `Resample(dtype: null)`
строит ядро в double и сохраняет float32; `functional.resample` использует dtype
входа. Это существенное отличие transform от functional в upstream.

CPU проверяется в VM и `--require-full-native`. CUDA/ROCm/MPS не считаются
проверенными на основании доступности LibTorch: FFT и complex зависят от
поддержки конкретного устройства. Автоматический fallback на CPU не включается.

Для stateful online MVDR используется `call!`, как у других модулей Sputnik
с изменяемыми buffers. Kaldi использует отдельный framing с отражением края,
оконные функции, energy floor, VTLN и lifter; это не алиасы обычных transforms.
Для него не нужны Kaldi и Python. Сверка ведётся со статическими reference
fixtures; Python-генератор в `bench/` остаётся внешним средством аудита.

MP3 seek сохраняет sample-index контракт: CoreAudio packet seek заменяется
декодированием/пропуском префикса с ограниченной памятью. Цена — O(offset),
а не обещание постоянного времени. При отсутствии CoreAudio packet table
учитывается gapless delay/padding из Xing/Info LAME/Lavf/Lavc header.
CoreAudio может выдавать MP3 с точностью integer PCM16 и отличаться от float
FFmpeg; для AAC также есть различия декодеров. Сравнительный benchmark
показывает ошибки и не публикует speed ratio для несовпадающих выходов.

## Источники контракта

- https://docs.pytorch.org/audio/stable/generated/torchaudio.load.html
- https://docs.pytorch.org/audio/2.8/generated/torchaudio.save.html
- https://docs.pytorch.org/audio/stable/tutorials/audio_resampling_tutorial.html
- https://github.com/pytorch/audio/blob/v2.11.1/src/torchaudio/functional/functional.py
- https://github.com/pytorch/audio/blob/v2.11.1/src/torchaudio/transforms/_transforms.py
- https://github.com/pytorch/audio/blob/v2.11.1/src/torchaudio/compliance/kaldi.py

## Датасеты

Все 22 публичных класса TorchAudio 2.11.1 перенесены. Проверенные конфигурации,
поля, resources API, поддержка SPHERE и ограничения загрузки описаны в
[datasets](datasets.md). Wav2Vec2/HuBERT/WavLM и связанные bundles исключены
из целевого плана; датасеты этих корпусов остаются доступны независимо от
наличия соответствующей модели.
