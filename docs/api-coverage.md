# Покрытие актуального API TorchAudio 2.11.1

Целевой контракт — последняя стабильная версия 2.11.1, проверенная 2 декабря 2026:
[PyPI](https://pypi.org/project/torchaudio/2.11.1/), [stable docs](https://docs.pytorch.org/audio/stable/index.html).
Цель — текущий публичный API с согласованными исключениями. Legacy и удалённые upstream-подсистемы не входят в цель.
С 3 декабря 2026 семейства Wav2Vec2, HuBERT и WavLM и связанные ASR/FA bundles
исключены из обязательного плана по решению пользователя. Реализованные модели сохранены.
Приоритет — DSP, I/O и все 22 датасета с загрузкой в resources книги; [API датасетов](datasets.md).
Уже существующий `torchaudio.legacy` остаётся отдельным расширением и не расширяется.

В VM пройдены 229 DSP и 24 отдельных RNNT проверок значений и градиентов,
включая Kaldi и online MVDR. Модели, WaveRNN, state dict и 36 конструкторов имеют отдельные fixture. Проверка не исчерпывает все параметры, ошибки и устройства.

Ниже — inventory публичных экспортов установленного wheel 2.11.1. Наличие
имени в таблице не означает его реализацию. Статус «есть» для текущего ядра
сохраняет ограничения [compatibility](compatibility.md), включая I/O и устройства.
Список не заменяет проверку вложенных публичных модулей, сигнатур и поведения.

## functional — 60 экспортов

| Имя | Статус |
|---|---|
| `amplitude_to_DB` | Есть |
| `compute_deltas` | Есть |
| `create_dct` | Есть |
| `melscale_fbanks` | Есть |
| `linear_fbanks` | Есть |
| `DB_to_amplitude` | Есть |
| `loudness` | Есть; расширенный DSP suite |
| `detect_pitch_frequency` | Есть; расширенный DSP suite |
| `griffinlim` | Есть; расширенный DSP suite |
| `mask_along_axis` | Есть; расширенный DSP suite |
| `mask_along_axis_iid` | Есть; расширенный DSP suite |
| `mu_law_encoding` | Есть |
| `mu_law_decoding` | Есть |
| `phase_vocoder` | Есть; расширенный DSP suite |
| `sliding_window_cmn` | Есть; расширенный DSP suite |
| `spectrogram` | Есть |
| `inverse_spectrogram` | Есть |
| `spectral_centroid` | Есть |
| `allpass_biquad` | Есть; расширенный DSP suite |
| `band_biquad` | Есть; расширенный DSP suite |
| `bandpass_biquad` | Есть; расширенный DSP suite |
| `bandreject_biquad` | Есть; расширенный DSP suite |
| `bass_biquad` | Есть; расширенный DSP suite |
| `biquad` | Есть; расширенный DSP suite |
| `contrast` | Есть; расширенный DSP suite |
| `dither` | Есть; расширенный DSP suite |
| `dcshift` | Есть; расширенный DSP suite |
| `deemph_biquad` | Есть; расширенный DSP suite |
| `equalizer_biquad` | Есть; расширенный DSP suite |
| `filtfilt` | Есть; расширенный DSP suite |
| `flanger` | Есть; расширенный DSP suite |
| `forced_align` | Есть; расширенный DSP suite |
| `merge_tokens` | Есть; расширенный DSP suite |
| `TokenSpan` | Есть; расширенный DSP suite |
| `gain` | Есть |
| `highpass_biquad` | Есть; расширенный DSP suite |
| `lfilter` | Есть; расширенный DSP suite |
| `lowpass_biquad` | Есть; расширенный DSP suite |
| `overdrive` | Есть; расширенный DSP suite |
| `phaser` | Есть; расширенный DSP suite |
| `riaa_biquad` | Есть; расширенный DSP suite |
| `treble_biquad` | Есть; расширенный DSP suite |
| `vad` | Есть; расширенный DSP suite |
| `resample` | Есть |
| `edit_distance` | Есть; расширенный DSP suite |
| `pitch_shift` | Есть; расширенный DSP suite |
| `rnnt_loss` | Есть; расширенный DSP suite |
| `psd` | Есть; расширенный DSP suite |
| `mvdr_weights_souden` | Есть; расширенный DSP suite |
| `mvdr_weights_rtf` | Есть; расширенный DSP suite |
| `rtf_evd` | Есть; расширенный DSP suite |
| `rtf_power` | Есть; расширенный DSP suite |
| `apply_beamforming` | Есть; расширенный DSP suite |
| `fftconvolve` | Есть; расширенный DSP suite |
| `convolve` | Есть; расширенный DSP suite |
| `add_noise` | Есть |
| `speed` | Есть; расширенный DSP suite |
| `preemphasis` | Есть |
| `deemphasis` | Есть; расширенный DSP suite |
| `frechet_distance` | Есть; расширенный DSP suite |

## transforms — 36 экспортов

| Имя | Статус |
|---|---|
| `AddNoise` | Есть; расширенный DSP suite |
| `AmplitudeToDB` | Есть |
| `ComputeDeltas` | Есть |
| `Convolve` | Есть; расширенный DSP suite |
| `Deemphasis` | Есть; расширенный DSP suite |
| `Fade` | Есть; расширенный DSP suite |
| `FFTConvolve` | Есть; расширенный DSP suite |
| `FrequencyMasking` | Есть; расширенный DSP suite |
| `GriffinLim` | Есть; расширенный DSP suite |
| `InverseMelScale` | Есть; расширенный DSP suite |
| `InverseSpectrogram` | Есть |
| `LFCC` | Есть; расширенный DSP suite |
| `Loudness` | Есть; расширенный DSP suite |
| `MFCC` | Есть |
| `MVDR` | Есть; расширенный DSP suite |
| `MelScale` | Есть |
| `MelSpectrogram` | Есть |
| `MuLawDecoding` | Есть |
| `MuLawEncoding` | Есть |
| `PSD` | Есть; расширенный DSP suite |
| `PitchShift` | Есть; расширенный DSP suite |
| `Preemphasis` | Есть |
| `RNNTLoss` | Есть; расширенный DSP suite |
| `RTFMVDR` | Есть; расширенный DSP suite |
| `Resample` | Есть |
| `SlidingWindowCmn` | Есть; расширенный DSP suite |
| `SoudenMVDR` | Есть; расширенный DSP suite |
| `SpecAugment` | Есть; расширенный DSP suite |
| `SpectralCentroid` | Есть; расширенный DSP suite |
| `Spectrogram` | Есть |
| `Speed` | Есть; расширенный DSP suite |
| `SpeedPerturbation` | Есть; расширенный DSP suite |
| `TimeMasking` | Есть; расширенный DSP suite |
| `TimeStretch` | Есть; расширенный DSP suite |
| `Vad` | Есть; расширенный DSP suite |
| `Vol` | Есть |

## models — 42 экспортов

| Имя | Статус |
|---|---|
| `Wav2Letter` | Есть; см. [проверки моделей](models-port-2026-12-02.md) |
| `WaveRNN` | Есть; [проверки](consistency-2026-12-02.md) |
| `ConvTasNet` | Есть; см. [проверки моделей](models-port-2026-12-02.md) |
| `conv_tasnet_base` | Есть; см. [проверки моделей](models-port-2026-12-02.md) |
| `DeepSpeech` | Есть; см. [проверки моделей](models-port-2026-12-02.md) |
| `Wav2Vec2Model` | Исключено из целевого порта |
| `HuBERTPretrainModel` | Исключено из целевого порта |
| `wavlm_model` | Исключено из целевого порта |
| `wavlm_base` | Исключено из целевого порта |
| `wavlm_large` | Исключено из целевого порта |
| `wav2vec2_model` | Исключено из целевого порта |
| `wav2vec2_base` | Исключено из целевого порта |
| `wav2vec2_large` | Исключено из целевого порта |
| `wav2vec2_large_lv60k` | Исключено из целевого порта |
| `hubert_base` | Исключено из целевого порта |
| `hubert_large` | Исключено из целевого порта |
| `hubert_xlarge` | Исключено из целевого порта |
| `hubert_pretrain_model` | Исключено из целевого порта |
| `hubert_pretrain_base` | Исключено из целевого порта |
| `hubert_pretrain_large` | Исключено из целевого порта |
| `hubert_pretrain_xlarge` | Исключено из целевого порта |
| `wav2vec2_xlsr_300m` | Исключено из целевого порта |
| `wav2vec2_xlsr_1b` | Исключено из целевого порта |
| `wav2vec2_xlsr_2b` | Исключено из целевого порта |
| `Tacotron2` | Ожидает переноса |
| `Conformer` | Есть; см. [проверки моделей](models-port-2026-12-02.md) |
| `Emformer` | Ожидает переноса |
| `Hypothesis` | Ожидает переноса |
| `RNNT` | Ожидает переноса |
| `RNNTBeamSearch` | Ожидает переноса |
| `emformer_rnnt_base` | Ожидает переноса |
| `emformer_rnnt_model` | Ожидает переноса |
| `HDemucs` | Ожидает переноса |
| `hdemucs_low` | Ожидает переноса |
| `hdemucs_medium` | Ожидает переноса |
| `hdemucs_high` | Ожидает переноса |
| `squim_objective_base` | Ожидает переноса |
| `squim_objective_model` | Ожидает переноса |
| `squim_subjective_base` | Ожидает переноса |
| `squim_subjective_model` | Ожидает переноса |
| `SquimObjective` | Ожидает переноса |
| `SquimSubjective` | Ожидает переноса |

## datasets — 22 экспортов

| Имя | Статус |
|---|---|
| `COMMONVOICE` | Есть; Python 2.11.1 oracle, VM/full native |
| `LIBRISPEECH` | Есть; Python 2.11.1 oracle, VM/full native |
| `LibriSpeechBiasing` | Есть; Python 2.11.1 oracle, VM/full native |
| `LibriLightLimited` | Есть; Python 2.11.1 oracle, VM/full native |
| `SPEECHCOMMANDS` | Есть; Python 2.11.1 oracle, VM/full native |
| `VCTK_092` | Есть; Python 2.11.1 oracle, VM/full native |
| `DR_VCTK` | Есть; Python 2.11.1 oracle, VM/full native |
| `YESNO` | Есть; Python 2.11.1 oracle, VM/full native |
| `LJSPEECH` | Есть; Python 2.11.1 oracle, VM/full native |
| `GTZAN` | Есть; Python 2.11.1 oracle, VM/full native |
| `CMUARCTIC` | Есть; Python 2.11.1 oracle, VM/full native |
| `CMUDict` | Есть; Python 2.11.1 oracle, VM/full native |
| `LibriMix` | Есть; Python 2.11.1 oracle, VM/full native |
| `LIBRITTS` | Есть; Python 2.11.1 oracle, VM/full native |
| `TEDLIUM` | Есть; Python 2.11.1 oracle, VM/full native |
| `QUESST14` | Есть; Python 2.11.1 oracle, VM/full native |
| `MUSDB_HQ` | Есть; Python 2.11.1 oracle, VM/full native |
| `FluentSpeechCommands` | Есть; Python 2.11.1 oracle, VM/full native |
| `VoxCeleb1Identification` | Есть; Python 2.11.1 oracle, VM/full native |
| `VoxCeleb1Verification` | Есть; Python 2.11.1 oracle, VM/full native |
| `IEMOCAP` | Есть; Python 2.11.1 oracle, VM/full native |
| `Snips` | Есть; Python 2.11.1 oracle, VM/full native |

## pipelines — 48 экспортов

| Имя | Статус |
|---|---|
| `Wav2Vec2Bundle` | Исключено из целевого порта |
| `Wav2Vec2ASRBundle` | Исключено из целевого порта |
| `Wav2Vec2FABundle` | Исключено из целевого порта |
| `WAV2VEC2_BASE` | Исключено из целевого порта |
| `WAV2VEC2_LARGE` | Исключено из целевого порта |
| `WAV2VEC2_LARGE_LV60K` | Исключено из целевого порта |
| `WAV2VEC2_ASR_BASE_10M` | Исключено из целевого порта |
| `WAV2VEC2_ASR_BASE_100H` | Исключено из целевого порта |
| `WAV2VEC2_ASR_BASE_960H` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_10M` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_100H` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_960H` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_LV60K_10M` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_LV60K_100H` | Исключено из целевого порта |
| `WAV2VEC2_ASR_LARGE_LV60K_960H` | Исключено из целевого порта |
| `WAV2VEC2_XLSR53` | Исключено из целевого порта |
| `WAV2VEC2_XLSR_300M` | Исключено из целевого порта |
| `WAV2VEC2_XLSR_1B` | Исключено из целевого порта |
| `WAV2VEC2_XLSR_2B` | Исключено из целевого порта |
| `VOXPOPULI_ASR_BASE_10K_EN` | Исключено из целевого порта |
| `VOXPOPULI_ASR_BASE_10K_ES` | Исключено из целевого порта |
| `VOXPOPULI_ASR_BASE_10K_DE` | Исключено из целевого порта |
| `VOXPOPULI_ASR_BASE_10K_FR` | Исключено из целевого порта |
| `VOXPOPULI_ASR_BASE_10K_IT` | Исключено из целевого порта |
| `HUBERT_BASE` | Исключено из целевого порта |
| `HUBERT_LARGE` | Исключено из целевого порта |
| `HUBERT_XLARGE` | Исключено из целевого порта |
| `HUBERT_ASR_LARGE` | Исключено из целевого порта |
| `HUBERT_ASR_XLARGE` | Исключено из целевого порта |
| `MMS_FA` | Исключено из целевого порта |
| `WAVLM_BASE` | Исключено из целевого порта |
| `WAVLM_BASE_PLUS` | Исключено из целевого порта |
| `WAVLM_LARGE` | Исключено из целевого порта |
| `Tacotron2TTSBundle` | Ожидает переноса |
| `TACOTRON2_GRIFFINLIM_CHAR_LJSPEECH` | Ожидает переноса |
| `TACOTRON2_GRIFFINLIM_PHONE_LJSPEECH` | Ожидает переноса |
| `TACOTRON2_WAVERNN_CHAR_LJSPEECH` | Ожидает переноса |
| `TACOTRON2_WAVERNN_PHONE_LJSPEECH` | Ожидает переноса |
| `RNNTBundle` | Ожидает переноса |
| `EMFORMER_RNNT_BASE_LIBRISPEECH` | Ожидает переноса |
| `SourceSeparationBundle` | Ожидает переноса |
| `CONVTASNET_BASE_LIBRI2MIX` | Ожидает переноса |
| `HDEMUCS_HIGH_MUSDB_PLUS` | Ожидает переноса |
| `HDEMUCS_HIGH_MUSDB` | Ожидает переноса |
| `SQUIM_OBJECTIVE` | Ожидает переноса |
| `SQUIM_SUBJECTIVE` | Ожидает переноса |
| `SquimObjectiveBundle` | Ожидает переноса |
| `SquimSubjectiveBundle` | Ожидает переноса |

## compliance — 1 экспортов

| Имя | Статус |
|---|---|
| `kaldi` | 10/10 публичных функций; VM/full native, CPU/MPS проверены |

## utils — 1 экспортов

| Имя | Статус |
|---|---|
| `_download_asset` | Ожидает переноса |

## Следующие проверки покрытия

- Вложенные `models.decoder`, model components, pipeline bundle methods и Kaldi.
- Root I/O: сжатая запись, Bytes/file-like, URL, потоковые источники и FFmpeg provider.
- Stateful stream processing и явный Generator — дополнительные API Sputnik, отдельно от совместимости.
- Каждое новое семейство получает VM/full-native tests и внешнюю поэлементную сверку с текущим Python.
- Производительность новых kernels проверяется на коротких и длинных входах; Python не является зависимостью пакета.

В `models.wavernn` также реализованы четыре публичных компонента ResBlock,
MelResNet, Stretch2d и UpsampleNetwork. Конструкторы всех 36 transforms проверены
с позиционными и именованными аргументами и по state buffers. Это не исчерпывает
все ошибки и overloads; [границы совместимости](consistency-2026-12-02.md).
