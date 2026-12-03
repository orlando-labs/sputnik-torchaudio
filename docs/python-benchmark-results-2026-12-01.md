# Python / VM / native: 1 декабря 2026

Чистый полный прогон: **180 сценариев**, CPU **1 и 4 треда**, три независимых
процесса на каждый режим и число тредов, три прогрева, семь повторов.
Python 3.14.6, PyTorch 2.15.0, TorchAudio 2.11.1, TorchCodec 0.17.0.
Во всех режимах фактически загружен один LibTorch CPU binary (проверен SHA256).

[Полная методика](../bench/README.md).
[Отчёт со всеми строками](../build/comparison-clean-2026-12-01/report.md).
[Raw results, настройки, provenance и численные ошибки](../build/comparison-clean-2026-12-01/results.json).
[Зафиксированное Python-окружение](../build/comparison-clean-2026-12-01/requirements-resolved.txt).

## Один CPU-тред

Медианы в миллисекундах; speed ratio <1 означает меньшее время Sputnik.

| Сценарий | Python | VM | Native | VM/Python | Native/Python |
|---|---:|---:|---:|---:|---:|
| STFT, 10 мс | 0.0154 | 0.0369 | 0.0143 | 2.40 | 0.93 |
| STFT, 10 с | 1.8100 | 1.8475 | 1.8209 | 1.02 | 1.01 |
| Resample cached, 10 мс | 0.0185 | 0.0507 | 0.0204 | 2.74 | 1.10 |
| Resample cached, 10 с | 4.5055 | 4.5338 | 4.5095 | 1.01 | 1.00 |
| MFCC, 1 с stereo | 0.5060 | 0.6001 | 0.5306 | 1.19 | 1.05 |
| FeaturePlan, 1 с stereo | 0.5529 | 0.6777 | 0.5705 | 1.23 | 1.03 |
| WAV PCM16 load, 1 с stereo | 7.4368 | 0.0694 | 0.0778 | 0.01 | 0.01 |
| FLAC load, 1 с stereo | 0.9475 | 0.8730 | 0.8633 | 0.92 | 0.91 |

## Четыре CPU-треда

| Сценарий | Python, мс | VM, мс | Native, мс |
|---|---:|---:|---:|
| STFT, 10 с | 1.0433 | 1.0700 | 1.0436 |
| Resample cached, 10 с | 1.6822 | 1.7508 | 1.6568 |
| FeaturePlan, 1 с stereo | 0.3390 | 0.4589 | 0.3432 |

## Что проверено и что следует из результатов

- DSP и lossless I/O прошли полную поэлементную проверку в VM и native,
  включая complex STFT и backward. Native coverage полное, bytecode fallback отсутствует.
- У 10 AAC/MP3 сценариев на каждом thread profile остаются различия CoreAudio/FFmpeg.
  Их времена сохранены, но коэффициенты ускорения подавлены. Это 20 lane/case пар
  на profile; флаг all_outputs_equivalent=false сохранён в JSON.
- На длинных DSP-задачах native и Python близки: доминирует общий LibTorch.
  VM заметно проигрывает на коротких клипах: приоритет оптимизации — dispatch/обвязка.
- Преимущество WAV I/O относится к целым реализациям: прямой PCM reader против
  стандартного torchaudio.load через TorchCodec/FFmpeg. Это не измерение чистого языка.
- CV >10% обнаружен у 6 из 180 строк на одном треде и у 38 строк на четырёх.
  Для них тонкие различия скорости не считаются установленными; все process values
  и CV находятся в полном отчёте. Корпус синтетический; GPU и disk-cold I/O не измерялись.

Сопоставление дополнительно выявило и исправило порядок операций mel/DCT, grouped
convolution deltas, MP3 gapless trim для mono Xing/Info и packet-granular seek.
Регрессионные проверки: VM suite, PCM/AAC/FLAC/MP3 native I/O и 6 integrity-тестов runner.
AAC perceptual-noise synthesis не является PCM-bit-exact после seek даже внутри одного backend;
у C++ tone-fixture теста для AAC отдельный max-error допуск 0.005, а benchmark допуски
не расширялись и несовпадающие результаты остаются явно отмеченными.

Предварительный прогон comparison-full-2026-12-01 помечен INVALIDATED: один процесс
пересёкся с диагностической компиляцией. Выводы выше используют только comparison-clean.
