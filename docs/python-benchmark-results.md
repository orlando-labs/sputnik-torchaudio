# Python / VM / native: 2 декабря 2026

Полный актуальный прогон после согласования API: **255 рабочих сценариев и no-op**,
CPU **1 и 4 потока**, по три независимых процесса для каждого режима/profile,
три прогрева и семь повторов. Prepared dispatch выбирает benchmark selector
до таймера с обеих сторон; Module.call/stateful checks остаются внутри.
No-op не вычитается.

Python 3.14.6, PyTorch 2.15.0, TorchAudio 2.11.1, TorchCodec 0.17.0; Apple M4,
macOS arm64. LibTorch CPU и OpenMP проверены по SHA256 против Python.
Native требует полного покрытия без bytecode fallback. Все DSP/lossless и
shape/dtype/finite проверки пройдены в обоих profiles. На каждом profile
20 AAC/MP3 пар расходятся между CoreAudio и FFmpeg: численные ошибки сохранены,
скоростные ratios скрыты.

[Методика](../bench/README.md) ·
[Все 256 строк и CV](../build/comparison-consistency-prepared-2026-12-02/report.md) ·
[Данные, настройки, ошибки и hashes](../build/comparison-consistency-prepared-2026-12-02/results.json) ·
[Проверки и снимок исходников/бинарников](../build/consistency-2026-12-02/provenance.json) ·
[Environment](../build/comparison-consistency-prepared-2026-12-02/requirements-resolved.txt) ·
[Согласование с Python](consistency-2026-12-02.md).

В таблицах — микросекунды, медиана process medians. Меньшее время лучше.

## 1 CPU-поток(а)

| Сценарий | Python, мкс | VM, мкс | Native, мкс |
|---|---:|---:|---:|
| mfcc_short | 41.013 | 36.034 | 24.615 |
| mfcc_speech | 504.556 | 495.486 | 484.042 |
| gain_short | 1.086 | 1.883 | 0.555 |
| vol_short | 2.310 | 2.490 | 0.763 |
| preemphasis_short | 4.380 | 2.477 | 0.753 |
| mel_scale_short | 4.242 | 5.826 | 3.328 |
| setup_resample | 30.141 | 50.154 | 32.766 |
| extra_lfilter_speech | 458.000 | 456.208 | 443.375 |
| extra_kaldi_mfcc_speech | 560.542 | 735.125 | 600.084 |
| extra_rnnt_speech | 158.625 | 18.958 | 15.667 |
| extra_cmn_long | 14913.417 | 490.584 | 487.208 |
| extra_wavernn_forward_short | 586.958 | 868.375 | 611.667 |
| extra_wavernn_forward_speech | 4170.500 | 4428.375 | 4209.833 |
| extra_wavernn_infer_short | 4061.500 | 11924.500 | 6467.084 |
| extra_wavernn_infer_speech | 31923.625 | 91293.458 | 50564.084 |

У 3/256 сценариев CV хотя бы одного режима превышает 10%.

## 4 CPU-поток(а)

| Сценарий | Python, мкс | VM, мкс | Native, мкс |
|---|---:|---:|---:|
| mfcc_short | 55.787 | 48.120 | 35.977 |
| mfcc_speech | 410.042 | 384.722 | 407.167 |
| gain_short | 1.078 | 1.878 | 0.586 |
| vol_short | 2.305 | 2.469 | 0.797 |
| preemphasis_short | 4.404 | 2.469 | 0.779 |
| mel_scale_short | 4.232 | 5.810 | 3.068 |
| setup_resample | 30.536 | 49.750 | 32.836 |
| extra_lfilter_speech | 309.541 | 273.667 | 262.750 |
| extra_kaldi_mfcc_speech | 511.625 | 679.584 | 555.459 |
| extra_rnnt_speech | 161.208 | 18.875 | 14.542 |
| extra_cmn_long | 14907.708 | 491.958 | 488.125 |
| extra_wavernn_forward_short | 672.250 | 961.708 | 710.167 |
| extra_wavernn_forward_speech | 4220.750 | 4536.584 | 4322.291 |
| extra_wavernn_infer_short | 4133.334 | 11973.416 | 6809.791 |
| extra_wavernn_infer_speech | 31973.500 | 92642.417 | 53142.959 |

У 122/256 сценариев CV хотя бы одного режима превышает 10%.

## Интерпретация

Короткий MFCC в VM быстрее Python, speech MFCC на одном потоке близок к Python.
RNNT сохраняет большой выигрыш. Полностью устранённым отставание VM **не считается**:
gain, маленький MelScale, часть Kaldi и создание Resample ещё медленнее Python.
Более полная обработка аргументов конструкторов имеет измеримую цену в setup;
она не скрыта вычитанием harness overhead. Четырёхпоточные данные особенно
вариативны; узкие выигрыши нельзя переносить на другие машины.

Новые WaveRNN cases используют небольшую модель: GRU hidden size 16,
upsample 4, 16/128 спектральных кадров, одинаковые входы и параметры.
Это сравнение kernels и autoregressive loops, а не production vocoder.
Forward длинного случая близок к Python: VM около 1.06×, native около 1.01×
его времени на одном потоке. На infer остаётся отставание: VM около 2.9×,
native около 1.6× Python. Fused GRU сам по себе не устраняет цену повторных
вызовов слоёв и Tensor wrappers в autoregressive loop. Причину оставшегося
разрыва нужно отдельно профилировать; перенос не заявлен ускорением infer.
Другие модели в скоростную матрицу пока не включены.

Pitch shift проверяется на двух полутонах при 8 kHz, 1/10 секунд. Первичный
48 kHz случай создаёт многогигабайтное dense sinc-ядро в обеих реализациях;
это нерешённое ограничение. Матрица не охватывает каждый эффект, overload и
устройство; I/O ratios включают разницу кодеков. CUDA/ROCm и Linux OpenMP
в этом отчёте не проверены.

[Предыдущая матрица до согласования API](../build/comparison-kernel-dense-prepared-2026-12-02/report.md) ·
[Предыдущий подробный отчёт](python-benchmark-before-consistency-2026-12-02.md) ·
[Причины и исправления DSP](kernel-optimization-2026-12-02.md).
