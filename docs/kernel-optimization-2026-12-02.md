# Ускорение расширенного DSP: 2 декабря 2026

Целевой контракт — TorchAudio 2.11.1. Этот этап продолжает полный исходный
прогон [252 сценариев](../build/comparison-expanded-prepared-2026-12-02-verified/report.md).
Числа отдельных микрозамеров ниже показывают причину и эффект изменения;
итоговое сравнение трёх режимов публикуется отдельно после полной проверки.

## Устранённые причины накладных расходов

- VM повторно выделяла одинаковые ivar caches и заново строила переходы
  object shape при создании Tensor. Общий кэш переходов проверяет class,
  symbol/name, живые source/target shapes и world epoch, сохраняет write barrier,
  legacy ivars и обработку watched объектов. В чередующемся A/B старого и
  нового Sputnik оборачивание Tensor сократилось примерно с 652 до 573 нс,
  короткий gain — с 1735 до 1661 нс. VM/C ABI suites, lifecycle и native call
  buffers прошли. Сырые данные: `build/kernel-optimization-2026-12-02/field-cache-ab.json`.
- CPU RNNT тратил сотни микросекунд на отдельные ATen вызовы для каждой ячейки
  alpha/beta. Непрерывные float32/64 буферы теперь обрабатываются прямым CPU
  kernel. Logsumexp, cost из beta и группировка арифметики gradient сохраняют
  upstream CPU порядок; остальные устройства сохраняют tensor path.
  `clamp=0` отключает ограничение градиента, как в Python. Допуски не расширены:
  229 DSP и отдельные 24 RNNT случая проходят в VM. Отдельная матрица включает
  переменные длины, пустые targets, разные blank, fused/unfused и clamp -1/0/0.03.
- Расширение компилировало `at::parallel_for` в последовательный inline fallback:
  wheel использует OpenMP, но расширению не передавался флаг компилятора.
  На macOS CMake подключает header и тот же OpenMP runtime провайдера.
  Исправленная link-only копия с `@rpath` используется только при линковке;
  runtime загружается из wheel. DYLD проверка подтвердила единственный libomp,
  а benchmark проверяет его SHA256 против Python. Linux OpenMP этой настройкой
  не проверен. Короткие фильтры остаются последовательными, чтобы не оплачивать
  запуск пула потоков.
- Kaldi `_window` объединён на ATen границе: framing, DC correction, raw energy,
  preemphasis, window и padding сохраняют autograd, dtype и device. Это сокращает
  число пересечений VM/FFI без изменения алгоритма Kaldi.
- Разреженный CPU MelScale проверен и отклонён. Три чередующихся серии
  по 7 × 20000 вызовов дали около 4.9 против 5.5 мкс в VM (примерно 11%),
  но полная проверка `MelScale → InverseMelScale` обнаружила усиление различий
  float32 округления: по одному компоненту VM/native вышли за прежний допуск.
  До замеров скоростей запуск был остановлен. Сохранены [полный failure и
  численные артефакты](../build/comparison-kernel-prepared-2026-12-02/raw.json).
  В рабочем коде восстановлен ATen matmul, допуски не расширены. Regression
  маленького MelScale теперь требует точного совпадения с исходным matmul.
- В Kaldi framing после отражающего padding stride берётся от получившегося
  Tensor, а не исходного noncontiguous view. Проверены значения и градиенты
  на strided CPU input в VM и native MPS suite.

Микрозамеры не доказывают устранение всего отставания VM на дешёвых вызовах.
Объектная обёртка, task-local mode и module dispatch сохраняют измеримую цену;
итоговые Python/VM/native ratios берутся только из полной матрицы.
