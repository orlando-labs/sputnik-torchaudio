# Датасеты и ресурсы sputnikbook

Целевой контракт — `torchaudio.datasets` из TorchAudio 2.11.1: все 22
публичных класса. Конструкторы сохраняют Python-параметры, значения по
умолчанию, разбиения, порядок элементов и поля возвращаемых кортежей.
`dataset.count` соответствует `len(dataset)`, `dataset[index]` загружает
элемент, отрицательные индексы поддерживаются. `get_metadata(index)` доступен
у тех же классов, что и в Python. Индексация и политики датасетов выполняются
на Sputnik. CSV/TSV читает самостоятельная зависимость `csv` с потоковым
сканером и decoder кодировок; LibArchive, SHA256 и аудиодекодеры находятся
на границе I/O.
Python не нужен для работы, сборки и обычных тестов пакета.

```sputnik
from torchaudio.datasets import LIBRISPEECH, YESNO

speech = LIBRISPEECH("data", url: "test-clean", download: true)
(waveform, sample_rate, transcript, speaker, chapter, utterance) = speech[0]
```

В ячейках книги вместо tuple assignment используйте `sample = speech[0]`
и обращение к его полям: профиль ячеек поддерживает простые присваивания.
Аудио читается лениво, при обращении к элементу. Повторный обход снова
декодирует записи; весь корпус в RAM не загружается. Метаданные/индексы
хранятся в памяти. Датасеты наследуют `torch.data.Dataset` и подходят для
`DataLoader`.

## Удобный API для книги

```sputnik
from torchaudio.datasets import resources

corpora = resources()
yesno = corpora.fetch!("YESNO")
sample = yesno[0]
print sample[1]  # 8000 Hz

# Повторное открытие без загрузки:
yesno = corpora.open("YESNO")

# Отдельная копия с нужными параметрами:
speech = corpora.fetch!("LIBRISPEECH", url: "test-clean")

# Ручной/локальный корпус: source — корень, ожидаемый Python-конструктором.
common = corpora.import!("COMMONVOICE", source: "/data/cv-corpus/en", tsv: "train.tsv")
```

`resources()` использует `<текущая книга>/resources/datasets`, получая корень
через контекст `notebook.resource_root`. Путь не зависит от рабочего каталога
worker. Вне книги это `resources/datasets` относительно CWD. Можно явно
задать `resources(root: "/data/audio")`. После переноса книги создайте новый
`resources()` и откройте набор: сохранённые ресурсы не содержат старого
абсолютного пути. Работать с несколькими книгами можно в отдельных контекстах.

`corpora.available` перечисляет 22 имени, `path_for(name, **options)` возвращает
каталог конкретной конфигурации. Каталоги имеют вид
`resources/datasets/YESNO/<хеш параметров>/`. Порядок keyword-параметров не
влияет на ключ. Параметры и версия контракта записываются в
`.sputnik-dataset.json`. Явно переданный default и опущенный параметр могут
создать разные записи — ключ фиксирует переданные параметры.

`fetch!` выполняет загрузку только по явному вызову. Повторный вызов для
готовой конфигурации использует сохранённый набор. HTTP передаётся блоками,
SHA256 проверяется для известных upstream-архивов, распаковка выполняется
потоково. Пока операция не завершена, набор находится в staging-каталоге;
ошибка удаляет staging, готовый каталог публикуется `rename`. Межпроцессный
lock исключает одновременную публикацию одной конфигурации. Импорт копирует
корпус в книгу, поэтому дальнейшее чтение не зависит от внешнего источника.
Символические ссылки и архивные пути, выходящие из каталога, отклоняются.

COMMONVOICE, FluentSpeechCommands, LibriMix, IEMOCAP и Snips требуют локальных
данных (`import!`): в upstream нет автоматического скачивания. Для остальных
классов реализована upstream-схема загрузки, включая части VoxCeleb1.
Доступность сторонних серверов/учётные данные определяет владелец корпуса;
все многогигабайтные архивы при тестировании не скачивались. Для известных
OpenSLR и TensorFlow HTTP-адресов используется HTTPS.

## Подключение книги

Готовый пример: `examples/Datasets.sputnikbook`. Подготовьте версионированный
native-пакет и обновите зависимость примера:

```sh
LIBTORCH_PREFIX=/path/to/libtorch tools/build src/torchaudio.s --prepare-notebook "$PWD/examples/Datasets.sputnikbook"
```

Для другой книги добавьте dependency из `build/notebook/current.json` в её
Dependencies. После обновления пакета повторите команду с путём этой книги;
существующая native dependency обновится. Перезапустите worker перед Run.
Подготовленная генерация содержит снимок исходников Torch/TorchAudio и обе
аудиобиблиотеки. LibTorch, LibArchive и OpenSSL остаются зависимостями хоста.

Книга требует актуальный Sputnik с `notebook.resource_root`. При выполнении
нужны разрешения FFI, `fs.read`, `fs.write`, `fs.metadata`, `random.secure`,
а для загрузки — `net.connect` к серверу корпуса. Открытие документа само по
себе код и загрузку не запускает. Native execution разрешается обычным
механизмом доверия sputnikbook.

## Проверки и границы

`tests/datasets.s` создаёт маленькие корпуса на Sputnik и сравнивает 28
конфигураций со статическим oracle TorchAudio 2.11.1: длины, значения аудио,
тексты, идентификаторы, metadata, разбиения и отрицательные индексы. Проверяет
импорт/повторное открытие/перенос ресурса, отсутствие публикации после ошибки,
CSV, SHA256 и отклонение небезопасных архивов. Внешний
`bench/datasets_reference.py` обновляет/проверяет oracle по Python; он
не является зависимостью тестов.

Локальные WAV PCM16 используются и под расширениями FLAC/MP3 для проверки
контрактов классов: определение формата идёт по содержимому. Проверки самих
реальных FLAC/MP3/AAC находятся в существующих I/O suites и полном benchmark.
TEDLIUM проверяется с настоящим NIST SPHERE PCM16, включая выборку диапазона.
Декодер SPHERE поддерживает PCM16 обоих порядков байтов; compressed Shorten
не поддерживается. На macOS сжатое аудио декодирует CoreAudio; на Linux
аудиобэкенд пока ограничен PCM WAV и SPHERE. Корпуса со сжатым аудио требуют
дальнейшего переносимого codec provider. Сопоставление несовпадающих AAC/MP3
выходов и прежние ограничения I/O описаны в compatibility и benchmark.

Проверка настоящего worker доступна отдельной целью CMake
`-DAUDIO_NOTEBOOK_VERIFY=ON` (`verify_notebook WORKER BOOK [--offline]`),
после сборки `sputnik-notebook/build/sputnik-notebook-worker`. Она запускает
worker в другом CWD, исполняет пример и проверяет 60 записей в resources книги.
`--offline` не выдаёт сетевое разрешение. Подготовка пакета проверена на macOS;
для изменения RPATH копии библиотеки на Linux нужен `patchelf`.

[Результаты Python / VM / full native](dataset-benchmark-2026-12-03.md):
1/4 потока, три процесса, семь повторов. Создание индексов и очень дешёвое
обращение к CMUDict пока медленнее Python; чтение тестовых аудио быстрее.
Подмикросекундные значения CMUDict включают накладные расходы цикла и
не описывают пропускную способность большого словаря.

Поля заголовка SPHERE сверены с [демультиплексором FFmpeg](https://github.com/FFmpeg/FFmpeg/blob/master/libavformat/nistspheredec.c).

CSV/TSV-корпуса используют отдельный [пакет csv](../../csv/README.md).
Собственный CSV-парсер из torchaudio удалён. Сборка из checkout ищет `../csv`
(переопределение `CSV_ROOT`); generated manifests содержат path dependency.
Подготовленная notebook-генерация включает снимок этой зависимости и её
native-сканер, поэтому книге не нужен отдельный mutable checkout CSV.
Вызовы CSV из torchaudio явно сохраняют UTF-8 BOM и нормализуют текстовые
переводы строк, повторяя стандартное Python-открытие метаданных. Общий CSV API
позволяет выбрать другую политику BOM/newline.
