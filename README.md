# sts-cv-test

CV-эксперимент для STS: подготовка мини-выборки детекции транспорта и воспроизводимый
запуск Ultralytics YOLO с логированием в TensorBoard.

## Установка (чистое окружение)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Требуется Python 3.10+ (разработано и проверено на Python 3.14, CPU).

## Подготовка данных

```bash
python -m src.validate_labels --input test_data/traffic_v5_mini
python -m src.prepare_dataset \
  --input test_data/traffic_v5_mini \
  --output data/processed \
  --seed 42
```

Что происходит:

1. `validate_labels` проверяет изображения (целостность) и разметку (формат строк,
   диапазон координат `[0,1]`, известность class_id) и печатает JSON-отчёт.
2. `prepare_dataset` применяет ручные коррекции из `data/corrections/labels/`
   (файл коррекции заменяет исходный файл разметки для этого изображения),
   заново валидирует итоговый набор, раскладывает его на `train/val/test`
   (70/15/15, детерминированно при фиксированном `--seed`) и пишет:
   - `data/processed/dataset.yaml` — конфигурация датасета для Ultralytics;
   - `reports/dataset_report.md` — статистика по сплитам и классам;
   - `reports/manifest.sha256` — контрольные суммы всех файлов выборки;
   - `reports/samples/*.jpg` — примеры изображений с отрисованными боксами.

Исходные файлы в `test_data/` не изменяются; весь исправленный набор восстанавливается
из репозитория повторным запуском команды выше.

### Найденные и исправленные проблемы исходной выборки

- 10 изображений без файлов разметки — доразмечены вручную (`data/corrections/labels/`);
- 2 бокса с `class_id=11` (в `classes.txt` только 0–10) — визуально подтверждены
  пешеходы, исправлены на класс `pedestrian` (10);
- 9 боксов с координатами за пределами `[0,1]` (объекты у края кадра) — клиппированы;
- 1 бокс (`Снимок экрана от 2023-06-08 11-38-52`) ошибочно объединял пожарную машину
  и скорую — заменён на точный бокс пожарной машины; бокс тёмного внедорожника у
  верхнего края ошибочно имел класс `ambulance` — исправлен на `car` с клиппированием.

## Запуск эксперимента

Dry-run (без обучения: валидация, confusion matrix, примеры предсказаний):

```bash
python -m src.run_experiment \
  --config configs/yolo.yaml \
  --data data/processed/dataset.yaml \
  --dry-run
```

Короткое обучение (5 эпох, CPU, несколько минут):

```bash
python -m src.run_experiment \
  --config configs/yolo.yaml \
  --data data/processed/dataset.yaml
```

Каждый запуск создаёт отдельную папку `runs/<timestampUTC>_<name>/` с метаданными
(git-коммит, версии пакетов, fingerprint датасета из `manifest.sha256`), копией
конфигурации, event-файлом TensorBoard и (при обучении) чекпоинтами `best.pt`/`last.pt`.
Состав логов TensorBoard описан в `runs/README.md`.

## Просмотр результатов

```bash
tensorboard --logdir runs
```

## Тесты

```bash
pytest tests/ -q
```

## Структура репозитория

```text
sts-cv-test/
├── README.md                  # этот файл
├── requirements.txt           # зафиксированные версии зависимостей
├── .gitignore
├── test_data/
│   └── traffic_v5_mini/       # исходная мини-выборка (включена в репозиторий)
│       ├── README.md
│       ├── classes.txt
│       ├── images/            # 40 изображений
│       └── labels/            # 29 исходных файлов разметки
├── configs/
│   └── yolo.yaml              # конфигурация эксперимента
├── src/
│   ├── __init__.py
│   ├── prepare_dataset.py     # валидация + коррекции + сплит + отчёты
│   ├── validate_labels.py     # проверка датасета
│   ├── tensorboard_logger.py  # обёртка над SummaryWriter
│   ├── run_experiment.py      # запуск YOLO + логирование
│   └── utils.py
├── data/
│   ├── README.md
│   ├── corrections/labels/    # ручная доразметка (17 файлов)
│   ├── raw/                   # .gitkeep
│   └── processed/             # генерируется (в git не входит)
├── reports/                   # dataset_report.md, manifest.sha256, samples/
├── runs/                      # папки запусков (в git не входят) + README.md
└── tests/
    ├── test_labels.py
    └── test_dataset_split.py
```
