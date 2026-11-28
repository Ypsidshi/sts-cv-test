# Секции TensorBoard

Каждый запуск эксперимента (`src/run_experiment.py`) создаёт папку
`runs/<timestampUTC>_<name>/` со следующим содержимым:

```
runs/<run>/
├── run_metadata.json        # git-коммит, версии пакетов, fingerprint датасета, конфиг
├── config_resolved.yaml     # итоговая конфигурация запуска
├── yolo.yaml                # копия конфига из командной строки
├── tensorboard/
│   └── events.out.tfevents.*  # event-файл TensorBoard (всё ниже — внутри него)
├── best.pt / last.pt        # чекпоинты (только полный запуск)
├── results.csv              # сырые метрики по эпохам (только полный запуск)
├── confusion_matrix.png     # матрица ошибок валидации
└── DRY_RUN                  # маркер, если запуск был без обучения
```

## Теги в TensorBoard

- `hparams/cfg/*` — параметры запуска (модель, эпохи, lr, seed и т.д.);
- `loss/train_box`, `loss/train_cls`, `loss/train_dfl` — функции потерь по эпохам;
- `metrics/precision`, `metrics/recall(B)`, `metrics/mP50`, `metrics/mAP50-95` —
  метрики валидации (в dry-run — на шаге 0, при обучении — по эпохам);
- `confusion_matrix` — изображение матрицы ошибок;
- `predictions/sample_*` — примеры предсказаний на валидационных изображениях;
- `ground_truth/sample_*` — те же изображения с GT-боксами;
- `dry_run/metrics`, `final/metrics` — итоговые метрики текстом.

Просмотр: `tensorboard --logdir runs`.
