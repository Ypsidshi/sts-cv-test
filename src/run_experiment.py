"""Запуск эксперимента детекции на базе Ultralytics YOLO с логированием в TensorBoard.

Для каждого запуска создаётся отдельная папка `runs/<timestamp>_<name>/` с:
- копией конфигурации и метаданных (версии пакетов, git-коммит, контрольная сумма датасета);
- event-файлом TensorBoard (`events.out.tfevents.*`) — скаляры метрик, изображения,
  confusion matrix, параметры;
- чекпоинтами модели (best/last) и копиями артефактов валидации.

Режимы:
- `--dry-run` — без обучения: один проход валидации необученной/предобученной модели,
  логируются примеры предсказаний и confusion matrix;
- полный запуск — короткое обучение на `epochs` эпох, метрики каждой эпохи
  пишутся в TensorBoard.

CLI:
    python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from .tensorboard_logger import ExperimentLogger
from .utils import Box, env_versions, git_revision, read_classes

# Метрики YOLO (results.csv) -> теги TensorBoard
METRIC_TAGS = {
    "train/box_loss": "loss/train_box",
    "train/cls_loss": "loss/train_cls",
    "train/dfl_loss": "loss/train_dfl",
    "metrics/precision(B)": "metrics/precision",
    "metrics/recall(B)": "metrics/recall(B)",
    "metrics/mAP50(B)": "metrics/mAP50",
    "metrics/mAP50-95(B)": "metrics/mAP50-95",
}


def dataset_fingerprint(dataset_yaml: Path) -> str:
    """SHA-256 манифеста датасета — фиксирует «версию» данных запуска."""
    manifest = dataset_yaml.parent.parent.parent / "reports" / "manifest.sha256"
    if manifest.exists():
        return hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
    return "no-manifest"


def create_run_dir(runs_root: Path, name: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_root / f"{stamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def load_run_config(config_path: Path, data: Path, dry_run: bool, epochs_override: int | None) -> dict:
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if epochs_override is not None:
        cfg["model"]["epochs"] = epochs_override
    cfg["data"] = str(Path(data))
    cfg["dry_run"] = dry_run
    return cfg


def save_run_metadata(run_dir: Path, cfg: dict, dataset_yaml: Path) -> None:
    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_revision(Path(__file__).resolve().parent.parent),
        "python": sys.version.split()[0],
        "package_versions": env_versions(),
        "dataset": {
            "yaml": str(dataset_yaml),
            "fingerprint_sha256_16": dataset_fingerprint(dataset_yaml),
        },
        "config": cfg,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "config_resolved.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8"
    )


def draw_predictions(image_path: Path, results, class_names: list[str]) -> np.ndarray:
    """Отрисовывает предсказания модели на изображении (numpy HWC)."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(12, w // 80))
    except OSError:
        font = ImageFont.load_default()
    r = results[0]
    if r.boxes is None:
        return np.asarray(img)
    for box in r.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        draw.rectangle([x1, y1, x2, y2], outline=(255, 60, 60), width=max(2, w // 400))
        draw.text((x1 + 2, max(y1 - 14, 0)), f"{name} {conf:.2f}", fill=(255, 60, 60), font=font)
    return np.asarray(img)


def load_gt_boxes(label_path: Path) -> list[Box]:
    if not label_path.exists():
        return []
    from .utils import parse_label_line

    boxes = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            boxes.append(parse_label_line(line))
    return boxes


def confusion_counts(model, dataset_yaml: Path, conf: float, iou_thres: float = 0.5) -> np.ndarray:
    """Confusion matrix (GT-строки x предсказанные столбцы, последний столбец — background)."""
    from ultralytics import YOLO

    del model  # используем отдельный предикт для чистоты подсчёта
    weights = YOLO  # noqa: F841 — для явности зависимости
    raise NotImplementedError  # заменено на ultralytics-встроенную матрицу ниже


def log_prediction_samples(logger: ExperimentLogger, model, dataset_yaml: Path, cfg: dict) -> None:
    """Предсказания на нескольких валидационных изображениях — в TensorBoard."""
    data = yaml.safe_load(Path(dataset_yaml).read_text(encoding="utf-8"))
    val_dir = Path(data["path"]) / data["val"]
    class_names = [data["names"][k] for k in sorted(data["names"], key=int)]
    images = sorted(val_dir.iterdir())[: cfg["validation"]["max_samples"]]
    labels_dir = Path(data["path"]) / "labels" / "val"
    for i, img_path in enumerate(images):
        results = model.predict(str(img_path), verbose=False, conf=cfg["validation"]["conf"])
        annotated = draw_predictions(img_path, results, class_names)
        logger.log_image(f"predictions/sample_{i}", annotated, step=0)
        # рядом — то же изображение с GT-боксами для сравнения
        from .utils import draw_boxes

        out = logger.log_dir / f"gt_{i}_{img_path.stem}.jpg"
        draw_boxes(img_path, load_gt_boxes(labels_dir / f"{img_path.stem}.txt"), class_names, out)
        logger.log_image(f"ground_truth/sample_{i}", out, step=0)
        out.unlink(missing_ok=True)


def run_dry_run(model, logger: ExperimentLogger, run_dir: Path, dataset_yaml: Path, cfg: dict) -> None:
    """Валидация без обучения: метрики, confusion matrix, примеры предсказаний."""
    metrics = model.val(data=str(dataset_yaml), split="val", plots=True, verbose=False)
    names = metrics.names
    logger.log_scalar("metrics/precision", float(metrics.box.mp), 0)
    logger.log_scalar("metrics/recall(B)", float(metrics.box.mr), 0)
    logger.log_scalar("metrics/mAP50", float(metrics.box.map50), 0)
    logger.log_scalar("metrics/mAP50-95", float(metrics.box.map), 0)
    logger.log_text("dry_run/metrics", json.dumps({
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
    }, indent=2))

    # confusion matrix: файл сохраняется ultralytics рядом с весами/валидатором
    cm_dir = Path(getattr(metrics, "save_dir", run_dir))
    for candidate in cm_dir.glob("*confusion_matrix*.png"):
        logger.log_image("confusion_matrix", candidate, step=0)
        shutil.copy2(candidate, run_dir / candidate.name)
    log_prediction_samples(logger, model, dataset_yaml, cfg)


def log_training_metrics(logger: ExperimentLogger, results_csv: Path) -> None:
    with open(results_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        epoch = int(float(row["epoch"])) + 1
        for csv_key, tag in METRIC_TAGS.items():
            value = row.get(csv_key)
            if value not in (None, ""):
                logger.log_scalar(tag, float(value), epoch)


def run_experiment(
    config_path: Path,
    data: Path,
    dry_run: bool = False,
    epochs: int | None = None,
    runs_root: Path = Path("runs"),
) -> Path:
    cfg = load_run_config(Path(config_path), Path(data), dry_run, epochs)
    name = cfg["experiment"]["name"] + ("_dryrun" if dry_run else "")
    run_dir = create_run_dir(Path(runs_root), name)
    save_run_metadata(run_dir, cfg, Path(data))
    shutil.copy2(config_path, run_dir / Path(config_path).name)

    from ultralytics import YOLO

    import torch

    torch.manual_seed(int(cfg["experiment"]["seed"]))

    with ExperimentLogger(run_dir / "tensorboard") as logger:
        logger.log_hparams({f"cfg/{k}": v for k, v in json.loads(json.dumps(cfg, default=str)).items()})

        model = YOLO(cfg["model"]["weights"])
        if dry_run:
            run_dry_run(model, logger, run_dir, Path(data), cfg)
            (run_dir / "DRY_RUN").write_text("dry-run: обучение не выполнялось\n", encoding="utf-8")
        else:
            train_kwargs = dict(
                data=str(data),
                epochs=int(cfg["model"]["epochs"]),
                imgsz=int(cfg["model"]["imgsz"]),
                batch=int(cfg["model"]["batch"]),
                lr0=float(cfg["model"]["lr0"]),
                workers=int(cfg["model"]["workers"]),
                device=cfg["model"]["device"],
                seed=int(cfg["experiment"]["seed"]),
                project=str(run_dir.resolve()),  # абсолютный путь — иначе ultralytics
                name="train",                    # добавит префикс SETTINGS['runs_dir']
                exist_ok=True,
            )
            train_results = model.train(**train_kwargs)
            weights_dir = Path(train_results.save_dir)
            # чекпоинты и артефакты валидации — в папку запуска
            weights_subdir = weights_dir / "weights"
            for artifact in ("best.pt", "last.pt"):
                src = weights_subdir / artifact
                if src.exists():
                    shutil.copy2(src, run_dir / artifact)
            for artifact in ("confusion_matrix.png", "results.csv"):
                src = weights_dir / artifact
                if src.exists():
                    shutil.copy2(src, run_dir / artifact)
            log_training_metrics(logger, run_dir / "results.csv")
            logger.log_image("confusion_matrix", run_dir / "confusion_matrix.png", step=int(cfg["model"]["epochs"]))
            log_prediction_samples(logger, model, Path(data), cfg)
            logger.log_text(
                "final/metrics",
                json.dumps(train_results.results_dict, indent=2, default=str),
            )

    print(f"Папка запуска: {run_dir}")
    print(f"TensorBoard:   tensorboard --logdir {runs_root}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/yolo.yaml"))
    parser.add_argument("--data", type=Path, required=True, help="dataset.yaml")
    parser.add_argument("--dry-run", action="store_true", help="без обучения: валидация + примеры предсказаний")
    parser.add_argument("--epochs", type=int, default=None, help="переопределяет epochs из конфига")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    args = parser.parse_args()

    run_experiment(args.config, args.data, dry_run=args.dry_run, epochs=args.epochs, runs_root=args.runs_root)


if __name__ == "__main__":
    main()
