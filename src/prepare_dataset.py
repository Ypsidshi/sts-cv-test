"""Подготовка датасета: валидация, применение исправлений, сплит train/val/test, отчёты.

Исправленная разметка (добавленные или исправленные .txt) кладётся в каталог
коррекций `--corrections` (по умолчанию `data/corrections/labels`). Для каждого
изображения итоговая разметка = файл коррекции, если он есть, иначе исходный файл.
Итоговый набор валидируется заново перед раскладкой по сплитам.

CLI:
    python -m src.prepare_dataset \
      --input test_data/traffic_v5_mini \
      --output data/processed \
      --seed 42
"""

from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

from .utils import (
    draw_boxes,
    iter_image_files,
    load_label_file,
    read_classes,
    save_json,
    set_global_seed,
    write_manifest,
)

VAL_RATIO = 0.15
TEST_RATIO = 0.15
SAMPLES_PER_SPLIT = 3


def merge_labels(image: Path, labels_dir: Path, corrections_dir: Path | None) -> tuple[Path, str]:
    """Возвращает (путь к .txt-файлу с итоговой разметкой, источник: original|corrected)."""
    if corrections_dir is not None:
        corrected = corrections_dir / f"{image.stem}.txt"
        if corrected.exists():
            return corrected, "corrected"
    return labels_dir / f"{image.stem}.txt", "original"


def split_indices(n: int, seed: int, val_ratio: float = VAL_RATIO, test_ratio: float = TEST_RATIO):
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    n_val = round(n * val_ratio)
    n_test = round(n * test_ratio)
    val = sorted(indices[:n_val])
    test = sorted(indices[n_val:n_val + n_test])
    train = sorted(indices[n_val + n_test:])
    return train, val, test


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    seed: int = 42,
    corrections_dir: Path | None = None,
    reports_dir: Path = Path("reports"),
) -> dict:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    reports_dir = Path(reports_dir)
    classes = read_classes(input_dir / "classes.txt")
    images = iter_image_files(input_dir / "images")

    set_global_seed(seed)

    stats = {
        "split": {"train": 0, "val": 0, "test": 0},
        "boxes_per_split": {"train": 0, "val": 0, "test": 0},
        "boxes_per_class": {name: 0 for name in classes},
        "label_source": {"original": 0, "corrected": 0, "missing": 0},
        "fixes": [],
        "validation_errors": [],
    }

    train_idx, val_idx, test_idx = split_indices(len(images), seed)
    split_of = {i: "train" for i in train_idx}
    split_of.update({i: "val" for i in val_idx})
    split_of.update({i: "test" for i in test_idx})

    for out_split in ("train", "val", "test"):
        (output_dir / "images" / out_split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / out_split).mkdir(parents=True, exist_ok=True)

    samples_dir = reports_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    samples_drawn = Counter()

    for idx, image in enumerate(images):
        split = split_of[idx]
        label_path, source = merge_labels(image, input_dir / "labels", corrections_dir)
        if not label_path.exists():
            stats["label_source"]["missing"] += 1
            stats["validation_errors"].append(f"{image.name}: отсутствует разметка и коррекция")
            continue
        label = load_label_file(label_path, image.name, len(classes))
        if label.issues:
            stats["validation_errors"].extend(f"{issue.image}: {issue.kind}: {issue.detail}" for issue in label.issues)
            continue

        stats["label_source"][source] += 1
        if source == "corrected":
            stats["fixes"].append(image.name)
        stats["split"][split] += 1
        stats["boxes_per_split"][split] += len(label.boxes)
        for box in label.boxes:
            stats["boxes_per_class"][classes[box.cls]] += 1

        shutil.copy2(image, output_dir / "images" / split / image.name)
        shutil.copy2(label_path, output_dir / "labels" / split / f"{image.stem}.txt")

        if samples_drawn[split] < SAMPLES_PER_SPLIT:
            draw_boxes(
                output_dir / "images" / split / image.name,
                label.boxes,
                classes,
                samples_dir / f"{split}_{image.stem}.jpg",
            )
            samples_drawn[split] += 1

    if stats["validation_errors"]:
        raise SystemExit(
            "Итоговая разметка не прошла валидацию:\n  " + "\n  ".join(stats["validation_errors"])
        )

    shutil.copy2(input_dir / "classes.txt", output_dir / "classes.txt")

    dataset_yaml = output_dir / "dataset.yaml"
    names_yaml = "\n".join(f"  {i}: {name}" for i, name in enumerate(classes))
    dataset_yaml.write_text(
        f"path: {output_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )

    write_manifest(output_dir, reports_dir / "manifest.sha256")
    save_json({"seed": seed, "splits": stats["split"]}, output_dir / "split_meta.json")

    report_path = reports_dir / "dataset_report.md"
    report_path.write_text(_render_report(input_dir, output_dir, stats, classes, seed), encoding="utf-8")

    stats["dataset_yaml"] = str(dataset_yaml)
    stats["report"] = str(report_path)
    stats["manifest"] = str(reports_dir / "manifest.sha256")
    return stats


def _render_report(input_dir: Path, output_dir: Path, stats: dict, classes: list[str], seed: int) -> str:
    lines = [
        "# Отчёт по подготовке датасета",
        "",
        f"- Источник: `{input_dir.as_posix()}`",
        f"- Результат: `{output_dir.as_posix()}`",
        f"- seed: `{seed}`",
        f"- Изображений: {sum(stats['split'].values())} "
        f"(train={stats['split']['train']}, val={stats['split']['val']}, test={stats['split']['test']})",
        f"- Боксов всего: {sum(stats['boxes_per_split'].values())}",
        "",
        "## Боксы по сплитам",
        "",
        "| Сплит | Изображений | Боксов |",
        "|---|---|---|",
    ]
    for split in ("train", "val", "test"):
        lines.append(f"| {split} | {stats['split'][split]} | {stats['boxes_per_split'][split]} |")

    lines += ["", "## Боксы по классам", "", "| Класс | id | Боксов |", "|---|---|---|"]
    for i, name in enumerate(classes):
        lines.append(f"| {name} | {i} | {stats['boxes_per_class'][name]} |")

    lines += [
        "",
        "## Источник разметки",
        "",
        f"- исходная: {stats['label_source']['original']} изображений",
        f"- исправленная (corrections): {stats['label_source']['corrected']} изображений",
        "",
        "### Исправленные файлы",
        "",
    ]
    lines += [f"- `{name}`" for name in stats["fixes"]] or ["- нет"]

    lines += [
        "",
        "## Примеры с визуализацией боксов",
        "",
        "См. `reports/samples/` (по несколько примеров из каждого сплита).",
        "Контрольные суммы всех файлов выборки — в `reports/manifest.sha256`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corrections", type=Path, default=Path("data/corrections/labels"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    corrections = args.corrections if args.corrections.exists() else None
    stats = prepare_dataset(args.input, args.output, seed=args.seed, corrections_dir=corrections, reports_dir=args.reports)
    print(f"Готово: {stats['dataset_yaml']}")
    print(f"Отчёт:  {stats['report']}")
    print(f"Сплиты: {stats['split']}")


if __name__ == "__main__":
    main()
