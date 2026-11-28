"""Проверка датасета в формате Ultralytics YOLO (изображения + разметка).

Проверяет:
- битые/нечитаемые изображения;
- изображения без файла разметки и разметку без изображения;
- неизвестные class_id (вне диапазона classes.txt);
- строки, которые не парсятся;
- боксы с неположительным размером и боксы за пределами [0, 1].

CLI:
    python -m src.validate_labels --input test_data/traffic_v5_mini
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .utils import iter_image_files, load_label_file, read_classes


def find_images(images_dir: Path) -> list[Path]:
    """Изображения из images/ либо из сплитов images/train|val|test."""
    if any((images_dir / s).is_dir() for s in ("train", "val", "test")):
        files: list[Path] = []
        for split in ("train", "val", "test"):
            files.extend(iter_image_files(images_dir / split))
        return sorted(files)
    return iter_image_files(images_dir)


def validate_dataset(input_dir: Path) -> dict:
    input_dir = Path(input_dir)
    images_dir = input_dir / "images"
    labels_dir = input_dir / "labels"
    classes = read_classes(input_dir / "classes.txt")

    report: dict = {
        "input": str(input_dir),
        "num_classes": len(classes),
        "classes": classes,
        "images_total": 0,
        "images_corrupt": [],
        "images_without_labels": [],
        "labels_without_images": [],
        "label_issues": [],
        "boxes_total": 0,
        "boxes_per_class": {name: 0 for name in classes},
    }

    images = find_images(images_dir)
    report["images_total"] = len(images)

    label_names = {p.stem for p in labels_dir.rglob("*.txt")}
    image_stems = {p.stem for p in images}

    for img in images:
        try:
            with Image.open(img) as im:
                im.verify()
        except Exception as exc:
            report["images_corrupt"].append({"image": img.name, "error": str(exc)})

    label_files = {p.stem: p for p in labels_dir.rglob("*.txt")}

    for img in images:
        label_path = label_files.get(img.stem)
        if label_path is None:
            report["images_without_labels"].append(img.name)
            continue
        label = load_label_file(label_path, img.name, len(classes))
        report["label_issues"].extend(asdict(i) for i in label.issues)
        report["boxes_total"] += len(label.boxes)
        for box in label.boxes:
            report["boxes_per_class"][classes[box.cls]] += 1

    for stem in sorted(label_names - image_stems):
        report["labels_without_images"].append(stem + ".txt")

    report["ok"] = not (
        report["images_corrupt"]
        or report["labels_without_images"]
        or report["label_issues"]
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="каталог датасета (images/, labels/, classes.txt)")
    parser.add_argument("--output", type=Path, default=None, help="куда сохранить JSON-отчёт (по умолчанию только в stdout)")
    args = parser.parse_args()

    report = validate_dataset(args.input)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
