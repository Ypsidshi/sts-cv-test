"""Тесты парсера и валидатора YOLO-разметки."""

from pathlib import Path

import pytest

from src.utils import Box, load_label_file, parse_label_line
from src.validate_labels import validate_dataset

DATASET = Path(__file__).resolve().parent.parent / "test_data" / "traffic_v5_mini"


def test_parse_valid_line():
    box = parse_label_line("3 0.5 0.25 0.2 0.1")
    assert box.cls == 3
    assert box.x_center == 0.5
    assert box.width == 0.2


@pytest.mark.parametrize(
    "line",
    ["1 0.5 0.25 0.2", "1 0.5 0.25 0.2 0.1 extra", "a 0.5 0.25 0.2 0.1", "1 x 0.25 0.2 0.1"],
)
def test_parse_invalid_lines_raise(line):
    with pytest.raises(ValueError):
        parse_label_line(line)


def test_load_label_unknown_class(tmp_path):
    f = tmp_path / "img.txt"
    f.write_text("99 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    label = load_label_file(f, "img.jpg", num_classes=11)
    assert label.boxes == []
    assert label.issues[0].kind == "unknown_class"


def test_load_label_out_of_bounds(tmp_path):
    f = tmp_path / "img.txt"
    f.write_text("1 0.5 1.05 0.2 0.2\n", encoding="utf-8")
    label = load_label_file(f, "img.jpg", num_classes=11)
    assert label.boxes == []
    assert label.issues[0].kind == "out_of_bounds"


def test_load_label_non_positive_size(tmp_path):
    f = tmp_path / "img.txt"
    f.write_text("1 0.5 0.5 0.0 0.1\n", encoding="utf-8")
    label = load_label_file(f, "img.jpg", num_classes=11)
    assert label.issues[0].kind == "non_positive_size"


def test_box_clipped_stays_in_unit_square():
    box = Box(1, 0.99, 0.01, 0.05, 0.05).clipped()
    assert 0 < box.x1 and box.x2 < 1
    assert 0 < box.y1 and box.y2 < 1
    # пересчёт из строки с 6 знаками тоже остаётся в границах
    again = parse_label_line(box.to_yolo_line())
    assert 0 <= again.x1 and again.x2 <= 1


def test_raw_mini_dataset_has_expected_problems():
    report = validate_dataset(DATASET)
    assert report["images_total"] == 40
    assert len(report["images_without_labels"]) == 10
    kinds = {i["kind"] for i in report["label_issues"]}
    assert "unknown_class" in kinds
    assert "out_of_bounds" in kinds
    assert not report["ok"]


def test_all_correction_files_are_valid(tmp_path):
    corrections = Path(__file__).resolve().parent.parent / "data" / "corrections" / "labels"
    classes = (DATASET / "classes.txt").read_text(encoding="utf-8").splitlines()
    files = list(corrections.glob("*.txt"))
    assert len(files) == 17
    for f in files:
        label = load_label_file(f, f.stem, num_classes=len(classes))
        assert label.issues == [], f"{f.name}: {label.issues}"
        assert label.boxes, f"{f.name}: пустая разметка"
