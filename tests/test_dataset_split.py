"""Тесты сплита и подготовки датасета."""

from pathlib import Path

import pytest

from src.prepare_dataset import prepare_dataset, split_indices
from src.validate_labels import validate_dataset

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "test_data" / "traffic_v5_mini"


def test_split_is_deterministic():
    assert split_indices(40, seed=42) == split_indices(40, seed=42)
    assert split_indices(40, seed=42) != split_indices(40, seed=1)


def test_split_covers_all_indices_without_overlap():
    train, val, test = split_indices(40, seed=42)
    assert sorted(train + val + test) == list(range(40))
    assert len(train) == 28 and len(val) == 6 and len(test) == 6


@pytest.fixture()
def prepared(tmp_path):
    output = tmp_path / "processed"
    reports = tmp_path / "reports"
    stats = prepare_dataset(DATASET, output, seed=42, corrections_dir=ROOT / "data" / "corrections" / "labels", reports_dir=reports)
    return output, reports, stats


def test_prepare_creates_splits_and_yaml(prepared):
    output, _, stats = prepared
    assert stats["split"] == {"train": 28, "val": 6, "test": 6}
    for split in ("train", "val", "test"):
        assert len(list((output / "images" / split).iterdir())) == stats["split"][split]
        assert len(list((output / "labels" / split).iterdir())) == stats["split"][split]
    assert (output / "dataset.yaml").exists()
    assert (output / "classes.txt").exists()


def test_prepared_dataset_passes_validation(prepared):
    output, _, _ = prepared
    report = validate_dataset(output)
    assert report["ok"]
    assert report["images_total"] == 40
    assert report["boxes_total"] > 0


def test_every_image_has_label(prepared):
    output, _, _ = prepared
    for split in ("train", "val", "test"):
        for img in (output / "images" / split).iterdir():
            assert (output / "labels" / split / f"{img.stem}.txt").exists()


def test_reports_artifacts(prepared):
    _, reports, _ = prepared
    assert (reports / "dataset_report.md").exists()
    manifest = (reports / "manifest.sha256").read_text(encoding="utf-8").splitlines()
    assert len(manifest) > 80  # 40 изображений + 40 файлов разметки + yaml + classes + meta
    assert len(list((reports / "samples").glob("*.jpg"))) > 0


def test_corrections_applied(prepared):
    _, _, stats = prepared
    # 10 файлов без разметки + 7 с ошибками = 17 коррекций
    assert stats["label_source"]["corrected"] == 17
    assert stats["label_source"]["original"] == 23
    assert stats["label_source"]["missing"] == 0
