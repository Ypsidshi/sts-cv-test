"""Общие утилиты: чтение разметки, контроль целостности, отрисовка боксов, версии окружения."""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Box:
    """Один bbox в формате YOLO (нормализованные координаты)."""

    cls: int
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def x1(self) -> float:
        return self.x_center - self.width / 2

    @property
    def y1(self) -> float:
        return self.y_center - self.height / 2

    @property
    def x2(self) -> float:
        return self.x_center + self.width / 2

    @property
    def y2(self) -> float:
        return self.y_center + self.height / 2

    def to_yolo_line(self) -> str:
        return f"{self.cls} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"

    def clipped(self) -> "Box":
        """Возвращает бокс, гарантированно лежащий в единичном квадрате
        (с эпсилон-запасом, чтобы пересчёт из округлённых строк не выходил за [0,1])."""
        eps = 1e-5
        x1, y1 = max(self.x1, eps), max(self.y1, eps)
        x2, y2 = min(self.x2, 1.0 - eps), min(self.y2, 1.0 - eps)
        w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
        return Box(self.cls, x1 + w / 2, y1 + h / 2, w, h)


@dataclass
class LabelIssue:
    image: str
    kind: str
    detail: str


@dataclass
class LabelFile:
    image: str
    boxes: list[Box] = field(default_factory=list)
    issues: list[LabelIssue] = field(default_factory=list)


def read_classes(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def parse_label_line(line: str) -> Box:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"ожидается 5 полей, получено {len(parts)}: {line!r}")
    return Box(int(parts[0]), *(float(p) for p in parts[1:]))


def load_label_file(path: Path, image_name: str, num_classes: int) -> LabelFile:
    result = LabelFile(image=image_name)
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        try:
            box = parse_label_line(line)
        except ValueError as exc:
            result.issues.append(LabelIssue(image_name, "unparseable_line", f"строка {lineno}: {exc}"))
            continue
        if not 0 <= box.cls < num_classes:
            result.issues.append(
                LabelIssue(image_name, "unknown_class", f"строка {lineno}: class_id={box.cls} вне диапазона 0..{num_classes - 1}")
            )
            continue
        if box.width <= 0 or box.height <= 0:
            result.issues.append(LabelIssue(image_name, "non_positive_size", f"строка {lineno}: w={box.width}, h={box.height}"))
            continue
        if box.x1 < 0 or box.y1 < 0 or box.x2 > 1 or box.y2 > 1:
            result.issues.append(
                LabelIssue(
                    image_name,
                    "out_of_bounds",
                    f"строка {lineno}: центр=({box.x_center:.4f},{box.y_center:.4f}) "
                    f"размер=({box.width:.4f},{box.height:.4f}) выходит за [0,1]",
                )
            )
            continue
        result.boxes.append(box)
    return result


def iter_image_files(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(root: Path, manifest_path: Path) -> None:
    """Пишет manifest.sha256 для всех файлов под root (относительные пути, unix-разделители)."""
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        entries.append(f"{sha256_file(path)}  {rel}")
    manifest_path.write_text("\n".join(entries) + "\n", encoding="utf-8")


_PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190),
    (0, 128, 128), (230, 190, 255),
]


def draw_boxes(image_path: Path, boxes: list[Box], class_names: list[str], output_path: Path,
               max_size: int = 1280) -> None:
    """Сохраняет копию изображения с отрисованными боксами."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_size / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        w, h = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(16 * scale * w / 1280)))
    except OSError:
        font = ImageFont.load_default()
    for box in boxes:
        color = _PALETTE[box.cls % len(_PALETTE)]
        x1, y1, x2, y2 = box.x1 * w, box.y1 * h, box.x2 * w, box.y2 * h
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, int(3 * scale)))
        name = class_names[box.cls] if box.cls < len(class_names) else str(box.cls)
        draw.text((x1 + 2, max(y1 - 16 * scale, 0)), name, fill=color, font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def git_revision(repo_root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def env_versions() -> dict:
    versions = {}
    for package in ("torch", "ultralytics", "tensorboard", "numpy", "PIL"):
        try:
            if package == "PIL":
                import PIL
                versions["pillow"] = PIL.__version__
            else:
                mod = __import__(package)
                versions[package] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[package] = "not-installed"
    return versions


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
