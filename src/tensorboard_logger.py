"""Тонкая обёртка над torch.utils.tensorboard.SummaryWriter для эксперимента."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    """Пишет скаляры, изображения, текст и параметры запуска в event-файл TensorBoard.

    Все данные пишутся локально в `log_dir`; просмотр — `tensorboard --logdir runs`.
    """

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

    def log_hparams(self, params: dict) -> None:
        for key, value in params.items():
            self.writer.add_text(f"hparams/{key}", str(value), 0)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        self.writer.add_scalar(tag, float(value), step)

    def log_image(self, tag: str, image, step: int = 0) -> None:
        """image: путь к файлу, PIL.Image или numpy-массив HWC."""
        if isinstance(image, (str, Path)):
            from PIL import Image

            image = Image.open(image)
        if not isinstance(image, np.ndarray):
            image = np.asarray(image)
        self.writer.add_image(tag, image, step, dataformats="HWC")

    def log_figure(self, tag: str, figure, step: int = 0) -> None:
        self.writer.add_figure(tag, figure, step)

    def log_text(self, tag: str, text: str, step: int = 0) -> None:
        self.writer.add_text(tag, text, step)

    def close(self) -> None:
        self.writer.close()

    def __enter__(self) -> "ExperimentLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
