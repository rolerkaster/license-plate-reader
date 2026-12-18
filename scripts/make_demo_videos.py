"""Generate two labelled video fixtures from local photos. No model predictions are used."""

import csv
from pathlib import Path

import cv2
import numpy as np

SOURCE = Path("data/assessment/2026-12-16/release")
OUTPUT = Path("data/demo")
FPS = 12
WIDTH, HEIGHT = 1280, 720


def make_clip(name: str, photos: list[str], labels: dict[str, str]) -> None:
    path = OUTPUT / f"{name}.mp4"
    if path.exists() or path.with_suffix(".csv").exists():
        raise FileExistsError(f"Файлы {name} уже существуют в {OUTPUT}.")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise OSError(f"Не удалось создать {path}")
    rows = []
    background = np.full((HEIGHT, WIDTH, 3), (42, 38, 29), np.uint8)
    try:
        for index, filename in enumerate(photos):
            image = cv2.imread(str(SOURCE / "demo-photos" / filename))
            if image is None:
                raise OSError(f"Нет фотографии {filename}")
            height, width = image.shape[:2]
            scale = min(WIDTH / width, HEIGHT / height)
            # Separate scenes by more than the default tracking timeout.
            for _ in range(2 * FPS):
                writer.write(background)
            for tick in range(4 * FPS):
                factor = scale * (0.88 + 0.12 * tick / (4 * FPS))
                w, h = round(width * factor), round(height * factor)
                x, y = (WIDTH - w) // 2, (HEIGHT - h) // 2
                frame = background.copy()
                frame[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
            rows.append((index * 6 + 2, index * 6 + 6, labels[filename]))
    finally:
        writer.release()
    with path.with_suffix(".csv").open("x", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([("start_s", "end_s", "plate"), *rows])
    print(path)


if __name__ == "__main__":
    with (SOURCE / "blind/after/sample.csv").open(encoding="utf-8-sig") as file:
        labels = {Path(row["file"]).name: row["plate"] for row in csv.DictReader(file)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    make_clip("photos-1", ["1242.jpg", "13435.jpg", "13727.jpg"], labels)
    make_clip("photos-2", ["13559.jpg", "16089.jpg", "16493.jpg"], labels)
