"""Generate a drawn Russian plate for testing the file tab without a photo dataset."""

from pathlib import Path

import cv2
import numpy as np


def example(text: str = "A323BC77", font: int = cv2.FONT_HERSHEY_DUPLEX) -> np.ndarray:
    frame = np.full((540, 960, 3), 63, np.uint8)
    cv2.rectangle(frame, (130, 34), (830, 500), (102, 111, 118), -1)
    cv2.rectangle(frame, (170, 54), (790, 180), (40, 47, 51), -1)
    for x in (155, 685):
        cv2.rectangle(frame, (x, 209), (x + 120, 254), (38, 45, 177), -1)
    cv2.rectangle(frame, (240, 281), (720, 397), (12, 12, 12), -1)
    cv2.rectangle(frame, (245, 286), (715, 392), (255, 255, 255), -1)
    cv2.line(frame, (584, 288), (584, 391), (0, 0, 0), 3)
    ink = (5, 5, 5)
    for i, character in enumerate(text[:6]):
        size = 2.52 if character.isdigit() else 2.26
        cv2.putText(frame, character, (248 + i * 55, 375), font, size, ink, 5, cv2.LINE_AA)
    x, size = (607, 2.18) if len(text) == 8 else (592, 1.82)
    cv2.putText(frame, text[6:], (x, 351), font, size, ink, 5, cv2.LINE_AA)
    cv2.putText(frame, "RUS", (603, 381), cv2.FONT_HERSHEY_SIMPLEX, .7, ink, 2, cv2.LINE_AA)
    return frame


def generate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    photo = directory / "synthetic.png"
    video = directory / "synthetic.mp4"
    if photo.exists() or video.exists():
        raise FileExistsError(f"В каталоге {directory} уже есть тестовые файлы.")
    image = example()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"mp4v"), 20, (960, 540))
    try:
        if not writer.isOpened():
            raise OSError(f"Не удалось создать видео {video}")
        for i in range(65):
            writer.write(image if i >= 6 else np.zeros_like(image))
    finally:
        writer.release()
    photo.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    print(f"{photo} и {video} · ожидаемый номер А323ВС 77")


if __name__ == "__main__":
    generate(Path("data/demo"))
