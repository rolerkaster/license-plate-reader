"""One-off readings. Uploaded media never becomes a camera or a journal entry."""

import base64
import json
from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .plates import PLATE, display_plate
from .preview import Preview
from .tracking import RecognitionBackend
from .video import video_frames

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def media_type(path: Path) -> str | None:
    with path.open("rb") as source:
        header = source.read(16)
    if header.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"BM")):
        return "photo"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return "photo"
    if (header[4:8] in (b"ftyp", b"moov", b"mdat") or header.startswith(b"\x1a\x45\xdf\xa3")
            or header.startswith(b"RIFF") and header[8:12] == b"AVI "):
        return "video"
    return None


def message(**fields) -> str:
    return json.dumps(fields, ensure_ascii=False) + "\n"


def samples(path: Path, kind: str, settings: Settings) -> Generator[tuple[float | None, np.ndarray]]:
    if kind == "video":
        yield from video_frames(path, settings.analysis_fps)
    else:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError
        yield None, image


def scan(path: Path, kind: str, models: RecognitionBackend, settings: Settings) -> Generator[str]:
    confirmed = set()
    candidates = {}
    frames = 0
    try:
        for seconds, image in samples(path, kind, settings):
            frames += 1
            height, width = image.shape[:2]
            # A close-up may show the plate but too little of the vehicle for YOLOX.
            boxes = dict.fromkeys([*models.vehicles(image), (0, 0, width, height)])
            best = {}
            for box in boxes:
                for reading in models.readings(image, box):
                    text = reading.text
                    if (text in confirmed or reading.score < settings.ocr_confidence
                            or not PLATE.fullmatch(text)):
                        continue
                    if text not in best or reading.score > best[text].score:
                        best[text] = reading

            # Different crops of the same frame are never independent confirmations.
            if seconds is not None:
                candidates = {key: value for key, value in candidates.items() if seconds - value[0] <= 2}
            for text, reading in best.items():
                _, count = candidates.get(text, (seconds, 0))
                if seconds is not None and count + 1 < settings.confirmation_frames:
                    candidates[text] = seconds, count + 1
                    continue
                x, y, right, bottom = reading.box
                crop = image[y:bottom, x:right]
                if crop.shape[1] > 640:
                    crop = cv2.resize(crop, (640, max(1, round(640 * crop.shape[0] / crop.shape[1]))))
                jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
                scene = None
                if seconds is not None:
                    preview = Preview(image, ((reading.box, text),))
                    scene = base64.b64encode(preview.jpeg("economy")).decode("ascii")
                yield message(plate=display_plate(text), seconds=seconds, scene=scene,
                              jpeg=base64.b64encode(jpeg).decode("ascii"))
                confirmed.add(text)
            if seconds is not None:
                yield message(position=seconds, frames=frames)
    except (OSError, ValueError, RuntimeError, cv2.error):
        yield message(error="Не удалось обработать файл. Проверьте формат и кодек.")
        return
    yield message(done=True, frames=frames)
