"""One-off readings. Uploaded media never becomes a camera or a journal entry."""

import base64
import json
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .plates import PLATE, display_plate
from .preview import Preview
from .proposals import sign_windows
from .reading import Box, PlateReading
from .tracking import RecognitionBackend, overlap, plate_center_in_box
from .video import video_frames

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
SAME_PLATE_OVERLAP = 0.4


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


def frame_readings(image: np.ndarray, models: RecognitionBackend, threshold: float) -> list[PlateReading]:
    # A close-up may show the plate but too little of the vehicle for YOLOX.
    height, width = image.shape[:2]
    boxes = dict.fromkeys([*models.vehicles(image), (0, 0, width, height)])
    readings = []

    def search(box: Box) -> None:
        readings.extend(r for r in models.readings(image, box)
                        if r.score >= threshold and PLATE.fullmatch(r.text))

    for box in boxes:
        search(box)
    if max(width, height) >= 1200:
        for box in sign_windows(image):
            if box not in boxes and not any(plate_center_in_box(r, box) for r in readings):
                search(box)
    best: dict[str, PlateReading] = {}
    for reading in readings:
        # A vehicle crop and the full scene can disagree on the same physical
        # plate. Neither text is safe to show, even if one has a higher score.
        if any(other.text != reading.text and overlap(reading.box, other.box) >= SAME_PLATE_OVERLAP
               for other in readings):
            continue
        if reading.text not in best or reading.score > best[reading.text].score:
            best[reading.text] = reading
    return list(best.values())


@dataclass(frozen=True)
class VideoCandidate:
    last_seen: float
    count: int
    box: Box


def scan(path: Path, kind: str, models: RecognitionBackend, settings: Settings) -> Generator[str]:
    confirmed = set()
    candidates: dict[str, VideoCandidate] = {}
    frames = 0
    try:
        for seconds, image in samples(path, kind, settings):
            frames += 1
            readings = frame_readings(image, models, settings.ocr_confidence)
            if seconds is not None:
                candidates = {
                    text: candidate for text, candidate in candidates.items()
                    if seconds - candidate.last_seen <= 2
                    and not any(r.text != text and overlap(r.box, candidate.box) >= SAME_PLATE_OVERLAP
                                for r in readings)
                }
            for reading in readings:
                text = reading.text
                if text in confirmed:
                    continue
                if seconds is not None:
                    count = candidates[text].count + 1 if text in candidates else 1
                    if count < settings.confirmation_frames:
                        candidates[text] = VideoCandidate(seconds, count, reading.box)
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
