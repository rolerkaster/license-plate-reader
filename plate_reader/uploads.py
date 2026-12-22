"""One-off readings. Uploaded media never becomes a camera or a journal entry."""

import base64
import json
import logging
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Settings
from .plates import PLATE, display_plate
from .preview import Preview
from .proposals import sign_windows, stroke_windows
from .reading import Box, PlateReading
from .tracking import (
    SAME_PLATE_OVERLAP,
    RecognitionBackend,
    overlap,
    plate_center_in_box,
    snapshot_jpeg,
    unambiguous_readings,
    vehicle_snapshot,
)
from .video import video_frames

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_CROP_WIDTH = 1280
MAX_COMPARISON_BYTES = 32 * 1024 * 1024
log = logging.getLogger(__name__)


def media_type(header: bytes | bytearray) -> str | None:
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


def samples(source: Path | bytearray, settings: Settings) -> Generator[tuple[float | None, np.ndarray]]:
    if isinstance(source, Path):
        yield from video_frames(source, settings.analysis_fps)
    else:
        image = cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError
        yield None, image


def frame_readings(image: np.ndarray, models: RecognitionBackend, threshold: float,
                   *, vehicles: list[Box] | None = None) -> list[PlateReading]:
    # A close-up may show the plate but too little of the vehicle for YOLOX.
    height, width = image.shape[:2]
    if vehicles is None:
        vehicles = models.vehicles(image)
    boxes = dict.fromkeys([*vehicles, (0, 0, width, height)])
    readings = []

    def search(box: Box) -> None:
        readings.extend(r for r in models.readings(image, box)
                        if r.score >= threshold and PLATE.fullmatch(r.text))

    for box in boxes:
        search(box)
    if max(width, height) >= 1200:
        for box in [*sign_windows(image), *stroke_windows(image)]:
            if box not in boxes and not any(plate_center_in_box(r, box) for r in readings):
                search(box)
    return unambiguous_readings(readings)


@dataclass(frozen=True)
class VideoCandidate:
    last_seen: float
    count: int
    box: Box


def scan(source: Path | bytearray, models: RecognitionBackend, settings: Settings) -> Generator[str]:
    confirmed = set()
    candidates: dict[str, VideoCandidate] = {}
    frames = 0
    settled: np.ndarray | None = None
    try:
        for seconds, image in samples(source, settings):
            frames += 1
            if (seconds is not None and settled is not None and image.shape == settled.shape
                    and cv2.norm(image, settled, cv2.NORM_INF) == 0):
                yield message(position=seconds, frames=frames)
                continue
            try:
                vehicles = models.vehicles(image)
                readings = frame_readings(image, models, settings.ocr_confidence, vehicles=vehicles)
            except Exception as error:  # noqa: BLE001 — native inference errors must not break the response stream
                log.error("Ошибка распознавания файла (%s)", type(error).__name__)
                yield message(error="Не удалось распознать кадр. Повторите проверку или выберите другой файл.")
                return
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
                jpeg = snapshot_jpeg(image[y:bottom, x:right], max_width=MAX_CROP_WIDTH)
                if jpeg is None:
                    continue
                matches = [box for box in vehicles if plate_center_in_box(reading, box)]
                vehicle = vehicle_snapshot(image, matches[0] if len(matches) == 1 else None, reading.box)
                scene = None
                if seconds is not None:
                    preview = Preview(image, ((reading.box, text),))
                    scene = base64.b64encode(preview.jpeg("economy")).decode("ascii")
                yield message(plate=display_plate(text), seconds=seconds, scene=scene,
                              vehicle=base64.b64encode(vehicle).decode("ascii") if vehicle else None,
                              jpeg=base64.b64encode(jpeg).decode("ascii"))
                confirmed.add(text)
                candidates.pop(text, None)
            if seconds is not None:
                # Only skip exact repeats of a fully checked scene. Pending
                # plates still require independent reads on subsequent frames.
                settled = image if image.nbytes <= MAX_COMPARISON_BYTES and not candidates else None
                yield message(position=seconds, frames=frames)
    except (OSError, ValueError, RuntimeError, cv2.error):
        yield message(error="Не удалось обработать файл. Проверьте формат и кодек.")
        return
    yield message(done=True, frames=frames)
