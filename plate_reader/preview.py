"""One recent camera image. Full frames and encoded variants stay in memory."""

from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Literal

import cv2
import numpy as np

from .models import Box
from .plates import CYRILLIC, LATIN
from .tracking import PassageReader

TO_LATIN = str.maketrans(CYRILLIC, LATIN)
Quality = Literal["source", "hd", "economy"]
# Bounding box and JPEG quality when the source needs encoding.
PROFILES = {"hd": (1920, 1080, 92), "economy": (960, 540, 84)}


@dataclass(frozen=True)
class Preview:
    frame: np.ndarray
    vehicles: tuple[tuple[Box, str], ...] = ()
    source_jpeg: bytes | None = None
    tag: str = field(default_factory=lambda: f'"{monotonic_ns()}"', init=False)
    _encoded: dict[tuple[Quality, bool], bytes] = field(default_factory=dict, init=False,
                                                      repr=False, compare=False)

    @classmethod
    def capture(cls, frame: np.ndarray, reader: PassageReader, source_jpeg: bytes | None = None) -> "Preview":
        return cls(frame, tuple(
            (track.box, track.candidate.text if track.recorded and track.candidate else "")
            for track in reader.visible
        ), source_jpeg)

    def jpeg(self, quality: Quality = "hd", *, overlay: bool = True) -> bytes:
        annotate = overlay and bool(self.vehicles)
        key = quality, annotate
        if key not in self._encoded:
            self._encoded[key] = self._encode(quality, annotate)
        return self._encoded[key]

    def _encode(self, quality: Quality, annotate: bool) -> bytes:
        height, width = self.frame.shape[:2]
        max_width, max_height, compression = PROFILES.get(quality, (width, height, 96))
        scale = min(max_width / width, max_height / height, 1)
        if scale == 1 and not annotate and self.source_jpeg is not None and quality != "economy":
            return self.source_jpeg
        if scale < 1:
            image = cv2.resize(self.frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        else:
            image = self.frame.copy() if annotate else self.frame
        if annotate:
            self._draw(image, scale)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, compression])[1].tobytes()

    def _draw(self, image: np.ndarray, scale: float) -> None:
        for box, plate in self.vehicles:
            x, y, right, bottom = (round(value * scale) for value in box)
            color = (110, 231, 82) if plate else (48, 194, 255)
            cv2.rectangle(image, (x, y), (right, bottom), color, 2)
            if plate:
                label = plate.translate(TO_LATIN)
                w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0][0]
                left, top = min(x, max(0, image.shape[1] - w - 12)), max(y - 28, 0)
                cv2.rectangle(image, (left, top), (left + w + 12, top + 28), color, -1)
                cv2.putText(image, label, (left + 6, top + 21), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (12, 35, 29), 2, cv2.LINE_AA)
