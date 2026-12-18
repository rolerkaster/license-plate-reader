"""A single processed frame per camera, with no full-frame storage on disk."""

from dataclasses import dataclass, field
from functools import cached_property
from time import monotonic_ns

import cv2
import numpy as np

from .models import Box
from .plates import CYRILLIC, LATIN
from .tracking import PassageReader

TO_LATIN = str.maketrans(CYRILLIC, LATIN)


@dataclass(frozen=True)
class Preview:
    frame: np.ndarray
    vehicles: tuple[tuple[Box, str], ...] = ()
    tag: str = field(default_factory=lambda: f'"{monotonic_ns()}"', init=False)

    @classmethod
    def capture(cls, frame: np.ndarray, reader: PassageReader) -> "Preview":
        return cls(frame, tuple(
            (track.box, track.candidate.text if track.recorded and track.candidate else "")
            for track in reader.visible
        ))

    def jpeg(self) -> bytes:
        return self._jpeg

    @cached_property
    def _jpeg(self) -> bytes:
        height, width = self.frame.shape[:2]
        scale = min(960 / width, 540 / height, 1)
        image = cv2.resize(self.frame, (max(1, round(width * scale)), max(1, round(height * scale))))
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
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()
