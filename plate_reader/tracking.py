from collections.abc import Callable
from dataclasses import dataclass
from math import hypot
from typing import Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Camera, Settings
from .models import Box, PlateReading
from .plates import supported_plate


class RecognitionBackend(Protocol):
    def vehicles(self, frame: np.ndarray) -> list[Box]: ...

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]: ...


@dataclass(frozen=True)
class Recognition:
    camera_id: str
    camera_name: str
    plate: str
    appeared_at: float | None
    read_at: float
    snapshot: bytes


@dataclass
class Candidate:
    text: str
    count: int
    last_seen: float
    score: float
    snapshot: bytes


@dataclass
class Track:
    box: Box
    last_seen: float
    appeared_at: float | None
    velocity: tuple[float, float] = (0, 0)
    candidate: Candidate | None = None
    recorded: bool = False

    def update(self, box: Box, frame_time: float) -> None:
        delta = max(0.001, frame_time - self.last_seen)
        x, y = center(box)
        old_x, old_y = center(self.box)
        self.velocity = ((x - old_x) / delta, (y - old_y) / delta)
        self.box = box
        self.last_seen = frame_time

    def leaving(self, width: int, height: int) -> bool:
        x1, y1, x2, y2 = self.box
        vx, vy = self.velocity
        margin = max(3, min(width, height) * 0.015)
        return (x1 <= margin and vx < -10 or x2 >= width - margin and vx > 10
                or y1 <= margin and vy < -10 or y2 >= height - margin and vy > 10)


def center(box: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2


def overlap(first, second) -> float:
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union else 0


def similarity(track: Track, box: Box, frame_time: float) -> float:
    x1, y1, x2, y2 = track.box
    previous_area = (x2 - x1) * (y2 - y1)
    current_area = (box[2] - box[0]) * (box[3] - box[1])
    if min(previous_area, current_area) < 0.4 * max(previous_area, current_area):
        return 0
    vx, vy = track.velocity
    delta = min(0.4, frame_time - track.last_seen)
    dx, dy = vx * delta, vy * delta
    predicted = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
    actual_overlap = overlap(track.box, box)
    predicted_overlap = overlap(predicted, box)
    # Keep a stationary match possible when an intervening object hides the car.
    x, y = center(track.box)
    new_x, new_y = center(box)
    distance = hypot(x - new_x, y - new_y) / max(1, hypot(x2 - x1, y2 - y1))
    proximity = max(0, 1 - distance / 0.45) * 0.25
    return max(actual_overlap * 0.95, predicted_overlap, proximity)


class PassageTracker:
    def __init__(self, occlusion_seconds: float):
        self.occlusion_seconds = occlusion_seconds
        self.tracks: list[Track] = []
        self.first_frame = True

    def update(self, boxes: list[Box], frame_time: float, appeared_at: float,
               width: int, height: int) -> list[Track]:
        self.tracks = [track for track in self.tracks
                       if frame_time - track.last_seen <= self.occlusion_seconds]
        visible: list[Track] = []
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        if self.tracks and boxes:
            scores = np.array([[similarity(track, box, frame_time) for box in boxes]
                               for track in self.tracks])
            scores[scores < 0.19] = 0
            previous, current = linear_sum_assignment(scores, maximize=True)
            for track_index, box_index in zip(previous, current):
                if scores[track_index, box_index] > 0:
                    track = self.tracks[track_index]
                    track.update(boxes[box_index], frame_time)
                    visible.append(track)
                    matched_tracks.add(track_index)
                    matched_boxes.add(box_index)
        self.tracks = [track for index, track in enumerate(self.tracks)
                       if index in matched_tracks or not track.leaving(width, height)]
        for index, box in enumerate(boxes):
            if index not in matched_boxes:
                track = Track(box, frame_time, None if self.first_frame else appeared_at)
                self.tracks.append(track)
                visible.append(track)
        self.first_frame = False
        return visible


def plate_belongs_to(reading: PlateReading, track: Track, visible: list[Track]) -> bool:
    x, y = center(reading.box)
    containing = [car for car in visible if car.box[0] <= x < car.box[2]
                  and car.box[1] <= y < car.box[3]]
    return len(containing) == 1 and containing[0] is track


class PassageReader:
    def __init__(self, camera: Camera, models: RecognitionBackend, settings: Settings):
        self.camera = camera
        self.models = models
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.tracker = PassageTracker(self.settings.occlusion_seconds)

    def process(self, frame: np.ndarray, frame_time: float, appeared_at: float,
                read_clock: Callable[[], float], save: Callable[[Recognition], None]) -> int:
        height, width = frame.shape[:2]
        visible = self.tracker.update(self.models.vehicles(frame), frame_time, appeared_at, width, height)
        saved = 0
        for track in visible:
            if track.recorded:
                continue
            matching = []
            for reading in self.models.readings(frame, track.box):
                if (reading.score >= self.settings.ocr_confidence
                        and (plate := supported_plate(reading.text))
                        and plate_belongs_to(reading, track, visible)):
                    matching.append(PlateReading(plate, reading.box, reading.score))
            if not matching or len({reading.text for reading in matching}) > 1:
                continue
            reading = max(matching, key=lambda match: match.score)
            candidate = track.candidate
            if candidate and (candidate.text != reading.text or frame_time - candidate.last_seen > 2):
                candidate = None
            if candidate is None or reading.score > candidate.score:
                x1, y1, x2, y2 = reading.box
                ok, image = cv2.imencode(".jpg", frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    continue
                candidate = Candidate(reading.text, candidate.count if candidate else 0,
                                      frame_time, reading.score, image.tobytes())
                track.candidate = candidate
            candidate.count += 1
            candidate.last_seen = frame_time
            if candidate.count >= self.settings.confirmation_frames:
                save(Recognition(self.camera.id, self.camera.name, candidate.text, track.appeared_at,
                                 read_clock(), candidate.snapshot))
                track.recorded = True
                saved += 1
        return saved
