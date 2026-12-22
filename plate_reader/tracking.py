from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import hypot
from typing import Protocol

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import Camera, Settings
from .focus import CameraFocus
from .plates import PLATE
from .proposals import stroke_windows
from .reading import Box, PlateReading

STATIONARY_OVERLAP = 0.85
RECONNECT_WINDOW = 60
SAME_PLATE_OVERLAP = 0.4
STATIONARY_PLATE_OVERLAP = 0.65


class RecognitionBackend(Protocol):
    def vehicles(self, frame: np.ndarray) -> list[Box]: ...

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        """Return readings with normalized plate text."""
        ...


@dataclass(frozen=True)
class Recognition:
    camera_id: str
    camera_name: str
    plate: str
    appeared_at: float | None
    read_at: float
    snapshot: bytes
    vehicle_snapshot: bytes | None = None


@dataclass
class Candidate:
    text: str
    count: int
    last_seen: float
    snapshot_rank: float
    snapshot: bytes
    vehicle_snapshot: bytes | None


def snapshot_rank(crop: np.ndarray, confidence: float) -> float:
    """Prefer better resolved strokes for equally credible views of the same text."""
    # Compare horizontal detail on a common scale. This never contributes
    # to recognition confidence and can only bridge a gap of up to 0.04.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sample = cv2.resize(gray, (160, 36), interpolation=cv2.INTER_AREA)
    contrast = float(cv2.absdiff(sample[:, 1:], sample[:, :-1]).mean())
    detail = min(1.0, contrast / 20) * min(1.0, crop.shape[1] / 160)
    return confidence + .04 * detail


def snapshot_jpeg(crop: np.ndarray, *, max_width: int | None = None, quality: int = 96) -> bytes | None:
    """Encode the original pixels used for operator review, before OCR processing."""
    height, width = crop.shape[:2]
    if max_width and width > max_width:
        size = (max_width, max(1, round(max_width * height / width)))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    ok, image = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return image.tobytes() if ok else None


def vehicle_snapshot(frame: np.ndarray, vehicle: Box | None, plate: Box) -> bytes | None:
    """Include the whole detection or a wide view around an isolated plate."""
    if vehicle is None:
        # A distant plate can be a tiny part of a busy frame. Keep more space
        # above the plate for the body, without selecting a neighbouring car.
        x, y, right, bottom = plate
        unit = right - x
        left, top = x - 5 * unit, y - 5 * unit
        right, bottom = right + 5 * unit, bottom + 2 * unit
    else:
        x, y, right, bottom = vehicle
        margin = max(4, round(.08 * max(right - x, bottom - y)))
        left, top = x - margin, y - margin
        right, bottom = right + margin, bottom + margin
    crop = frame[max(0, top):bottom, max(0, left):right]
    return snapshot_jpeg(crop, max_width=1280, quality=88)


@dataclass(frozen=True)
class ConfirmedPosition:
    box: Box
    text: str
    seen_at: float


def correlation(reference: np.ndarray, current: np.ndarray) -> float:
    # A flat patch has no identifying detail, even if OpenCV returns a perfect match.
    if not reference.size or cv2.meanStdDev(reference)[1][0, 0] < 12:
        return 0
    return float(cv2.matchTemplate(current, reference, cv2.TM_CCOEFF_NORMED)[0, 0])


@dataclass(frozen=True, eq=False)
class PlatePatch:
    """A small in-memory reference for checking a stationary sign between analyses."""

    box: Box
    gray: np.ndarray

    @staticmethod
    def sample(frame: np.ndarray, box: Box) -> np.ndarray:
        x, y, right, bottom = box
        crop = frame[y:bottom, x:right]
        if crop.shape[1] > 120:
            crop = cv2.resize(crop, (120, 32), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    def aligned(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Allow small camera vibrations without searching outside this patch."""
        current = self.sample(frame, self.box)
        margin = min(2, min(self.gray.shape) // 6)
        if not margin:
            return self.gray, current
        ref = self.gray[margin:-margin, margin:-margin]
        scores = cv2.matchTemplate(current, ref, cv2.TM_CCOEFF_NORMED)
        x, y = cv2.minMaxLoc(scores)[3]
        return ref, current[y:y + ref.shape[0], x:x + ref.shape[1]]

    def matches(self, frame: np.ndarray) -> bool:
        return min(self.part_scores(self.gray, self.sample(frame, self.box))) >= .97

    @staticmethod
    def part_scores(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
        # Compare the region separately so the rest of the sign cannot mask its change.
        split = round(.7 * reference.shape[1])
        return (correlation(reference[:, :split], current[:, :split]),
                correlation(reference[:, split:], current[:, split:]))


@dataclass(frozen=True)
class StationaryPassage:
    """Visual evidence for a saved passage, independent of detector track IDs."""

    text: str
    sign: PlatePatch
    vehicle: PlatePatch | None

    def vehicle_matches(self, frame: np.ndarray) -> bool:
        body = self.vehicle
        return body is not None and correlation(body.gray, body.sample(frame, body.box)) >= .97

    def likely_misread(self, frame: np.ndarray, text: str) -> bool:
        if len(text) != len(self.text) or sum(a != b for a, b in zip(text, self.text)) != 1:
            return False
        number, region = self.sign.part_scores(*self.sign.aligned(frame))
        # Blur affects the entire sign. A local change may be a real new digit.
        if abs(number - region) > .06:
            return False
        threshold = .88 if self.vehicle_matches(frame) else .93
        return min(number, region) >= threshold

    def present(self, frame: np.ndarray, *, after_outage: bool = False) -> bool:
        # Compare fixed camera coordinates, never a fresh detector crop.
        if after_outage:
            # After a long disconnection a similar outline alone is not evidence
            # of continuity. Check the sign AND the vehicle when both are available.
            if self.vehicle is None:
                return min(self.sign.part_scores(*self.sign.aligned(frame))) >= .93
            body = self.vehicle
            return (correlation(body.gray, body.sample(frame, body.box)) >= .90
                    and correlation(*self.sign.aligned(frame)) >= .85)
        return self.vehicle_matches(frame) or correlation(*self.sign.aligned(frame)) >= .85


@dataclass
class Track:
    box: Box
    last_seen: float
    appeared_at: float | None
    velocity: tuple[float, float] = (0, 0)
    candidate: Candidate | None = None
    recorded: bool = False
    last_recorded_plate: str | None = None
    prior_confirmation: ConfirmedPosition | None = None
    plate_only: bool = False
    confirmed_patch: PlatePatch | None = None

    def update(self, box: Box, frame_time: float) -> None:
        delta = max(0.001, frame_time - self.last_seen)
        x, y = center(box)
        old_x, old_y = center(self.box)
        self.velocity = ((x - old_x) / delta, (y - old_y) / delta)
        self.box = box
        self.last_seen = frame_time
        if self.prior_confirmation and overlap(self.prior_confirmation.box, box) < STATIONARY_OVERLAP:
            self.prior_confirmation = None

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


def unambiguous_readings(readings: list[PlateReading]) -> list[PlateReading]:
    """Reject conflicting crops of the same sign before selecting the clearest reading."""
    best: dict[str, PlateReading] = {}
    for reading in readings:
        if any(other.text != reading.text and overlap(reading.box, other.box) >= SAME_PLATE_OVERLAP
               for other in readings):
            continue
        if reading.text not in best or reading.score > best[reading.text].score:
            best[reading.text] = reading
    return list(best.values())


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


def substantially_encloses(outer: Box, inner: Box) -> bool:
    left, top, right, bottom = outer
    x1, y1, x2, y2 = inner
    return left <= x1 and top <= y1 and right >= x2 and bottom >= y2 and overlap(outer, inner) <= 0.75


class PassageTracker:
    def __init__(self, occlusion_seconds: float):
        self.occlusion_seconds = occlusion_seconds
        self.tracks: list[Track] = []
        self.previous_time: float | None = None

    def update(self, boxes: list[Box], frame_time: float, appeared_at: float,
               width: int, height: int,
               read_plate: Callable[[Box], PlateReading | None], isolated: set[Box]) -> list[Track]:
        self.tracks = [track for track in self.tracks
                       if frame_time - track.last_seen <= self.occlusion_seconds]
        visible: list[Track] = []
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()
        if self.tracks and boxes:
            scores = np.array([[similarity(track, box, frame_time) for box in boxes]
                               for track in self.tracks])
            scores[scores < 0.19] = 0
            self._resolve_enclosures(scores, boxes, read_plate)
            # A plate and the whole car have very different areas. Match known
            # plates by identity and location before assigning the remaining boxes.
            for i, track in enumerate(self.tracks):
                for j, box in enumerate(boxes):
                    if track.plate_only == (box in isolated):
                        continue
                    reading = read_plate(box)
                    # Compare both plate positions to the larger vehicle outline.
                    sign, car = (track.box, box) if track.plate_only else (box, track.box)
                    scores[i, j] = float(bool(reading and track.candidate
                                              and reading.text == track.candidate.text
                                              and center_inside(sign, car)))
            self._match_first_readings(scores, boxes, isolated)
            previous, current = linear_sum_assignment(scores, maximize=True)
            for track_index, box_index in zip(previous, current):
                if scores[track_index, box_index] > 0:
                    track = self.tracks[track_index]
                    track.update(boxes[box_index], frame_time)
                    if track.plate_only != (track.box in isolated):
                        track.plate_only = not track.plate_only
                        track.velocity = (0, 0)
                    visible.append(track)
                    matched_tracks.add(track_index)
                    matched_boxes.add(box_index)
        self.tracks = [track for index, track in enumerate(self.tracks)
                       if index in matched_tracks or not track.leaving(width, height)]
        for index, box in enumerate(boxes):
            if index not in matched_boxes:
                arrival = None if self.previous_time is None or box in isolated else appeared_at
                track = Track(box, frame_time, arrival, plate_only=box in isolated)
                self.tracks.append(track)
                visible.append(track)
        self.previous_time = frame_time
        return visible

    def _match_first_readings(self, scores: np.ndarray, boxes: list[Box], isolated: set[Box]) -> None:
        """Carry arrival time when one unread car becomes one isolated plate."""
        for j, sign in enumerate(boxes):
            if sign not in isolated or scores[:, j].any():
                continue
            owners = [(i, t) for i, t in enumerate(self.tracks)
                      if not t.plate_only and center_inside(sign, t.box)]
            if len(owners) != 1:
                continue
            i, track = owners[0]
            if (track.candidate is None and track.last_seen == self.previous_time and not scores[i].any()
                    and sum(center_inside(other, track.box) for other in isolated) == 1):
                scores[i, j] = 1

    def _resolve_enclosures(self, scores: np.ndarray, boxes: list[Box],
                            read_plate: Callable[[Box], PlateReading | None]) -> None:
        best_geometry = scores.max(axis=1)
        for box_index, box in enumerate(boxes):
            column = scores[:, box_index]
            enclosed = [index for index in column.nonzero()[0]
                        if substantially_encloses(box, self.tracks[index].box)]
            if not enclosed:
                continue
            reading = read_plate(box)
            if reading is None:
                # Preserve the enclosed tracks while the foreground plate remains unreadable.
                column[enclosed] = 0
                continue
            best_recorded_score = max((score for index, score in enumerate(column)
                                       if self.tracks[index].recorded and index not in enclosed), default=0)
            for index in enclosed:
                track = self.tracks[index]
                if track.candidate is not None and reading.text == track.candidate.text:
                    # Let plate identity reclaim a track from a provisional detection.
                    if column[index] >= best_recorded_score and column[index] >= best_geometry[index]:
                        column[index] += 1
                elif not plate_center_in_box(reading, track.box):
                    column[index] = 0


def center_inside(inner: Box, box: Box) -> bool:
    x, y = center(inner)
    left, top, right, bottom = box
    return left <= x < right and top <= y < bottom


def plate_center_in_box(reading: PlateReading, box: Box) -> bool:
    return center_inside(reading.box, box)


class PassageReader:
    def __init__(self, camera: Camera, models: RecognitionBackend, settings: Settings, *,
                 focus: CameraFocus | None = None):
        self.camera = camera
        self.models = models
        self.settings = settings
        self.focus = focus
        self.reset()

    def reset(self) -> None:
        self.tracker = PassageTracker(self.settings.occlusion_seconds)
        self.stationary: list[StationaryPassage] = []
        self.visible: list[Track] = []
        self.previous_time: float | None = None
        self.previous_size: tuple[int, int] | None = None
        self.connection: int | None = None

    def _resume(self, frame_time: float, frame: np.ndarray, connection: int | None) -> list[ConfirmedPosition]:
        """A missing interval can preserve a confirmed identity, never an OCR vote."""
        positions = []
        size = (frame.shape[1], frame.shape[0])
        after_outage = False
        if self.previous_time is not None:
            gap = frame_time - self.previous_time
            reconnected = connection != self.connection
            if size != self.previous_size or gap < 0:
                self.reset()
            elif reconnected or gap > self.settings.occlusion_seconds:
                limit = RECONNECT_WINDOW if reconnected else self.settings.stream_timeout_seconds
                for track in self.visible:
                    position = track.prior_confirmation
                    if track.last_recorded_plate:
                        position = ConfirmedPosition(track.box, track.last_recorded_plate, track.last_seen)
                    if position and frame_time - position.seen_at <= limit:
                        positions.append(position)
                self.tracker = PassageTracker(self.settings.occlusion_seconds)
                after_outage = gap > limit
        self.stationary = [item for item in self.stationary if item.present(frame, after_outage=after_outage)]
        self.previous_time = frame_time
        self.previous_size = size
        self.connection = connection
        return positions

    def _remember(self, track: Track, frame: np.ndarray, reading: PlateReading) -> None:
        sign = PlatePatch(reading.box, PlatePatch.sample(frame, reading.box))
        track.confirmed_patch = sign
        track.recorded = True
        track.last_recorded_plate = reading.text
        track.prior_confirmation = None
        vehicle = None if track.plate_only else PlatePatch(track.box, PlatePatch.sample(frame, track.box))
        self.stationary = [item for item in self.stationary
                           if overlap(item.sign.box, sign.box) < STATIONARY_PLATE_OVERLAP]
        self.stationary.append(StationaryPassage(reading.text, sign, vehicle))

    def _stationary_at(self, box: Box) -> StationaryPassage | None:
        signs = [item for item in self.stationary
                 if overlap(item.sign.box, box) >= STATIONARY_PLATE_OVERLAP]
        return signs[0] if len(signs) == 1 else None

    def detect_vehicles(self, frame: np.ndarray) -> list[Box]:
        boxes = self.models.vehicles(frame)
        area = self.focus.get(self.camera.id) if self.focus else None
        if area is None:
            return boxes
        height, width = frame.shape[:2]
        left, top, right, bottom = area.pixels(width, height)
        if right - left < 12 or bottom - top < 12 or (left, top, right, bottom) == (0, 0, width, height):
            return boxes
        # Keep whole-frame tracks intact. The same car can be detected twice,
        # sometimes clipped at a crop edge, which would make its plate ambiguous.
        clipped = [(max(left, x1), max(top, y1), min(right, x2), min(bottom, y2))
                   for x1, y1, x2, y2 in boxes
                   if x1 < right and y1 < bottom and x2 > left and y2 > top]
        expanded = list(boxes)
        for x1, y1, x2, y2 in self.models.vehicles(frame[top:bottom, left:right]):
            candidate = (left + x1, top + y1, left + x2, top + y2)
            if not any(overlap(box, candidate) >= 0.4 for box in clipped) and not any(
                       substantially_encloses(box, candidate)
                       or substantially_encloses(candidate, box) for box in boxes):
                expanded.append(candidate)
        return expanded

    def process(self, frame: np.ndarray, frame_time: float, appeared_at: float,
                read_clock: Callable[[], float], save: Callable[[Recognition], None], *,
                connection: int | None = None) -> int:
        height, width = frame.shape[:2]
        boxes = self.detect_vehicles(frame)
        proposals = []
        for window in stroke_windows(frame):
            cx, cy = center(window)
            if any(x <= cx < right and y <= cy < bottom for x, y, right, bottom in boxes):
                continue
            for reading in self.models.readings(frame, window):
                if (reading.score >= self.settings.ocr_confidence and PLATE.fullmatch(reading.text)
                        and plate_center_in_box(reading, window)
                        and not any(plate_center_in_box(reading, box) for box in boxes)):
                    proposals.append(reading)
        isolated = {r.box: r for r in unambiguous_readings(proposals)}

        @cache
        def read_plate(box: Box) -> PlateReading | None:
            if box in isolated:
                return isolated[box]
            matching = [
                reading for reading in self.models.readings(frame, box)
                if reading.score >= self.settings.ocr_confidence
                and PLATE.fullmatch(reading.text)
                and [vehicle for vehicle in boxes if plate_center_in_box(reading, vehicle)] == [box]
            ]
            if not matching or len({reading.text for reading in matching}) > 1:
                return None
            return max(matching, key=lambda match: match.score)

        # Slow inference can skip frames even though capture never stopped.
        # Only carry a recent vote to a uniquely matching stationary box.
        slow = (connection is not None and connection == self.connection
                and self.previous_size == (width, height) and self.previous_time is not None
                and self.settings.occlusion_seconds < frame_time - self.previous_time <= 2)
        pending = [t for t in self.visible if t.candidate and not t.recorded] if slow else []
        before_gap = self._resume(frame_time, frame, connection)
        self.visible = self.tracker.update([*boxes, *isolated], frame_time, appeared_at, width, height,
                                           read_plate, set(isolated))
        saved = 0
        for track in self.visible:
            if (track.recorded and not track.plate_only and track.confirmed_patch
                    and track.confirmed_patch.matches(frame)):
                continue
            reading = read_plate(track.box)
            stationary = self._stationary_at(reading.box) if reading else None
            if reading and stationary and stationary.likely_misread(frame, reading.text):
                # Hide a disputed label without starting a replacement's clock.
                track.confirmed_patch = None
                if not track.recorded:
                    track.candidate = None
                continue
            if track.recorded:
                if not reading or not track.candidate:
                    # Keep the journal identity through an occlusion, but never
                    # put the old label on a different, unreadable car.
                    track.confirmed_patch = None
                    continue
                if reading.text == track.candidate.text:
                    self._remember(track, frame, reading)
                    continue
                # Another sign can occupy the same pixels between sparse frames.
                # Hide the old label but avoid a duplicate after a single misread.
                track.recorded = False
                track.confirmed_patch = None
                track.appeared_at = None if track.plate_only else appeared_at
            matches = [item for item in before_gap if overlap(item.box, track.box) >= STATIONARY_OVERLAP]
            if len(matches) == 1:
                track.prior_confirmation = matches[0]
            if reading is None:
                continue
            if pending:
                same = [t for t in pending if overlap(t.box, track.box) >= STATIONARY_OVERLAP
                        and t.candidate.text == reading.text]
                if len(same) == 1:
                    track.candidate = same[0].candidate
                    track.appeared_at = same[0].appeared_at
            candidate = track.candidate
            if candidate and (candidate.text != reading.text or frame_time - candidate.last_seen > 2):
                candidate = None
            x1, y1, x2, y2 = reading.box
            crop = frame[y1:y2, x1:x2]
            rank = snapshot_rank(crop, reading.score)
            if candidate is None or rank > candidate.snapshot_rank:
                snapshot = snapshot_jpeg(crop)
                if snapshot is None:
                    continue
                vehicle = None if track.plate_only else track.box
                car = vehicle_snapshot(frame, vehicle, reading.box)
                candidate = Candidate(reading.text, candidate.count if candidate else 0,
                                      frame_time, rank, snapshot, car)
                track.candidate = candidate
            candidate.count += 1
            candidate.last_seen = frame_time
            if candidate.count < self.settings.confirmation_frames:
                continue
            same_sign = stationary and stationary.text == reading.text
            resumed = track.prior_confirmation and candidate.text == track.prior_confirmation.text
            if not (same_sign or resumed or candidate.text == track.last_recorded_plate):
                save(Recognition(self.camera.id, self.camera.name, candidate.text, track.appeared_at,
                                 read_clock(), candidate.snapshot, candidate.vehicle_snapshot))
                saved += 1
            self._remember(track, frame, reading)
        return saved
