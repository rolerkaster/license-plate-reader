"""Confidence checks and image preprocessing for a detected Russian plate."""

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from fast_alpr import BaseOCR, OcrResult

from .perspective import has_three_region_digits, rectify_plate
from .plates import normalize, supported_plate

Box = tuple[int, int, int, int]
HYBRID_CONFIDENCE = 0.90
REGION_WARNING_CONFIDENCE = 0.80
SMALL_PLATE_WIDTH = 120
CROSS_CHECK_WIDTH = 64


@dataclass(frozen=True)
class PlateReading:
    text: str
    box: Box
    score: float


def tilted_single_line(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if width < 1.25 * height:
        return False

    # A tilted plate occupies a taller axis-aligned box. Estimate the vertical
    # rise from long edges before applying the same single-line aspect ratio.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return False
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    dx, dy = x2 - x1, y2 - y1
    long_edges = (abs(dx) > 0.35 * width) & (abs(dy) < abs(dx))
    if not long_edges.any():
        return False
    slope = np.median(dy[long_edges] / dx[long_edges])
    corrected_height = height - width * abs(slope)
    return 0.12 * width <= corrected_height <= width / 2.1


def confidence(result: OcrResult, length: int) -> float:
    score = result.confidence
    if isinstance(score, list):
        return min(score[:length]) if len(score) >= length else 0
    return score


def confident_reading(result: OcrResult | None, box: Box, threshold: float) -> PlateReading | None:
    if result is None or not (plate := supported_plate(result.text)):
        return None
    score = confidence(result, len(plate))
    return PlateReading(plate, box, score) if score >= threshold else None


def enhance_crop(crop: np.ndarray) -> np.ndarray | None:
    """Increase local legibility without modifying the source or adding glyphs."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    low, high = np.percentile(gray, (3, 96))
    if high - low < 16:  # Do not stretch nearly uniform noise into characters.
        return None
    lut = np.clip((np.arange(256) - low) * 240 / (high - low) + 8, 0, 255).astype(np.uint8)
    enhanced = cv2.LUT(gray, lut)
    if crop.shape[1] < 200:
        height = max(1, round(200 * crop.shape[0] / crop.shape[1]))
        enhanced = cv2.resize(enhanced, (200, height), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def plate_crops(frame: np.ndarray, box: Box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, right, bottom = box
    height, width = bottom - y, right - x
    margin = round(height * 0.15)
    dx, dy = round(width * 0.02), round(height * 0.08)
    return (frame[y:bottom, x:right],
            frame[max(0, y - margin):bottom + margin, x:right],
            frame[max(0, y - dy):bottom + dy, max(0, x - dx):right + dx])


@dataclass
class FastEvidence:
    """Keep conflicting OCR evidence across original and straightened views."""

    box: Box
    threshold: float
    strong: set[str] = field(default_factory=set)
    alternatives: Counter[str] = field(default_factory=Counter)
    partial: set[str] = field(default_factory=set)

    def observe(self, raw: OcrResult | None) -> PlateReading | None:
        if not raw:
            return None
        text = normalize(raw.text)
        if len(text) not in (8, 9):
            return None
        score = confidence(raw, len(text))
        if score < REGION_WARNING_CONFIDENCE:
            return None
        if not supported_plate(text):
            # Never repair or vote for malformed text. A legible region can
            # still warn against a different one if only one other glyph differs.
            if text[6:].isascii() and text[6:].isdigit():
                self.partial.add(text)
            return None
        self.alternatives[text] += 1
        if score < self.threshold:
            return None
        self.strong.add(text)
        return PlateReading(text, self.box, score)

    def disputes(self, reading: PlateReading) -> bool:
        text = reading.text
        # A truncated answer cannot veto a longer reading.
        for other, count in self.alternatives.items():
            if other == text or len(other) < len(text):
                continue
            if other in self.strong or (count >= 2 and other[:6] == text[:6]):
                return True
        return any(len(other) == len(text) and other[6:] != text[6:]
                   and sum(a != b for a, b in zip(other[:6], text[:6])) == 1 for other in self.partial)


def consensus(crops: tuple[np.ndarray, ...], ocr: BaseOCR, evidence: FastEvidence,
              *, enhance: bool) -> PlateReading | None:
    """Each distinct crop can give at most one vote, regardless of filtering."""
    distinct = {crop.shape: crop for crop in crops}
    if len(distinct) < 2:
        return None
    votes: dict[tuple[int, ...], PlateReading] = {}
    batch = getattr(ocr, "predict_many", None)
    for adjust in (False, True):
        views = {shape: enhance_crop(crop) if adjust else crop for shape, crop in distinct.items()}
        available = {shape: image for shape, image in views.items() if image is not None}
        if not available:
            break
        images = list(available.values())
        results = batch(images) if batch else [ocr.predict(image) for image in images]
        for shape, raw in zip(available, results, strict=True):
            result = evidence.observe(raw)
            if result:
                if any(v.text != result.text for v in votes.values()):
                    return None
                votes[shape] = result
        if len(votes) >= 2:
            reading = min(votes.values(), key=lambda reading: reading.score)
            return None if evidence.disputes(reading) else reading
        if not enhance:
            break
    return None


def read_aligned(aligned: np.ndarray, box: Box, ocr: BaseOCR, threshold: float) -> PlateReading | None:
    first = confident_reading(ocr.predict(aligned[4:-4, 4:-4]), box, threshold)
    if not first:
        return None
    check = confident_reading(ocr.predict(aligned), box, threshold)
    return first if check and first.text == check.text else None


def bright_obstruction(image: np.ndarray, position: int) -> slice | None:
    """Find one narrow light strip cutting through the dark plate rim and a glyph."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    strip = np.flatnonzero(bright[height // 3:].all(axis=0))
    if not 3 <= len(strip) <= .04 * width or strip[-1] - strip[0] + 1 != len(strip):
        return None
    left, right = int(strip[0]), int(strip[-1]) + 1
    # Six characters occupy roughly 70% of the sign, before the region.
    pitch = .70 * width / 6
    if abs((left + right) / 2 - (position + .5) * pitch) > pitch / 2:
        return None
    # Allow a slight slant at the top. Require ink on both sides in the
    # character band, so a break in the rim alone cannot trigger a retry.
    margin = round(pitch / 3)
    if left < margin or not bright[:height // 3, left - margin:right + margin].all(axis=0).any():
        return None
    band = bright[height // 3:height * 3 // 4]
    if band[:, left - margin:left].all() or band[:, right:right + margin].all():
        return None
    return slice(left, right)


def read_obstructed(frame: np.ndarray, raw: OcrResult, specialist: BaseOCR,
                    evidence: FastEvidence) -> PlateReading | None:
    text = supported_plate(raw.text)
    scores = raw.confidence
    if not text or not isinstance(scores, list) or len(scores) != len(text):
        return None
    weak = [i for i, score in enumerate(scores) if score < REGION_WARNING_CONFIDENCE]
    if len(weak) != 1 or weak[0] >= 6 or min(scores[6:]) < evidence.threshold:
        return None
    position = weak[0]
    x, y, right, bottom = evidence.box
    strip = bright_obstruction(frame[y:bottom, x:right], position)
    if strip is None:
        return None
    # Close the strip and strengthen broken strokes on OCR copies only.
    padding = round((bottom - y) * .05)
    if padding < 1 or y < padding or bottom + padding > len(frame):
        return None
    kernel = np.ones((padding, 1), np.uint8)
    votes = []
    for margin in (0, padding):
        crop = frame[y - margin:bottom + margin, x:right]
        joined = np.delete(crop, strip, axis=1)
        view = cv2.erode(joined, kernel)
        match = confident_reading(specialist.predict(view), evidence.box, evidence.threshold)
        if not match or evidence.disputes(match):
            return None
        if match.text[:position] != text[:position] or match.text[position + 1:] != text[position + 1:]:
            return None
        votes.append(match)
    return min(votes, key=lambda vote: vote.score) if votes[0].text == votes[1].text else None


def read_sloping(crop: np.ndarray, specialist: BaseOCR, evidence: FastEvidence) -> PlateReading | None:
    """Use parallel rim edges when the dark sign has no closed four-corner outline."""
    height, width = crop.shape[:2]
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return None
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    dx, dy = x2 - x1, y2 - y1
    use = (abs(dx) > .35 * width) & (abs(dy) < .4 * abs(dx))
    slopes = dy[use] / dx[use]
    if len(slopes) < 2:
        return None
    slope = np.median(slopes)
    if abs(slope) < .04 or np.count_nonzero(abs(slopes - slope) < .04) < 2:
        return None
    angle = float(np.degrees(np.arctan(slope)))
    rotation = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    straight = cv2.warpAffine(crop, rotation, (width, height), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    # The sign is about one fifth as tall as it is wide. Keep two different
    # amounts of surrounding context and require agreement including the region.
    votes = []
    for fraction in (.25, .30):
        margin = round((height - width * fraction) / 2)
        if margin < 0:
            return None
        view = enhance_crop(straight[margin:height - margin])
        if view is None:
            return None
        reading = confident_reading(specialist.predict(view), evidence.box, evidence.threshold)
        if not reading or evidence.disputes(reading):
            return None
        votes.append(reading)
    return min(votes, key=lambda vote: vote.score) if votes[0].text == votes[1].text else None


def cross_check_tiny(views: list[np.ndarray], specialist: BaseOCR, evidence: FastEvidence) -> PlateReading | None:
    """Two crops of a tiny region can give the same wrong answer from one model."""
    if len(evidence.strong) != 1:
        return None
    for view in views:
        match = confident_reading(specialist.predict(view), evidence.box, evidence.threshold)
        if match:
            return match if match.text in evidence.strong and not evidence.disputes(match) else None
    return None


def read_hybrid(frame: np.ndarray, box: Box, fast: BaseOCR, specialist: BaseOCR,
                min_confidence: float, aligned: np.ndarray | None, *, rectify: bool) -> PlateReading | None:
    """Try independent CCT crops first and reserve the larger model for harder signs."""
    threshold = max(min_confidence, HYBRID_CONFIDENCE)
    evidence = FastEvidence(box, threshold)
    crops = plate_crops(frame, box)
    height, width = crops[0].shape[:2]

    def verify_region(fast_read: PlateReading) -> PlateReading | None:
        # CCT can repeat a truncated region even on a large, sharp sign.
        # Check the original pixels before accepting a fast or rectified vote.
        if not rectify or width < SMALL_PLATE_WIDTH:
            return fast_read
        other = confident_reading(specialist.predict(crops[0]), box, threshold)
        if not other or other.text == fast_read.text or len(other.text) < len(fast_read.text):
            return fast_read
        if not other.text.startswith(fast_read.text) or crops[0].shape == crops[1].shape:
            return None
        # Only a missing final digit can be recovered. Never splice characters.
        retry = confident_reading(specialist.predict(crops[1]), box, threshold)
        if not retry or retry.text != other.text or evidence.disputes(other):
            return None
        return min(other, retry, key=lambda result: result.score)

    def sufficient(reading: PlateReading) -> bool:
        # A small region can lose a digit on every crop seen by the same model.
        if width < CROSS_CHECK_WIDTH:
            return False
        if width >= SMALL_PLATE_WIDTH or len(reading.text) == 9:
            return True
        return aligned is not None and not has_three_region_digits(aligned)

    if width >= 2.1 * height:
        reading = consensus(crops, fast, evidence, enhance=True)
        if reading and sufficient(reading):
            return verify_region(reading)
    if aligned is not None:
        corrected = (aligned,
                     cv2.copyMakeBorder(aligned, 2, 2, 2, 2, cv2.BORDER_REPLICATE),
                     cv2.copyMakeBorder(aligned, 8, 8, 4, 4, cv2.BORDER_REPLICATE))
        reading = consensus(corrected, fast, evidence, enhance=False)
        if reading and sufficient(reading):
            return verify_region(reading)
    if width < CROSS_CHECK_WIDTH:
        views = [aligned[7:-7, 7:-7]] if aligned is not None else []
        if width >= 2.1 * height:
            views.append(crops[0])
        return cross_check_tiny(views, specialist, evidence)
    tight = None
    if aligned is not None:
        # The rectifier leaves an 8 px rim. First retain just 1 px, then
        # verify the whole text with 4 px of surrounding context.
        tight = confident_reading(specialist.predict(aligned[7:-7, 7:-7]), box, threshold)
        if tight:
            if evidence.disputes(tight):
                return None
            if tight.text in evidence.strong:
                return tight
            check = confident_reading(specialist.predict(aligned[4:-4, 4:-4]), box, threshold)
            if check:
                if check.text != tight.text:
                    return None
                return min(tight, check, key=lambda match: match.score)
    if rectify and width < SMALL_PLATE_WIDTH and 2.1 * height <= width <= 3.5 * height:
        reading = read_sloping(crops[0], specialist, evidence)
        if reading:
            return reading if not tight or tight.text == reading.text else None
    if width < 2.1 * height or (aligned is not None and width < 2.7 * height):
        return None
    raw = specialist.predict(crops[0])
    result = confident_reading(raw, box, threshold)
    if not result and raw and aligned is not None and not tight and width >= SMALL_PLATE_WIDTH:
        return read_obstructed(frame, raw, specialist, evidence)
    if result and evidence.disputes(result):
        return None
    if result and width < SMALL_PLATE_WIDTH:
        if crops[0].shape == crops[1].shape:
            return None
        retry = confident_reading(specialist.predict(crops[1]), box, threshold)
        if not retry or retry.text != result.text:
            return None
        return min(result, retry, key=lambda match: match.score)
    return result


def read_plate(frame: np.ndarray, box: Box, ocr: BaseOCR, min_confidence: float,
               *, rectify: bool = False, fast_ocr: BaseOCR | None = None) -> PlateReading | None:
    left, top, right, bottom = box
    height, width = bottom - top, right - left
    if width < 24 or height < 6:
        return None
    aligned = rectify_plate(frame[top:bottom, left:right]) if rectify else None
    if fast_ocr is not None:
        reading = read_hybrid(frame, box, fast_ocr, ocr, min_confidence, aligned, rectify=rectify)
    else:
        reading = read_original(frame, box, ocr, min_confidence)
        if reading is None and aligned is not None:
            reading = read_aligned(aligned, box, ocr, min_confidence)
    if reading and len(reading.text) == 8 and aligned is not None and has_three_region_digits(aligned):
        return None
    return reading


def read_original(frame: np.ndarray, box: Box, ocr: BaseOCR, min_confidence: float) -> PlateReading | None:
    left, top, right, bottom = box
    height, width = bottom - top, right - left
    image, expanded, wider = plate_crops(frame, box)
    tilted = width < 2.1 * height
    if tilted and not tilted_single_line(image):
        return None

    raw = ocr.predict(image)
    original = confident_reading(raw, box, min_confidence)
    if original and not tilted:
        return original
    if tilted and original is None:
        return None

    # A tight crop can lose the last region digit. Check the full text with
    # more vertical context, keeping the detector's original box for tracking.
    if expanded.shape == image.shape:
        return None
    retry = confident_reading(ocr.predict(expanded), box, min_confidence)
    if retry is None:
        return None
    if original:
        return original if retry.text == original.text else None
    if raw and supported_plate(raw.text) == retry.text:
        return retry

    # A changed reading needs independent confirmation on a second crop.
    if wider.shape in (expanded.shape, image.shape):
        return None
    check = confident_reading(ocr.predict(wider), box, min_confidence)
    return retry if check and check.text == retry.text else None
