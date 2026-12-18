"""Confidence checks and image preprocessing for a detected Russian plate."""

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
from fast_alpr import BaseOCR, OcrResult

from .perspective import has_three_region_digits, rectify_plate
from .plates import supported_plate

Box = tuple[int, int, int, int]
HYBRID_CONFIDENCE = 0.90
REGION_WARNING_CONFIDENCE = 0.80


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


def confident_reading(result: OcrResult | None, box: Box, threshold: float) -> PlateReading | None:
    if result is None or not (plate := supported_plate(result.text)):
        return None
    score = result.confidence
    if isinstance(score, list):
        if len(score) < len(plate):
            return None
        score = min(score[:len(plate)])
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


def consensus(crops: tuple[np.ndarray, ...], box: Box, ocr: BaseOCR,
              threshold: float, alternatives: Counter[str], *, enhance: bool) -> PlateReading | None:
    """Each distinct crop can give at most one vote, regardless of filtering."""
    distinct = {crop.shape: crop for crop in crops}
    if len(distinct) < 2:
        return None
    votes: dict[tuple[int, ...], PlateReading] = {}
    for adjust in (False, True):
        for shape, crop in distinct.items():
            image = enhance_crop(crop) if adjust else crop
            if image is None:
                continue
            result = confident_reading(ocr.predict(image), box, REGION_WARNING_CONFIDENCE)
            if result:
                # Weaker evidence can only flag a conflict on the fallback path.
                alternatives[result.text] += 1
                if result.score < threshold:
                    continue
                if any(v.text != result.text for v in votes.values()):
                    return None
                votes[shape] = result
        if len(votes) >= 2:
            return min(votes.values(), key=lambda reading: reading.score)
        if not enhance:
            break
    return None


def read_aligned(aligned: np.ndarray, box: Box, ocr: BaseOCR, threshold: float) -> PlateReading | None:
    first = confident_reading(ocr.predict(aligned[4:-4, 4:-4]), box, threshold)
    if not first:
        return None
    check = confident_reading(ocr.predict(aligned), box, threshold)
    return first if check and first.text == check.text else None


def read_hybrid(frame: np.ndarray, box: Box, fast: BaseOCR, specialist: BaseOCR,
                min_confidence: float, aligned: np.ndarray | None) -> PlateReading | None:
    """Try independent CCT crops first and reserve the large CPU model for harder signs."""
    threshold = max(min_confidence, HYBRID_CONFIDENCE)
    alternatives: Counter[str] = Counter()
    crops = plate_crops(frame, box)
    height, width = crops[0].shape[:2]
    if width >= 2.1 * height:
        reading = consensus(crops, box, fast, threshold, alternatives, enhance=True)
        if reading:
            return reading
    if aligned is not None:
        corrected = (aligned,
                     cv2.copyMakeBorder(aligned, 2, 2, 2, 2, cv2.BORDER_REPLICATE),
                     cv2.copyMakeBorder(aligned, 8, 8, 4, 4, cv2.BORDER_REPLICATE))
        reading = consensus(corrected, box, fast, threshold, alternatives, enhance=False)
        if reading:
            return reading
        if width < 2.7 * height:
            return read_aligned(aligned, box, specialist, threshold)
    if width < 2.1 * height:
        return None
    result = confident_reading(specialist.predict(crops[0]), box, threshold)
    # Do not let a single reading override repeated evidence for a different
    # region. A truncated fast reading cannot veto a longer specialist answer.
    if result and any(count >= 2 and text[:6] == result.text[:6] and text != result.text
                      and len(text) >= len(result.text) for text, count in alternatives.items()):
        return None
    return result


def read_plate(frame: np.ndarray, box: Box, ocr: BaseOCR, min_confidence: float,
               *, rectify: bool = False, fast_ocr: BaseOCR | None = None) -> PlateReading | None:
    left, top, right, bottom = box
    height, width = bottom - top, right - left
    if width < 24 or height < 6:
        return None
    aligned = rectify_plate(frame[top:bottom, left:right]) if rectify else None
    if fast_ocr is not None:
        reading = read_hybrid(frame, box, fast_ocr, ocr, min_confidence, aligned)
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
