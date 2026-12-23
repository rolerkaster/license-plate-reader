"""Find small, bright regions with letter-like edges for another detector pass."""

import cv2
import numpy as np

from .reading import Box

MAX_SEARCH_SIDE = 1600
MAX_PROPOSALS = 4


def sign_windows(image: np.ndarray) -> list[Box]:
    """Return bounded search windows in source coordinates, never OCR results."""
    height, width = image.shape[:2]
    scale = min(1.0, MAX_SEARCH_SIDE / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    peak = cv2.minMaxLoc(cv2.GaussianBlur(gray, (5, 5), 0))[1]
    if peak < 40:
        return []
    # Close small gaps such as the vertical divider before the region code.
    bright = cv2.threshold(gray, .85 * peak, 255, cv2.THRESH_BINARY)[1]
    connected = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    contours = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ranked = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < 32 or h < 8 or not 1.35 <= w / h <= 6.5 or w > .3 * max(gray.shape):
            continue
        # A sloping plate can have a near-square axis-aligned bounding box.
        short, long = sorted(cv2.minAreaRect(contour)[1])
        if not 2.25 * short <= long <= 6.5 * short or cv2.contourArea(contour) < .72 * short * long:
            continue
        sign = gray[y:y + h, x:x + w]
        binary = cv2.threshold(sign, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
        transitions = np.count_nonzero(binary[:, 1:] != binary[:, :-1], axis=1)
        strokes = np.mean(transitions >= 10)
        if strokes < .2:
            continue
        # The plate detector expects context. Keep the centre of the sign
        # a little below the centre of the window, as on a vehicle.
        cx, cy = x + w / 2, y + h / 2
        box = (max(0, round((cx - w) / scale)), max(0, round((cy - w * .72) / scale)),
               min(width, round((cx + w) / scale)), min(height, round((cy + w * .42) / scale)))
        ranked.append((float(strokes) * w, box))
    return [box for _, box in sorted(ranked, reverse=True)[:MAX_PROPOSALS]]


def stroke_windows(image: np.ndarray) -> list[Box]:
    """Look for rows of thin dark strokes even when snow is brighter than the sign."""
    height, width = image.shape[:2]
    if max(width, height) < 1200:
        return []
    scale = min(1., MAX_SEARCH_SIDE / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((1, 7), np.uint8))
    mask = cv2.threshold(ink, 35, 255, cv2.THRESH_BINARY)[1]
    rows = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
    ranked = []
    for contour in cv2.findContours(rows, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not 28 <= w <= 160 or h < 6 or not 2.5 <= w / h <= 9:
            continue
        sign = gray[y:y + h, x:x + w]
        binary = cv2.threshold(sign, 0, 255, cv2.THRESH_OTSU)[1]
        transitions = np.count_nonzero(binary[:, 1:] != binary[:, :-1], axis=1)
        score = np.percentile(transitions, 75)
        if score < 16:
            continue
        cx, cy = x + w / 2, y + h / 2
        box = (max(0, round((cx - w) / scale)), max(0, round((cy - w * .72) / scale)),
               min(width, round((cx + w) / scale)), min(height, round((cy + w * .42) / scale)))
        ranked.append((score, box))
    return [box for _, box in sorted(ranked, reverse=True)[:2]]
