from itertools import pairwise

import cv2
import numpy as np


def plate_outlines(mask: np.ndarray) -> list[np.ndarray]:
    """Keep the region when a dark divider splits the reflective background."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outlines = sorted(contours, key=cv2.contourArea, reverse=True)
    if len(outlines) < 2:
        return outlines
    main, region = outlines[:2]
    width = mask.shape[1]
    x, _, w, _ = cv2.boundingRect(main)
    right, _, region_width, _ = cv2.boundingRect(region)
    if (0.45 * width <= w <= 0.80 * width and 0.10 * width <= region_width <= 0.40 * width
            and x + 0.65 * w <= right <= x + w + 0.06 * width):
        joined = cv2.convexHull(np.vstack((main, region)))
        # Reject unrelated lights or bumper fragments in the same bounding box.
        area = cv2.contourArea(joined)
        if area and cv2.contourArea(main) + cv2.contourArea(region) >= 0.70 * area:
            return [joined, *outlines[2:]]
    return outlines


def rectify_plate(image: np.ndarray) -> np.ndarray | None:
    """Find a bright single-line plate and warp its four corners into a rectangle."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.all():
        return None
    for contour in plate_outlines(mask):
        hull = cv2.convexHull(contour)
        corners = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
        if len(corners) != 4 or not cv2.isContourConvex(corners):
            continue
        points = corners.reshape(4, 2).astype(np.float32)
        left, right = np.split(points[points[:, 0].argsort()], 2)
        tl, bl = left[left[:, 1].argsort()]
        tr, br = right[right[:, 1].argsort()]
        # Exclude isolated characters, narrow strips of bumper, and two-line plates.
        spans = np.array([tr - tl, br - bl])
        sides = np.array([bl - tl, br - tr])
        if (min(spans[:, 0]) < 0.70 * width or min(sides[:, 1]) < 5
                or max(abs(sides[:, 0])) > min(sides[:, 1])
                or max(sides[:, 1]) > 1.6 * min(sides[:, 1])
                or abs(points[:, 1].mean() - height / 2) > 0.20 * height):
            continue
        aspect = np.linalg.norm(spans, axis=1).mean() / np.linalg.norm(sides, axis=1).mean()
        if not 2.5 <= aspect <= 7.5:
            continue
        # Leave a small border for the second OCR crop. Never transform the
        # original frame or its coordinates used for tracking and snapshots.
        src = np.float32([tl, tr, br, bl])
        dst = np.float32([[8, 8], [208, 8], [208, 48], [8, 48]])
        transform = cv2.getPerspectiveTransform(src, dst)
        return cv2.warpPerspective(image, transform, (216, 56), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
    return None


def has_three_region_digits(aligned: np.ndarray) -> bool:
    """Veto truncated regions only when three separate glyphs are visible."""
    # rectify_plate maps the sign itself to 200 × 40 pixels with an 8 px rim.
    gray = cv2.cvtColor(aligned[8:48, 8:208], cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    columns = np.count_nonzero(ink[3:36, 132:155], axis=0)
    if columns.max() < 25:
        return False
    divider = 132 + int(columns.argmax())
    # Ignore the flag, country abbreviation, frame and the divider itself.
    region = ink[1:27, divider + 2:199]
    _, _, stats, _ = cv2.connectedComponentsWithStats(region)
    digits = sorted((x, y, w, h) for x, y, w, h, area in stats[1:].tolist()
                    if 9 <= h <= 26 and 3 <= w <= 19 and area > 20 and x > 0 and x + w < region.shape[1])
    if len(digits) != 3:
        return False
    centers = [x + w / 2 for x, _, w, _ in digits]
    baselines = [y + h for _, y, _, h in digits]
    return (max(baselines) - min(baselines) <= 4
            and all(8 <= b - a <= 22 for a, b in pairwise(centers)))
