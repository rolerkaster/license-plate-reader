import cv2
import numpy as np


def rectify_plate(image: np.ndarray) -> np.ndarray | None:
    """Find a bright single-line plate and warp its four corners into a rectangle."""
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask.all():
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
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
