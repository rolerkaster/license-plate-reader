"""Character detector from LdDl/license_plate_recognition v1.4.0."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fast_alpr import BaseOCR, OcrResult

MODEL_URL = "https://github.com/LdDl/license_plate_recognition/releases/download/v1.4.0/ocr_plates.onnx"
MODEL_SHA256 = "7e8579674924b01007525628846b58568a9d637fb62c352d448513dd5960c875"
# Order in ocr_plates.names, including the visually equivalent Latin letters.
SYMBOLS = "0123456789ABCEHKMOPTXY"


def decode_characters(output: np.ndarray) -> OcrResult | None:
    # Rows are center x, center y, width, height, then one score per class.
    rows = output[0].T
    scores = rows[:, 4:].max(axis=1)
    # Keep weak digits for the subsequent per-character confidence check.
    # Dropping them at the acceptance threshold could truncate a region.
    keep = scores >= 0.20
    rows, scores = rows[keep], scores[keep]
    if not len(rows):
        return None
    boxes = rows[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] / 2
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.0, 0.4)
    ordered = sorted(indices, key=lambda i: rows[i, 0])
    text = "".join(SYMBOLS[rows[i, 4:].argmax()] for i in ordered)
    return OcrResult(text, [float(scores[i]) for i in ordered])


class RussianOCR(BaseOCR):
    def __init__(self, path: Path, options: ort.SessionOptions,
                 providers: list[str | tuple[str, dict[str, str]]]):
        self.session = ort.InferenceSession(str(path), options, providers=providers)

    def predict(self, cropped_plate: np.ndarray) -> OcrResult | None:
        # This Darknet model expects the plate stretched to the full input.
        image = cv2.dnn.blobFromImage(cropped_plate, 1 / 255, (416, 416), swapRB=True)
        return decode_characters(self.session.run(None, {"images": image})[0])
