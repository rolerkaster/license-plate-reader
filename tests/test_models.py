import unittest

import cv2
import numpy as np
from fast_alpr import BaseOCR, OcrResult

from plate_reader.models import PlateReading, read_plate


class CropOCR(BaseOCR):
    def __init__(self, results):
        self.results = results

    def predict(self, cropped_plate):
        return self.results.get(cropped_plate.shape[:2])


class PlateReadingTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((160, 240, 3), dtype=np.uint8)
        self.box = (20, 60, 220, 100)
        self.clear = OcrResult("A123BC196", [0.95] * 9)
        self.short = OcrResult("A123BC19", 0.96)

    def test_retry_can_confirm_a_weak_digit_without_changing_the_snapshot_box(self):
        weak = OcrResult("A123BC196", [0.95] * 8 + [0.3])
        ocr = CropOCR({(40, 200): weak, (52, 200): self.clear})
        self.assertEqual(read_plate(self.frame, self.box, ocr, 0.75),
                         PlateReading("А123ВС196", self.box, 0.95))

    def test_changed_text_requires_two_confident_matching_crops(self):
        partial = OcrResult("123BC196", 0.90)
        for check in (None, self.short, OcrResult("A123BC196", 0.6), OcrResult("A123BC196", [0.95] * 8)):
            with self.subTest(check=check):
                ocr = CropOCR({(40, 200): partial, (52, 200): self.clear, (46, 208): check})
                self.assertIsNone(read_plate(self.frame, self.box, ocr, 0.75))
        ocr = CropOCR({(40, 200): partial, (52, 200): self.clear, (46, 208): self.clear})
        self.assertEqual(read_plate(self.frame, self.box, ocr, 0.75),
                         PlateReading("А123ВС196", self.box, 0.95))

    def test_tilt_requires_a_sloping_edge_and_agreement_on_the_region(self):
        box = (20, 20, 220, 140)
        ocr = CropOCR({(120, 200): self.clear, (156, 200): self.clear})
        self.assertIsNone(read_plate(self.frame, box, ocr, 0.75))
        cv2.line(self.frame, (25, 35), (215, 95), (255, 255, 255), 3)
        self.assertEqual(read_plate(self.frame, box, ocr, 0.75),
                         PlateReading("А123ВС196", box, 0.95))
        disagreement = CropOCR({(120, 200): self.short, (156, 200): self.clear})
        self.assertIsNone(read_plate(self.frame, box, disagreement, 0.75))

    def test_single_crop_at_frame_edge_cannot_confirm_tilt(self):
        cv2.line(self.frame, (25, 35), (215, 95), (255, 255, 255), 3)
        frame = self.frame[20:140]
        ocr = CropOCR({(120, 200): self.clear})
        self.assertIsNone(read_plate(frame, (20, 0, 220, 120), ocr, 0.75))
