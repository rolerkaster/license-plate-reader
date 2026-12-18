import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from fast_alpr import BaseOCR, OcrResult

from plate_reader.models import (
    PlateReading,
    confident_reading,
    download_model,
    read_plate,
)
from plate_reader.perspective import rectify_plate
from plate_reader.russian_ocr import decode_characters


class RussianOCRTest(unittest.TestCase):
    def test_orders_symbols_and_suppresses_duplicate_boxes_without_losing_weak_digit(self):
        # A123BC196 in reverse detection order, plus a competing class at x=0.
        classes = [6, 9, 1, 12, 11, 3, 2, 1, 10, 14]
        output = np.zeros((1, 26, len(classes)), np.float32)
        for i, symbol in enumerate(classes):
            output[0, :4, i] = [max(0, 8 - i) * 12, 15, 10, 25]
            output[0, 4 + symbol, i] = 0.95
        output[0, 4 + 14, -1] = 0.85
        output[0, 4 + 6, 0] = 0.4

        result = decode_characters(output)
        self.assertEqual(result.text, "A123BC196")
        self.assertAlmostEqual(result.confidence[-1], 0.4)
        self.assertIsNone(confident_reading(result, (0, 0, 120, 25), 0.75))

    def test_no_symbols(self):
        self.assertIsNone(decode_characters(np.zeros((1, 26, 12), np.float32)))

    def test_incorrect_model_hash_leaves_no_download_in_cache(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ocr.onnx"
            request = httpx.Request("GET", "https://example.com/ocr.onnx")
            response = httpx.Response(200, request=request, content=b"bad download")
            with patch("httpx.stream") as stream:
                stream.return_value.__enter__.return_value = response
                with self.assertRaises(ValueError):
                    download_model(path, str(request.url), "0" * 64)
            self.assertEqual(list(path.parent.iterdir()), [])


class PerspectiveTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((105, 220, 3), np.uint8)
        points = np.array([[8, 60], [208, 6], [211, 38], [6, 99]])
        cv2.fillConvexPoly(self.image, points, (255, 255, 255))
        cv2.circle(self.image, (25, 75), 6, (0, 0, 255), -1)
        self.box = (0, 0, 220, 105)

    def test_flattens_trapezoid_preserving_left_right_orientation(self):
        result = rectify_plate(self.image)
        self.assertIsNotNone(result)
        # Both ends must now span the same horizontal band.
        for x in (40, 175):
            white = np.flatnonzero(result[:, x, 0] > 128)
            self.assertAlmostEqual(white[0], 8, delta=2)
            self.assertAlmostEqual(white[-1], 48, delta=2)
        self.assertGreater(result[28, 25, 2], 200)
        self.assertLess(result[28, 25, 0], 50)

    def test_vertical_separator_must_not_cut_off_the_region_when_rectifying(self):
        cv2.line(self.image, (147, 20), (148, 57), (0, 0, 0), 3)
        cv2.circle(self.image, (181, 26), 5, (255, 0, 0), -1)
        result = rectify_plate(self.image)
        self.assertIsNotNone(result)
        blue, _, red = result[24, 178]
        self.assertGreater(blue, 180)
        self.assertLess(red, 70)

    def test_no_quad_or_two_line_shape_uses_original_processing(self):
        class OriginalOCR(BaseOCR):
            def predict(self, cropped_plate):
                if cropped_plate.shape == (40, 200, 3):
                    return OcrResult("A123BC77", 0.92)

        frame = np.zeros((40, 200, 3), np.uint8)
        self.assertIsNone(rectify_plate(np.full_like(frame, 255)))
        box = (0, 0, 200, 40)
        self.assertEqual(read_plate(frame, box, OriginalOCR(), 0.75, rectify=True),
                         PlateReading("А123ВС77", box, 0.92))
        cv2.rectangle(self.image, (10, 5), (210, 100), (255, 255, 255), -1)
        self.assertIsNone(rectify_plate(self.image))

    def test_corrected_crops_must_agree_and_keep_original_snapshot_box(self):
        class AlignedOCR(BaseOCR):
            def __init__(self, second):
                self.results = iter([OcrResult("A123BC196", 0.95), second])

            def predict(self, cropped_plate):
                if cropped_plate.shape[0] < 60:
                    return next(self.results)

        before = self.image.copy()
        for second in (None, OcrResult("A123BC19", 0.98), OcrResult("A123BC196", 0.6)):
            self.assertIsNone(read_plate(self.image, self.box, AlignedOCR(second), 0.75, rectify=True))
        good = AlignedOCR(OcrResult("A123BC196", 0.89))
        self.assertEqual(read_plate(self.image, self.box, good, 0.75, rectify=True),
                         PlateReading("А123ВС196", self.box, 0.95))
        np.testing.assert_array_equal(self.image, before)

    def test_corrected_image_cannot_replace_a_strong_original_region(self):
        class ShortenedRegionOCR(BaseOCR):
            def predict(self, cropped_plate):
                return OcrResult("A123BC196" if cropped_plate.shape[0] > 60 else "A123BC19", 0.97)

        box = (0, 0, 220, 100)
        result = read_plate(self.image, box, ShortenedRegionOCR(), 0.75, rectify=True)
        self.assertEqual(result, PlateReading("А123ВС196", box, 0.97))

    def test_two_digit_answer_is_rejected_if_three_region_digits_are_visible(self):
        class ShortRegion(BaseOCR):
            def predict(self, cropped_plate):
                return OcrResult("A123BC96", 0.99)

        image = np.zeros((56, 216, 3), np.uint8)
        cv2.rectangle(image, (8, 8), (208, 48), (255,) * 3, -1)
        cv2.line(image, (151, 8), (151, 48), (0,) * 3, 1)
        cv2.putText(image, "196", (154, 31), cv2.FONT_HERSHEY_SIMPLEX, .75, (0,) * 3, 2)
        box = (0, 0, 216, 56)
        self.assertIsNone(read_plate(image, box, ShortRegion(), 0.75, rectify=True))
        # A genuine two-digit region must remain eligible.
        image[10:34, 153:169] = 255
        self.assertEqual(read_plate(image, box, ShortRegion(), 0.75, rectify=True),
                         PlateReading("А123ВС96", box, 0.99))
