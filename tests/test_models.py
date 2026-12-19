import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fast_alpr import BaseOCR, OcrResult

from plate_reader.config import Settings
from plate_reader.models import PlateReading, RecognitionModels, read_plate


class DeviceTest(unittest.TestCase):
    def test_explicit_cuda_cannot_silently_run_on_cpu_or_download_models(self):
        with TemporaryDirectory() as folder, patch("onnxruntime.get_available_providers",
                                                   return_value=["CPUExecutionProvider"]):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                RecognitionModels(Path(folder), Settings(()), device="cuda")
            self.assertEqual(list(Path(folder).iterdir()), [])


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

    def test_hybrid_accepts_strong_agreement_across_crops_without_converting_letters_to_digits(self):
        strong = CropOCR({(40, 200): self.clear, (52, 200): self.clear})
        result = read_plate(self.frame, self.box, CropOCR({}), 0.75, fast_ocr=strong)
        self.assertEqual(result, PlateReading("А123ВС196", self.box, 0.95))
        invalid = OcrResult("A12OBC196", 0.99)
        ambiguous = CropOCR({(40, 200): invalid, (52, 200): invalid})
        self.assertIsNone(read_plate(self.frame, self.box, CropOCR({}), 0.75, fast_ocr=ambiguous))

    def test_hybrid_tries_contrast_on_dim_crops_but_keeps_the_snapshot_unchanged(self):
        class DimPlateOCR(BaseOCR):
            def predict(self, cropped_plate):
                if np.ptp(cropped_plate) > 160:
                    return OcrResult("X456MT196", [0.98] * 9)

        self.frame[:] = 35
        self.frame[64:96, 25:215] = 90
        cv2.putText(self.frame, "X456MT196", (30, 90), cv2.FONT_HERSHEY_DUPLEX, .9, (40,) * 3, 2)
        before = self.frame.copy()
        answer = read_plate(self.frame, self.box, CropOCR({}), 0.75, fast_ocr=DimPlateOCR())
        self.assertEqual(answer, PlateReading("Х456МТ196", self.box, 0.98))
        np.testing.assert_array_equal(self.frame, before)

    def test_hybrid_uses_specialist_on_weak_or_inconsistent_fast_readings(self):
        unknown = CropOCR({})
        for check in (None, self.short, OcrResult("A123BC196", 0.88)):
            with self.subTest(check=check):
                fast = CropOCR({(40, 200): self.clear, (52, 200): check})
                self.assertIsNone(read_plate(self.frame, self.box, unknown, 0.75, fast_ocr=fast))
                specialist = CropOCR({(40, 200): self.clear})
                result = read_plate(self.frame, self.box, specialist, 0.75, fast_ocr=fast)
                self.assertEqual(result, PlateReading("А123ВС196", self.box, 0.95))

    def test_hybrid_cannot_replace_the_configured_threshold(self):
        fast = CropOCR({(40, 200): self.clear, (52, 200): self.clear})
        self.assertIsNone(read_plate(self.frame, self.box, CropOCR({}), 0.99, fast_ocr=fast))

    def test_repeated_disagreement_about_the_region_blocks_a_single_specialist_answer(self):
        plausible = OcrResult("X519HY196", [0.99] * 6 + [0.84, 0.86, 0.99])
        fast = CropOCR({(40, 200): plausible, (52, 200): plausible})
        disputed = CropOCR({(40, 200): OcrResult("X519HY496", 0.91)})
        self.assertIsNone(read_plate(self.frame, self.box, disputed, 0.75, fast_ocr=fast))
        # A weak vote can veto a different region, but cannot provide a reading.
        self.assertIsNone(read_plate(self.frame, self.box, CropOCR({}), 0.75, fast_ocr=fast))
        reliable = CropOCR({(40, 200): OcrResult("X519HY196", 0.96)})
        self.assertEqual(read_plate(self.frame, self.box, reliable, 0.75, fast_ocr=fast),
                         PlateReading("Х519НУ196", self.box, 0.96))

    def test_hybrid_does_not_promote_a_lone_uncertain_specialist_reading(self):
        specialist = CropOCR({(40, 200): OcrResult("A123BC19", 0.82)})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, 0.75, fast_ocr=CropOCR({})))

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
