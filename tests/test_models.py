import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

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


class VehicleDetectionTest(unittest.TestCase):
    def test_vehicle_model_selects_input_size_and_decodes_in_original_coordinates(self):
        with self.assertRaises(ValueError):
            Settings((), vehicle_model="../other")
        for name, side in (("nano", 416), ("s", 640)):
            with self.subTest(name=name), patch("plate_reader.models.download_model") as download, \
                    patch("plate_reader.models.ort.InferenceSession") as session, patch("plate_reader.models.ALPR"):
                detector = session.return_value
                detector.get_inputs.return_value = [Mock(shape=[1, 3, side, side])]
                model = RecognitionModels(Path("models"), Settings((), vehicle_model=name), device="cpu")
                self.assertEqual(download.call_args.args[0].name, f"yolox_{name}.onnx")
                raw = np.zeros((1, sum((side // s) ** 2 for s in (8, 16, 32)), 85))
                raw[0, 0, :5] = [10, 10, np.log(8), np.log(8), .95]
                raw[0, 0, 7] = .95
                detector.run.return_value = [raw]
                boxes = model.vehicles(np.zeros((side, 2 * side, 3), np.uint8))
                np.testing.assert_allclose(boxes, [(96, 96, 224, 224)], atol=1)
                self.assertEqual(next(iter(detector.run.call_args.args[1].values())).shape, (1, 3, side, side))

    def test_marginal_closeup_needs_a_matching_strong_detection_in_the_mirror_view(self):
        frame = np.zeros((300, 416, 3), np.uint8)
        frame[:, 0] = 255
        models = RecognitionModels.__new__(RecognitionModels)
        models.side = 416
        models.vehicle_input = "input"
        models.grid = np.zeros((1, 2))
        models.strides = np.ones((1, 1))

        def detection(x, width, score):
            row = [x + width / 2, 140, np.log(width), np.log(256), score, 0, 0, 1, 0, 0, 0, 0, 0]
            return [np.array([[row]])]

        initial = detection(8, 360, .29)
        for retry in (detection(32, 360, .29), detection(0, 64, .96)):
            models.vehicle_detector = Mock()
            models.vehicle_detector.run.side_effect = [initial, retry]
            self.assertEqual(models.vehicles(frame), [])

        models.vehicle_detector = Mock()
        models.vehicle_detector.run.side_effect = [initial, detection(32, 360, .55)]
        (box,) = models.vehicles(frame)
        np.testing.assert_allclose(box, (8, 12, 384, 268), atol=1)
        self.assertEqual(models.vehicle_detector.run.call_args.args[1]["input"][0, 0, 0, -1], 255)

        for only in (detection(8, 360, .95), detection(8, 360, .10), detection(8, 64, .29)):
            models.vehicle_detector.run.side_effect = [only]
            models.vehicles(frame)  # No extra inference for clear, empty or distant scenes.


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

    def test_batch_recognizer_reads_distinct_crops_together_and_keeps_each_vote_separate(self):
        batches = []

        class GroupedOCR(BaseOCR):
            def predict(self, cropped_plate):
                raise AssertionError("Ожидалась групповая проверка")

            def predict_many(self, crops):
                batches.append([crop.shape for crop in crops])
                return [OcrResult("A123BC196", .96) if crop.shape[1] == 200 else None for crop in crops]

        answer = read_plate(self.frame, self.box, CropOCR({}), .75, fast_ocr=GroupedOCR())
        self.assertEqual(answer, PlateReading("А123ВС196", self.box, .96))
        self.assertEqual(len(batches), 1)
        self.assertGreaterEqual(len(set(batches[0])), 2)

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

    def test_large_sign_rechecks_a_truncated_or_conflicting_fast_region(self):
        fast = CropOCR({(40, 200): self.short, (52, 200): self.short})
        longer = OcrResult("A123BC196", .99)
        for retry, expected in ((longer, PlateReading("А123ВС196", self.box, .99)),
                                (None, None), (self.short, None), (OcrResult("A123BC197", .99), None)):
            specialist = CropOCR({(40, 200): longer, (52, 200): retry})
            self.assertEqual(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast),
                             expected)
        fast = CropOCR({(40, 200): self.clear, (52, 200): self.clear})
        conflict = OcrResult("A123BC496", .99)
        specialist = CropOCR({(40, 200): conflict, (52, 200): conflict})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast))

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

    def test_small_three_digit_region_needs_another_view_even_at_high_confidence(self):
        box = (45, 50, 131, 74)
        first = OcrResult("O569OM374", 0.975)
        for retry in (None, OcrResult("O569OM374", 0.65), OcrResult("O569OM174", 0.99)):
            with self.subTest(retry=retry):
                specialist = CropOCR({(24, 86): first, (32, 86): retry})
                self.assertIsNone(read_plate(self.frame, box, specialist, 0.75, fast_ocr=CropOCR({})))
        agreed = CropOCR({(24, 86): self.clear, (32, 86): self.clear})
        self.assertEqual(read_plate(self.frame, box, agreed, 0.75, fast_ocr=CropOCR({})),
                         PlateReading("А123ВС196", box, 0.95))

    def test_small_two_digit_region_also_needs_another_view(self):
        box = (45, 50, 110, 65)
        first = OcrResult("E992OM66", .96)
        for retry in (None, OcrResult("E991OM66", .95)):
            with self.subTest(retry=retry):
                specialist = CropOCR({(15, 65): first, (19, 65): retry})
                self.assertIsNone(read_plate(self.frame, box, specialist, .75, fast_ocr=CropOCR({})))
        agreed = CropOCR({(15, 65): first, (19, 65): first})
        self.assertEqual(read_plate(self.frame, box, agreed, .75, fast_ocr=CropOCR({})),
                         PlateReading("Е992ОМ66", box, .96))

    def test_tiny_sign_needs_the_same_complete_text_from_both_models(self):
        box = (45, 50, 96, 66)
        certain = CropOCR({(16, 51): self.clear, (20, 51): self.clear})
        for alternate in (None, OcrResult("A123BC166", .996), OcrResult("A123BC196", .88), self.short):
            with self.subTest(alternate=alternate):
                other = CropOCR({(16, 51): alternate, (20, 51): alternate})
                self.assertIsNone(read_plate(self.frame, box, certain, .75, fast_ocr=other))
                self.assertIsNone(read_plate(self.frame, box, other, .75, fast_ocr=certain))
        self.assertEqual(read_plate(self.frame, box, certain, .75, fast_ocr=certain),
                         PlateReading("А123ВС196", box, .95))

    def test_repeated_fast_answer_can_drop_a_region_digit_on_a_small_sign(self):
        box = (45, 50, 118, 76)
        fast = CropOCR({(26, 73): self.short, (34, 73): self.short})
        self.assertIsNone(read_plate(self.frame, box, CropOCR({}), .75, fast_ocr=fast))
        specialist = CropOCR({(26, 73): self.clear, (34, 73): self.clear})
        self.assertEqual(read_plate(self.frame, box, specialist, .75, fast_ocr=fast),
                         PlateReading("А123ВС196", box, .95))
        self.assertEqual(read_plate(self.frame, box, fast, .75, fast_ocr=fast),
                         PlateReading("А123ВС19", box, .96))

    def test_sloping_sign_can_be_verified_after_inconclusive_perspective_correction(self):
        box = (45, 50, 111, 73)
        for y in (53, 65):
            cv2.line(self.frame, (46, y), (110, y + 6), (210,) * 3, 2)
        aligned = np.zeros((56, 216, 3), np.uint8)
        with patch("plate_reader.reading.rectify_plate", return_value=aligned):
            for tight, expected in ((self.clear, PlateReading("А123ВС196", box, .95)), (self.short, None)):
                specialist = CropOCR({(42, 202): tight, (48, 208): OcrResult("A123BC196", .89),
                                      (52, 200): self.clear, (58, 200): self.clear})
                self.assertEqual(read_plate(self.frame, box, specialist, .75, rectify=True, fast_ocr=CropOCR({})),
                                 expected)

    def test_hybrid_recovers_a_sign_from_two_matching_rectified_crops(self):
        cv2.rectangle(self.frame, (28, 63), (212, 97), (235,) * 3, -1)
        before = self.frame.copy()
        specialist = CropOCR({(42, 202): self.clear, (48, 208): self.clear})
        answer = read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=CropOCR({}))
        self.assertEqual(answer, PlateReading("А123ВС196", self.box, .95))
        np.testing.assert_array_equal(self.frame, before)

    def test_bright_obstruction_requires_agreement_and_cannot_change_other_characters(self):
        # A thin bright strip interrupts both edges of the plate and a letter.
        plate = self.frame[60:100, 20:220]
        plate[3:-3, 5:-5] = 210
        plate[12:32, 97:101] = 10
        plate[12:32, 106:110] = 10
        plate[:, 102:106] = 180
        before = self.frame.copy()
        original = OcrResult("A123TC196", [.99] * 4 + [.52] + [.99] * 4)

        def read(first, second, *, raw=original, fast=None, threshold=.75):
            specialist = CropOCR({(40, 200): raw, (40, 196): first, (44, 196): second})
            return read_plate(self.frame, self.box, specialist, threshold, rectify=True,
                              fast_ocr=fast or CropOCR({}))

        self.assertEqual(read(self.clear, self.clear), PlateReading("А123ВС196", self.box, .95))
        np.testing.assert_array_equal(self.frame, before)
        for other in (None, self.short, OcrResult("A123BC196", .89), OcrResult("A123HC196", .99)):
            self.assertIsNone(read(self.clear, other))
        for changed in ("A123BC197", "A124BC196", "A123BC19"):
            wrong = OcrResult(changed, .99)
            self.assertIsNone(read(wrong, wrong))
        self.assertIsNone(read(self.clear, self.clear, threshold=.98))
        self.assertIsNone(read(self.clear, self.clear, raw=OcrResult("A123TC196", .55)))
        conflict = OcrResult("A123BC197", .85)
        self.assertIsNone(read(self.clear, self.clear, fast=CropOCR({(40, 200): conflict, (52, 200): conflict})))
        # Ordinary spacing between strokes does not cross the frame.
        plate[:3, 102:106] = 0
        self.assertIsNone(read(self.clear, self.clear))

    def test_strong_full_readings_from_both_models_can_confirm_the_rectified_sign(self):
        cv2.rectangle(self.frame, (28, 63), (212, 97), (235,) * 3, -1)
        specialist = CropOCR({(42, 202): self.clear})
        fast = CropOCR({(40, 200): self.clear})
        self.assertEqual(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast),
                         PlateReading("А123ВС196", self.box, .95))
        weak = CropOCR({(40, 200): OcrResult("A123BC196", .82)})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=weak))

    def test_alignment_does_not_override_repeated_evidence_of_a_different_region(self):
        cv2.rectangle(self.frame, (28, 63), (212, 97), (235,) * 3, -1)
        specialist = CropOCR({(42, 202): self.clear, (48, 208): self.clear})
        alternate = OcrResult("A123BC496", .85)
        fast = CropOCR({(40, 200): alternate, (52, 200): alternate})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast))

    def test_conflicting_letter_across_original_and_rectified_crops_blocks_the_reading(self):
        cv2.rectangle(self.frame, (28, 63), (212, 97), (235,) * 3, -1)
        first = OcrResult("H892AT52", .98)
        second = OcrResult("M892AT52", .94)
        fast = CropOCR({(40, 200): first, (72, 224): second})
        specialist = CropOCR({(42, 202): second})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast))

    def test_bad_first_character_cannot_confirm_a_plate_but_the_region_can_flag_a_conflict(self):
        cv2.rectangle(self.frame, (28, 63), (212, 97), (235,) * 3, -1)
        fast = CropOCR({(56, 216): OcrResult("1273PT196", [.83] + [.98] * 8)})
        conflict = OcrResult("T273PT496", .97)
        specialist = CropOCR({(42, 202): conflict, (48, 208): conflict})
        self.assertIsNone(read_plate(self.frame, self.box, specialist, .75, rectify=True, fast_ocr=fast))
        plausible = CropOCR({(42, 202): OcrResult("T273PT196", .97)})
        self.assertIsNone(read_plate(self.frame, self.box, plausible, .75, rectify=True, fast_ocr=fast))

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
