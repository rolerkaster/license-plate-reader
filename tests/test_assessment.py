import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from plate_reader.assessment import ExpectedPassage, assess, score_passages
from plate_reader.config import Camera, Settings
from plate_reader.reading import PlateReading
from plate_reader.tracking import Recognition


class EmptyScene:
    def vehicles(self, frame):
        return []

    def readings(self, frame, vehicle):
        return []


class AssessmentTest(unittest.TestCase):
    def test_slow_video_confirms_a_stationary_plate_like_a_continuous_camera(self):
        class ParkedCar:
            def vehicles(self, frame):
                return [(0, 0, 200, 100)]

            def readings(self, frame, vehicle):
                return [PlateReading("А123ВС77", (40, 60, 120, 80), .95)]

        camera = Camera("gate", "Въезд")
        frame = np.zeros((100, 200, 3), np.uint8)
        with patch("plate_reader.assessment.video_frames", return_value=[(0, frame), (1.6, frame)]):
            report = assess(Path("road.avi"), [ExpectedPassage(0, 2, "А123ВС77")], camera, "day",
                            ParkedCar(), Settings((camera,)))
        self.assertEqual(report["counts"]["correct"], 1)

    def test_scoring_distinguishes_errors_misses_duplicates_and_unlabelled_reads(self):
        labelled = [ExpectedPassage(1, 4, "А123ВС77"), ExpectedPassage(5, 6, "Х123МТ77"),
                    ExpectedPassage(8, 9, "М100КК97")]
        recognized = [Recognition("gate", "Въезд", number, None, read_at, b"") for number, read_at in
                      [("А123ВС77", 2), ("А123ВС77", 3), ("Х123МТ97", 5.5), ("М100КК97", 12)]]
        report = score_passages(labelled, recognized)
        self.assertEqual(report["counts"], {"correct": 1, "wrong": 1, "missed": 1, "duplicates": 1,
                                             "unlabelled": 1})

    def test_wrong_read_is_flagged_when_a_correctly_read_car_is_also_visible(self):
        labelled = [ExpectedPassage(1, 4, "А123ВС77"), ExpectedPassage(2, 5, "Х123МТ77")]
        recognized = [
            Recognition("gate", "Въезд", "А123ВС77", None, 2.5, b""),
            Recognition("gate", "Въезд", "Х123МТ97", None, 3.1, b""),
        ]

        report = score_passages(labelled, recognized)

        self.assertEqual(report["passages"][1], {
            "start_s": 2, "end_s": 5, "plate": "Х123МТ77", "result": "wrong",
            "read_plate": "Х123МТ97", "read_s": 3.1, "needs_video_review": True,
        })

    def test_additional_read_is_flagged_when_both_visible_passages_are_matched(self):
        labelled = [ExpectedPassage(1, 4, "А123ВС77"), ExpectedPassage(2, 5, "Х123МТ77")]
        recognized = [
            Recognition("gate", "Въезд", plate, None, read_at, b"")
            for plate, read_at in [("А123ВС77", 2.5), ("Х123МТ77", 3), ("Х123МТ97", 3.1)]
        ]

        report = score_passages(labelled, recognized)

        self.assertEqual(report["additional_reads"], [
            {"result": "unlabelled", "read_s": 3.1, "plate": "Х123МТ97", "needs_video_review": True},
        ])

    def test_report_records_sample_size_and_effective_settings(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / "recording.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (64, 64))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(10):
                    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            camera = Camera("gate", "Въезд", monitor=1)
            settings = Settings(cameras=(camera,), stream_url="https://example.com/stream",
                                analysis_fps=5, confirmation_frames=3)
            report = assess(video, [ExpectedPassage(0, 0.9, "А123ВС77")], camera, "night",
                            EmptyScene(), settings)

        self.assertEqual(report["labelled_passages"], 1)
        self.assertEqual(report["recognition_settings"], {
            "analysis_fps": 5, "inference_threads": 2, "ocr_confidence": 0.75,
            "confirmation_frames": 3, "occlusion_seconds": 1.5,
        })
