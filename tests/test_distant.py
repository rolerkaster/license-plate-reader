import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from fast_alpr import OcrResult

from plate_reader.config import Camera, Settings
from plate_reader.preview import Preview
from plate_reader.reading import PlateReading, read_plate
from plate_reader.tracking import PassageReader
from plate_reader.uploads import frame_readings

PLATE = PlateReading("А123ВС196", (470, 200, 538, 222), .97)
CAR = (380, 80, 660, 270)


class DistantTest(unittest.TestCase):
    def test_shadow_in_a_bright_scene_can_be_read_without_a_vehicle_outline(self):
        frame = np.full((720, 1280, 3), 240, np.uint8)
        frame[80:270, 380:660] = 20
        frame[204:218, 472:536] = 110
        frame[207:215, 476:532:4] = 15

        class Road:
            def vehicles(self, frame):
                return []

            def readings(self, frame, vehicle):
                x, y, right, bottom = vehicle
                if right - x < 250 and x < 470 and right > 538 and y < 200 and bottom > 222:
                    return [PLATE]
                return []

        self.assertEqual(frame_readings(frame, Road(), .9), [PLATE])
        camera = Camera("a", "Въезд")
        reader = PassageReader(camera, Road(), Settings((camera,)))
        entries = []
        reader.process(np.zeros_like(frame), 0, 0, lambda: 0, entries.append)
        reader.process(frame, .2, .2, lambda: .2, entries.append)
        self.assertEqual(entries, [])
        for tick in (.4, .6):
            reader.process(frame, tick, tick, lambda tick=tick: tick, entries.append)
        self.assertEqual([(e.plate, e.appeared_at) for e in entries], [(PLATE.text, None)])
        self.assertEqual(Preview.annotations(reader), ((PLATE.box, PLATE.text),))

    def test_switching_between_plate_and_car_does_not_duplicate_a_passage(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        camera = Camera("a", "Въезд")
        models = Mock()
        models.readings.return_value = [PLATE]
        reader = PassageReader(camera, models, Settings((camera,)))
        entries = []
        with patch("plate_reader.tracking.stroke_windows", return_value=[(440, 180, 590, 240)]):
            for i, boxes in enumerate([[], [CAR], [CAR], [], [], [CAR]]):
                models.vehicles.return_value = boxes
                reader.process(frame, i / 5, i / 5, lambda i=i: i / 5, entries.append)
                self.assertEqual(len(entries), int(i >= 1))

    def test_small_sloping_plate_requires_two_matching_high_contrast_views(self):
        frame = np.full((50, 90, 3), 20, np.uint8)
        for y in (10, 24):
            cv2.line(frame, (12, y), (77, y + 7), (120,) * 3, 2)
        before = frame.copy()
        box = (10, 7, 80, 34)
        fast = Mock(spec=["predict"])
        fast.predict.return_value = None
        strong = OcrResult("A123BC196", .97)
        for other in (strong, None, OcrResult("A123BC197", .99), OcrResult("A123BC196", .88)):
            views = []

            def predict(image, views=views, other=other):
                if image.shape[1] == 200 and np.ptp(image) > 180:
                    views.append(image.shape)
                    return strong if len(views) == 1 else other
                return None

            with patch("plate_reader.reading.rectify_plate", return_value=None):
                result = read_plate(frame, box, Mock(predict=predict), .75, rectify=True, fast_ocr=fast)
            self.assertEqual(result, PlateReading(PLATE.text, box, .97) if other is strong else None)
            self.assertEqual(len(set(views)), 2)
        np.testing.assert_array_equal(before, frame)
