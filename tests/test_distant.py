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
    def test_isolated_plate_keeps_appearance_only_for_one_unambiguous_car(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        camera = Camera("a", "Въезд")
        for cars, expected in (([CAR], .5), ([CAR, (430, 120, 800, 320)], None), ([], None)):
            with self.subTest(cars=cars):
                models = Mock()
                models.vehicles.side_effect = [[], cars, [], []]
                models.readings.side_effect = lambda image, box, cars=cars: [] if box in cars else [PLATE]
                reader = PassageReader(camera, models, Settings((camera,)))
                entries = []
                with patch("plate_reader.tracking.stroke_windows",
                           side_effect=[[], [], [(440, 180, 590, 240)], [(440, 180, 590, 240)]]):
                    for i in range(4):
                        reader.process(frame, i / 2, i / 2, lambda: 2, entries.append)
                self.assertEqual([entry.appeared_at for entry in entries], [expected])

    def test_sign_moves_inside_the_new_vehicle_outline(self):
        camera = Camera("a", "Въезд")
        models = Mock()
        reader = PassageReader(camera, models, Settings((camera,)))
        frame = np.zeros((720, 1280, 3), np.uint8)
        entries = []
        moved = PlateReading(PLATE.text, (510, 200, 578, 222), .98)
        with patch("plate_reader.tracking.stroke_windows", return_value=[(440, 180, 590, 240)]):
            for i in range(4):
                models.vehicles.return_value = [] if i < 2 else [CAR]
                models.readings.return_value = [PLATE if i < 2 else moved]
                reader.process(frame, i / 2, i / 2, lambda: 0, entries.append)
        self.assertEqual(len(entries), 1)
        scene = cv2.imdecode(np.frombuffer(entries[0].vehicle_snapshot, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(scene.shape, (358, 748, 3))

    def test_confirmed_sign_is_replaced_only_after_fresh_agreement(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        camera = Camera("a", "Въезд")
        models = Mock()
        models.vehicles.return_value = []
        reader = PassageReader(camera, models, Settings((camera,)))
        other = PlateReading("Х456МТ77", PLATE.box, .99)
        entries = []
        with patch("plate_reader.tracking.stroke_windows", return_value=[(440, 180, 590, 240)]):
            # One contradictory reading must hide the old label without creating
            # a passage. Two matching readings can replace it in the same spot.
            for i, reading in enumerate([PLATE, PLATE, other, PLATE, PLATE, other, other, PLATE, PLATE]):
                models.readings.return_value = [reading]
                reader.process(frame, i / 2, i / 2, lambda i=i: i / 2, entries.append)
                expected = reading.text if i in (1, 4, 6, 8) else ""
                self.assertEqual(Preview.annotations(reader), ((PLATE.box, expected),))
        self.assertEqual([(e.plate, e.appeared_at, e.read_at) for e in entries],
                         [(PLATE.text, None, .5), (other.text, None, 3), (PLATE.text, None, 4)])

    def test_conflicting_overlapping_window_readings_never_select_the_first_plate(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        camera = Camera("a", "Въезд")
        models = Mock()
        models.vehicles.return_value = []
        reader = PassageReader(camera, models, Settings((camera,)))
        other = PlateReading("А123ВС197", (472, 201, 539, 222), .99)
        entries = []
        windows = [(440, 180, 590, 240), (430, 175, 580, 240)]
        with patch("plate_reader.tracking.stroke_windows", return_value=windows):
            for i in range(2):
                models.readings.side_effect = [[PLATE], [other]]
                reader.process(frame, i / 2, i / 2, lambda i=i: i / 2, entries.append)
        self.assertEqual(entries, [])
        self.assertEqual(Preview.annotations(reader), ())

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

        # The sign alone must survive a long disconnect when its pixels still match.
        for tick in (130, 130.5):
            reader.process(frame, tick, tick, lambda tick=tick: tick, entries.append, connection=2)
        self.assertEqual(Preview.annotations(reader), ((PLATE.box, PLATE.text),))
        self.assertEqual([e.read_at for e in entries], [.4])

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
