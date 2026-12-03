import unittest
from functools import partial

import numpy as np

from plate_reader.config import Camera, Settings
from plate_reader.models import Box, PlateReading
from plate_reader.tracking import PassageReader, Recognition

CAR = (200, 100, 300, 200)
TRUCK = (150, 50, 360, 245)


class Scene:
    def vehicles(self, frame: np.ndarray) -> list[Box]:
        marker = int(frame[0, 0, 0])
        return {0: [], 1: [CAR], 2: [TRUCK]}[marker]

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        number = "А123ВС77" if vehicle == CAR else "Х456МТ196"
        return [PlateReading(number, (230, 160, 280, 172), 0.95)]


class PassageTest(unittest.TestCase):
    def exercise(self, frames: list[tuple[float, int, bool]]) -> list[Recognition]:
        camera = Camera("entrance", "Въезд", monitor=1)
        reader = PassageReader(camera, Scene(), Settings((camera,)))
        observations: list[Recognition] = []
        for at, marker, reconnect in frames:
            if reconnect:
                reader.reset()
            image = np.full((300, 400, 3), marker, dtype=np.uint8)
            reader.process(image, at, at, partial(float, at + 0.05), observations.append)
        return observations

    def test_occluding_truck_and_car_each_have_their_own_passage(self):
        rows = self.exercise([(0, 0, False), (0.1, 1, False), (0.4, 1, False),
                              (0.8, 2, False), (1.0, 2, False), (1.2, 1, False), (1.4, 1, False)])
        self.assertEqual([(row.plate, row.appeared_at) for row in rows],
                         [("А123ВС77", 0.1), ("Х456МТ196", 0.8)])
        self.assertAlmostEqual(rows[0].read_at, 0.45)

    def test_reading_after_reconnection_keeps_unknown_appearance_time(self):
        rows = self.exercise([(0, 0, False), (9, 1, True), (9.3, 1, False)])
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0].appeared_at)
        self.assertAlmostEqual(rows[0].read_at, 9.35)
