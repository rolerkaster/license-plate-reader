import unittest
from pathlib import Path

import cv2
import numpy as np

from plate_reader.config import Camera, load_settings
from plate_reader.models import Box, PlateReading
from plate_reader.tracking import PassageReader, Recognition

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.json"
CAR = (200, 100, 300, 200)
TRUCK = (150, 50, 360, 245)
CAR_PLATE = PlateReading("А123ВС77", (230, 160, 280, 172), 0.95)
TRUCK_PLATE = PlateReading("Х456МТ196", (175, 200, 235, 215), 0.95)


class Scene:
    def __init__(self) -> None:
        self.detections: dict[Box, PlateReading | None] = {}

    def vehicles(self, frame: np.ndarray) -> list[Box]:
        return list(self.detections)

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        reading = self.detections[vehicle]
        return [reading] if reading is not None else []


class PassageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = load_settings(PILOT_CONFIG)
        self.scene = Scene()
        self.entrance, self.exit = self.settings.cameras
        self.readers = {
            camera.id: PassageReader(camera, self.scene, self.settings)
            for camera in self.settings.cameras
        }
        self.observations: list[Recognition] = []

    def process(self, tick: float, detections: dict[Box, PlateReading | None],
                *, camera: Camera | None = None) -> None:
        self.scene.detections = detections
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        captured_at = 100 + tick
        reader = self.readers[(camera or self.entrance).id]
        reader.process(image, tick, captured_at, lambda: captured_at + 0.125, self.observations.append)

    def test_stationary_car_is_recorded_once_while_plate_remains_readable(self):
        self.process(0, {})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE})
        for quarter in range(3, 13):
            self.process(quarter / 4, {CAR: CAR_PLATE})

        self.assertEqual(len(self.observations), 1)
        row, = self.observations
        self.assertEqual((row.camera_id, row.camera_name, row.plate, row.appeared_at, row.read_at),
                         ("entrance", "Въезд", "А123ВС77", 100.25, 100.625))

    def test_occluding_truck_and_car_each_have_their_own_passage(self):
        self.process(0, {})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE})
        self.process(0.75, {TRUCK: TRUCK_PLATE})
        self.process(1, {TRUCK: TRUCK_PLATE})
        self.process(1.25, {CAR: CAR_PLATE})
        self.process(1.5, {CAR: CAR_PLATE})

        self.assertEqual([(row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("А123ВС77", 100.25, 100.625), ("Х456МТ196", 100.75, 101.125)])

    def test_plate_confirmed_after_occlusion_keeps_first_appearance_time(self):
        self.process(0, {})
        self.process(0.25, {CAR: None})
        self.process(0.5, {TRUCK: TRUCK_PLATE})
        self.process(0.75, {TRUCK: TRUCK_PLATE})
        self.process(1, {CAR: CAR_PLATE})
        self.process(1.25, {CAR: CAR_PLATE})

        self.assertEqual([(row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("Х456МТ196", 100.5, 100.875), ("А123ВС77", 100.25, 101.375)])
        for row, expected_shape in zip(self.observations, ((15, 60, 3), (12, 50, 3))):
            snapshot = cv2.imdecode(np.frombuffer(row.snapshot, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert snapshot is not None, f"Unreadable snapshot for {row.plate}"
            self.assertEqual(snapshot.shape, expected_shape)

    def test_car_reentering_after_leaving_is_recorded_as_a_new_passage(self):
        approaching_edge = (260, 100, 360, 200)
        at_edge = (330, 100, 400, 200)
        edge_plate = PlateReading("А123ВС77", (340, 160, 390, 172), 0.95)
        self.process(0, {})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE})
        self.process(0.75, {approaching_edge: None})
        self.process(1, {at_edge: None})
        self.process(1.25, {})
        self.process(1.5, {at_edge: edge_plate})
        self.process(1.75, {at_edge: edge_plate})

        self.assertEqual([(row.camera_id, row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("entrance", "А123ВС77", 100.25, 100.625),
                          ("entrance", "А123ВС77", 101.5, 101.875)])

    def test_same_plate_on_two_cameras_is_recorded_for_each_camera(self):
        self.process(0, {})
        self.process(0, {}, camera=self.exit)
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE}, camera=self.exit)
        self.process(0.75, {CAR: CAR_PLATE})
        self.process(1, {CAR: CAR_PLATE}, camera=self.exit)
        self.process(1.25, {CAR: CAR_PLATE})
        self.process(1.25, {CAR: CAR_PLATE}, camera=self.exit)

        self.assertEqual([
            (row.camera_id, row.camera_name, row.plate, row.appeared_at, row.read_at)
            for row in self.observations
        ], [
            ("entrance", "Въезд", "А123ВС77", 100.25, 100.875),
            ("exit", "Выезд", "А123ВС77", 100.5, 101.125),
        ])

    def test_reading_after_reconnection_keeps_unknown_appearance_time(self):
        self.process(0, {})
        self.readers[self.entrance.id].reset()
        self.process(9, {CAR: CAR_PLATE})
        self.process(9.25, {CAR: CAR_PLATE})

        self.assertEqual(len(self.observations), 1)
        row, = self.observations
        self.assertIsNone(row.appeared_at)
        self.assertEqual(row.read_at, 109.375)
