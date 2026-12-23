import unittest
from pathlib import Path

import cv2
import numpy as np

from plate_reader.config import load_settings
from plate_reader.models import Box, PlateReading
from plate_reader.preview import Preview
from plate_reader.tracking import PassageReader, Recognition

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.json"
CAR = (200, 100, 300, 200)
TRUCK = (185, 85, 315, 215)
CAR_PLATE = PlateReading("А123ВС77", (230, 160, 280, 172), 0.95)
TRUCK_PLATE = PlateReading("Х456МТ196", (188, 202, 248, 214), 0.95)
PLATE_BANDS = {"А123ВС77": (64, 224), "Х456МТ196": (224, 64)}


class Scene:
    def __init__(self) -> None:
        self.detections: dict[Box, PlateReading | None] = {}

    def vehicles(self, frame: np.ndarray) -> list[Box]:
        return list(self.detections)

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        reading = self.detections[vehicle]
        return [reading] if reading is not None else []


class PassageTest(unittest.TestCase):
    def test_single_misread_during_motion_does_not_duplicate_a_passage(self):
        self.process(0, {})
        for tick, plate in enumerate((CAR_PLATE, CAR_PLATE, TRUCK_PLATE, CAR_PLATE, CAR_PLATE), 1):
            x = 100 + 15 * tick
            car = (x, 100, x + 100, 200)
            reading = PlateReading(plate.text, (x + 30, 160, x + 80, 172), .95)
            self.process(tick / 4, {car: reading})

        self.assertEqual([(r.plate, r.appeared_at) for r in self.observations], [(CAR_PLATE.text, 100.25)])
        self.assertEqual(Preview.annotations(self.readers["entrance"]), ((car, CAR_PLATE.text),))

    def test_next_car_in_same_box_must_earn_its_own_confirmation(self):
        other = PlateReading("Х456МТ196", CAR_PLATE.box, .97)
        for i, reading in enumerate((CAR_PLATE, CAR_PLATE, other, CAR_PLATE, CAR_PLATE, other, other)):
            self.process(i / 2, {CAR: reading})
            self.assertEqual(self.readers["entrance"].visible[0].recorded, i in (1, 4, 6))
        self.assertEqual([(r.plate, r.appeared_at) for r in self.observations],
                         [(CAR_PLATE.text, None), (other.text, 102.5)])

    def test_slow_analysis_keeps_a_stationary_vote_only_on_a_continuous_stream(self):
        self.process(0, {CAR: CAR_PLATE}, connection=1)
        self.process(1.6, {CAR: CAR_PLATE}, connection=2)
        self.assertEqual(self.observations, [])
        self.process(3.2, {CAR: CAR_PLATE}, connection=2)
        self.assertEqual(len(self.observations), 1)

    def test_unreadable_replacement_does_not_display_the_previous_label(self):
        self.process(0, {CAR: CAR_PLATE})
        self.process(.5, {CAR: CAR_PLATE})
        self.process(1, {CAR: None})
        self.assertEqual(Preview.annotations(self.readers["entrance"]), ((CAR, ""),))
        self.process(1.5, {CAR: CAR_PLATE})
        self.assertEqual(Preview.annotations(self.readers["entrance"]), ((CAR, CAR_PLATE.text),))
        self.assertEqual(len(self.observations), 1)

    def test_long_stall_never_combines_two_single_readings(self):
        self.process(0, {CAR: CAR_PLATE}, connection=1)
        self.process(2.1, {CAR: CAR_PLATE}, connection=1)
        self.assertEqual(self.observations, [])

    def setUp(self) -> None:
        settings = load_settings(PILOT_CONFIG)
        self.scene = Scene()
        self.readers = {
            camera.id: PassageReader(camera, self.scene, settings)
            for camera in settings.cameras
        }
        self.observations: list[Recognition] = []

    def process(self, frame_time: float, detections: dict[Box, PlateReading | None],
                *, camera_id: str = "entrance", connection: int | None = None) -> None:
        self.scene.detections = detections
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        for reading in detections.values():
            if reading is None:
                continue
            left, top, right, bottom = reading.box
            middle = (left + right) // 2
            left_band, right_band = PLATE_BANDS[reading.text]
            image[top:bottom, left:middle] = left_band
            image[top:bottom, middle:right] = right_band
        captured_at = 100 + frame_time
        reader = self.readers[camera_id]
        reader.process(image, frame_time, captured_at, lambda: captured_at + 0.125, self.observations.append,
                       connection=connection)

    def test_stationary_car_is_recorded_once_while_plate_remains_readable(self):
        self.process(0, {})
        for quarter in range(1, 13):
            self.process(quarter / 4, {CAR: CAR_PLATE})

        self.assertEqual(len(self.observations), 1)
        row, = self.observations
        self.assertEqual((row.camera_id, row.camera_name, row.plate, row.appeared_at, row.read_at),
                         ("entrance", "Въезд", "А123ВС77", 100.25, 100.625))

    def test_parked_car_is_recorded_once_across_detection_gaps_and_region_misreads(self):
        frame = np.zeros((300, 400, 3), np.uint8)
        cv2.rectangle(frame, (200, 100), (299, 199), (140, 140, 140), -1)
        cv2.putText(frame, "A123BC186", (230, 170), cv2.FONT_HERSHEY_SIMPLEX, .26, (0, 0, 0))
        reader = self.readers["entrance"]
        for second in range(19):
            plate = {0: "А123ВС186", 5: "А123ВС188", 17: "А123ВС186"}.get(second)
            self.scene.detections = {CAR: PlateReading(plate, CAR_PLATE.box, .95)} if plate else {}
            for ts in (second, second + .5):
                reader.process(frame, ts, ts, lambda t=ts: t, self.observations.append)
        self.assertEqual([row.plate for row in self.observations], ["А123ВС186"])

    def test_journal_keeps_a_sharp_original_when_confirming_frames_have_close_scores(self):
        car = (100, 50, 390, 285)
        box = (145, 190, 345, 230)
        frame = np.zeros((300, 400, 3), np.uint8)
        sign = frame[190:230, 145:345]
        sign[:] = 225
        cv2.putText(sign, "A123BC77", (5, 33), cv2.FONT_HERSHEY_DUPLEX, 1.2, (12, 12, 12), 2)
        blurred = cv2.GaussianBlur(frame, (19, 3), 5)
        frame[75:150, 125:300] = 180
        reader = self.readers["entrance"]
        for ts, photo, score in [(1, blurred, .96), (1.25, frame, .95)]:
            self.scene.detections = {car: PlateReading("А123ВС77", box, score)}
            reader.process(photo, ts, ts, lambda t=ts: t, self.observations.append)
        row, = self.observations
        self.assertEqual(row.read_at, 1.25)
        snapshot = cv2.imdecode(np.frombuffer(row.snapshot, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(snapshot.shape, sign.shape)
        self.assertLess(float(cv2.absdiff(snapshot, sign).mean()), 2.0)
        car_image = cv2.imdecode(np.frombuffer(row.vehicle_snapshot, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(car_image.shape, (273, 323, 3))
        self.assertLess(float(cv2.absdiff(car_image, frame[27:, 77:]).mean()), 2.0)

    def test_stationary_plate_reconfirmed_in_place_after_a_stream_stall_is_not_duplicated(self):
        self.process(0, {CAR: CAR_PLATE})
        self.process(0.25, {CAR: CAR_PLATE})
        # No frames at all for seven seconds on the same connection.
        self.process(7.25, {CAR: None})
        self.process(7.5, {CAR: CAR_PLATE})
        self.process(7.75, {CAR: CAR_PLATE})
        self.assertEqual([row.plate for row in self.observations], ["А123ВС77"])

    def test_new_car_in_the_same_position_after_a_stall_is_a_new_passage(self):
        replacement = PlateReading("Х456МТ196", CAR_PLATE.box, 0.97)
        self.process(0, {CAR: CAR_PLATE})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(7, {CAR: replacement})
        self.process(7.25, {CAR: replacement})
        self.assertEqual([(row.plate, row.appeared_at) for row in self.observations],
                         [("А123ВС77", None), ("Х456МТ196", None)])

    def test_returning_car_after_reconnect_is_recorded_if_it_moved_or_the_road_was_empty(self):
        elsewhere = (20, 100, 120, 200)
        shifted = PlateReading(CAR_PLATE.text, (50, 160, 100, 172), .95)
        for tick in (0, .4):
            self.process(tick, {CAR: CAR_PLATE}, connection=1)
        for tick in (4, 4.4):
            self.process(tick, {elsewhere: shifted}, connection=2)
        self.process(5, {}, connection=2)
        for tick in (7, 7.4):
            self.process(tick, {elsewhere: shifted}, connection=3)
        self.assertEqual([row.plate for row in self.observations], [CAR_PLATE.text] * 3)

    def test_seen_empty_road_or_new_connection_does_not_hide_a_returning_car(self):
        for start in (0, 7, 14):
            if start == 7:
                self.process(5, {})
            if start == 14:
                self.readers["entrance"].reset()
            self.process(start, {CAR: CAR_PLATE})
            self.process(start + 0.25, {CAR: CAR_PLATE})
        self.assertEqual([row.plate for row in self.observations], ["А123ВС77"] * 3)

    def test_occluding_truck_and_car_each_have_their_own_passage(self):
        self.process(0, {})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE})
        self.process(0.75, {TRUCK: None})
        self.process(1, {TRUCK: TRUCK_PLATE})
        self.process(1.25, {TRUCK: TRUCK_PLATE})
        self.process(1.5, {CAR: CAR_PLATE})
        self.process(1.75, {CAR: CAR_PLATE})

        self.assertEqual([(row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("А123ВС77", 100.25, 100.625), ("Х456МТ196", 100.75, 101.375)])

    def test_single_misread_on_larger_detection_does_not_duplicate_passage(self):
        low_car_plate = PlateReading("А123ВС77", TRUCK_PLATE.box, 0.95)
        self.process(0, {})
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE})
        self.process(0.75, {TRUCK: TRUCK_PLATE})
        self.process(1, {TRUCK: low_car_plate})
        self.process(1.25, {TRUCK: low_car_plate})

        self.assertEqual([(row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("А123ВС77", 100.25, 100.625)])

    def test_plate_confirmed_after_occlusion_keeps_first_appearance_time(self):
        self.process(0, {})
        self.process(0.25, {CAR: None})
        self.process(0.5, {TRUCK: TRUCK_PLATE})
        self.process(0.75, {TRUCK: TRUCK_PLATE})
        self.process(1, {CAR: CAR_PLATE})
        self.process(1.25, {CAR: CAR_PLATE})

        self.assertEqual([(row.plate, row.appeared_at, row.read_at) for row in self.observations],
                         [("Х456МТ196", 100.5, 100.875), ("А123ВС77", 100.25, 101.375)])
        for row in self.observations:
            snapshot = cv2.imdecode(np.frombuffer(row.snapshot, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert snapshot is not None, f"Unreadable snapshot for {row.plate}"
            height, width = snapshot.shape
            np.testing.assert_allclose(snapshot[height // 2, [width // 4, 3 * width // 4]],
                                       PLATE_BANDS[row.plate], atol=8)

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
        self.process(0, {}, camera_id="exit")
        self.process(0.25, {CAR: CAR_PLATE})
        self.process(0.5, {CAR: CAR_PLATE}, camera_id="exit")
        self.process(0.75, {CAR: CAR_PLATE})
        self.process(1, {CAR: CAR_PLATE}, camera_id="exit")
        self.process(1.25, {CAR: CAR_PLATE})
        self.process(1.25, {CAR: CAR_PLATE}, camera_id="exit")

        self.assertEqual([
            (row.camera_id, row.camera_name, row.plate, row.appeared_at, row.read_at)
            for row in self.observations
        ], [
            ("entrance", "Въезд", "А123ВС77", 100.25, 100.875),
            ("exit", "Выезд", "А123ВС77", 100.5, 101.125),
        ])

    def test_reading_after_reconnection_keeps_unknown_appearance_time(self):
        self.process(0, {})
        self.readers["entrance"].reset()
        self.process(9, {CAR: CAR_PLATE})
        self.process(9.25, {CAR: CAR_PLATE})

        self.assertEqual(len(self.observations), 1)
        row, = self.observations
        self.assertIsNone(row.appeared_at)
        self.assertEqual(row.read_at, 109.375)
