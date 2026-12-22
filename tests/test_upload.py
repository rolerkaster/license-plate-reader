import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from plate_reader.config import Settings
from plate_reader.journal import Journal
from plate_reader.models import PlateReading
from plate_reader.proposals import sign_windows
from plate_reader.uploads import frame_readings
from plate_reader.web import Operator, create_app


def plate_image() -> np.ndarray:
    frame = np.full((540, 960, 3), 63, np.uint8)
    cv2.rectangle(frame, (240, 281), (720, 397), (12, 12, 12), -1)
    cv2.rectangle(frame, (245, 286), (715, 392), (255, 255, 255), -1)
    cv2.line(frame, (584, 288), (584, 391), (0, 0, 0), 3)
    for i, character in enumerate("A323BC"):
        size = 2.52 if character.isdigit() else 2.26
        cv2.putText(frame, character, (248 + i * 55, 375), cv2.FONT_HERSHEY_DUPLEX, size,
                    (5, 5, 5), 5, cv2.LINE_AA)
    cv2.putText(frame, "77", (607, 351), cv2.FONT_HERSHEY_DUPLEX, 2.18, (5, 5, 5), 5, cv2.LINE_AA)
    return frame


class CloseUp:
    def vehicles(self, frame):
        return []

    def readings(self, frame, vehicle):
        if not frame.any():
            return []
        return [PlateReading("А123ВС77", (30, 100, 210, 140), 0.95),
                PlateReading("Х456МТ196", (50, 20, 200, 60), 0.6)]


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


class WidePhotoTest(unittest.TestCase):
    def test_extra_windows_are_bounded_and_do_not_bypass_the_ocr_threshold(self):
        image = np.tile(cv2.resize(plate_image(), (400, 225)), (3, 5, 1))
        windows = sign_windows(image)
        self.assertGreater(len(windows), 0)
        self.assertLessEqual(len(windows), 4)
        self.assertEqual(frame_readings(image, CloseUp(), .99), [])
        self.assertEqual(sign_windows(np.full_like(image, 125)), [])

    def test_tilted_and_low_contrast_signs_are_in_the_search_area(self):
        rotation = cv2.getRotationMatrix2D((480, 270), 16, 1)
        for car in (cv2.warpAffine(plate_image(), rotation, (960, 540)),
                    cv2.convertScaleAbs(plate_image(), alpha=.32, beta=130)):
            image = np.full((1520, 2688, 3), 40, np.uint8)
            image[840:1065, 1700:2100] = cv2.resize(car, (400, 225), interpolation=cv2.INTER_AREA)
            windows = sign_windows(image)
            self.assertTrue(any(x < 1820 and y < 945 and r > 1990 and b > 1020 for x, y, r, b in windows))

    def test_detected_nearby_car_does_not_hide_another_distant_sign(self):
        image = np.full((1520, 2688, 3), 40, np.uint8)
        image[840:1065, 1700:2100] = cv2.resize(plate_image(), (400, 225), interpolation=cv2.INTER_AREA)
        nearby = PlateReading("Х456МТ196", (300, 490, 620, 560), .96)
        distant = PlateReading("А323ВС77", (1800, 957, 2000, 1006), .98)

        class Road(CloseUp):
            def readings(self, frame, vehicle):
                x, _, right, _ = vehicle
                if right - x == 2688:
                    return [nearby]
                if right - x <= 600 and x <= 1800 and right >= 2000:
                    return [distant]
                return []

        self.assertCountEqual(frame_readings(image, Road(), .9), [nearby, distant])

    def test_small_sign_gets_a_second_chance_at_original_resolution(self):
        image = np.full((1520, 2688, 3), 40, np.uint8)
        image[840:1065, 1700:2100] = cv2.resize(plate_image(), (400, 225), interpolation=cv2.INTER_AREA)
        plate = PlateReading("А323ВС77", (1800, 957, 2000, 1006), .98)

        class DistantPlate(CloseUp):
            def readings(self, frame, vehicle):
                x, y, right, bottom = vehicle
                if (right - x <= 600 and x <= 1800 and right >= 2000 and y <= 957
                        and bottom >= 1006 and frame[960, 1810, 0] > 220):
                    return [plate]
                return []

        self.assertEqual(frame_readings(image, DistantPlate(), .9), [plate])


class UploadTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(self.folder / "journal.sqlite3")
        operator, password = Operator.temporary()
        self.models = CloseUp()
        app = create_app(journal, operator, list, models=self.models, settings=Settings(()))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        self.assertEqual((await self.client.post("/recognize", content=b"test")).status_code, 302)
        page = await self.client.get("/login")
        csrf = page.text.split('name="csrf" value="')[1].split('"')[0]
        await self.client.post("/login", data={"username": "operator", "password": password, "csrf": csrf})
        page = await self.client.get("/")
        self.assertIn('data-max-bytes="209715200"', page.text)
        self.assertIn("до 200 МиБ", page.text)
        self.headers = {"X-CSRF-Token": page.text.split('name="csrf" value="')[1].split('"')[0]}

    async def test_conflicting_readings_at_the_same_position_are_not_two_cars(self):
        car = (5, 65, 230, 160)
        self.models.vehicles = lambda frame: [car]

        def detect(frame, box):
            if box == car:
                return [PlateReading("А123ВС77", (30, 100, 210, 140), 0.99)]
            return [PlateReading("А128ВС77", (32, 99, 208, 142), 0.97),
                    PlateReading("Х456МТ196", (50, 20, 200, 60), 0.89)]

        self.models.readings = detect
        image = cv2.imencode(".png", np.full((160, 240, 3), 155, np.uint8))[1]
        result = await self.client.post("/recognize", headers=self.headers, content=image.tobytes())
        self.assertEqual([r["plate"] for r in events(result) if "plate" in r], ["Х456МТ 196"])

    async def test_closeup_photo_returns_only_confident_readings_without_creating_a_passage(self):
        photo = cv2.imencode(".png", np.random.default_rng(42).integers(256, size=(160, 240, 3), dtype=np.uint8))[1]
        self.assertEqual((await self.client.post("/recognize", content=photo.tobytes())).status_code, 400)
        response = await self.client.post("/recognize", headers=self.headers, content=photo.tobytes())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        result, done = events(response)
        self.assertEqual(result["plate"], "А123ВС 77")
        self.assertIsNone(result["seconds"])
        crop = cv2.imdecode(np.frombuffer(base64.b64decode(result["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(crop.shape, (40, 180, 3))
        scene = cv2.imdecode(np.frombuffer(base64.b64decode(result["vehicle"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(scene.shape, (160, 240, 3))
        self.assertEqual(done["frames"], 1)
        self.assertIn("Записей пока нет.", (await self.client.get("/entries")).text)

    async def test_each_plate_gets_its_own_vehicle_even_when_read_on_the_whole_photo(self):
        image = np.zeros((200, 600, 3), np.uint8)
        image[20:180, 30:260] = 70
        image[20:180, 340:570] = 170
        self.models.vehicles = lambda frame: [(340, 20, 570, 180), (30, 20, 260, 180)]
        self.models.readings = lambda frame, box: [] if box[0] else [
            PlateReading("А123ВС77", (90, 130, 200, 160), .98),
            PlateReading("Х456МТ196", (390, 125, 480, 155), .97)]
        photo = cv2.imencode(".png", image)[1].tobytes()
        response = await self.client.post("/recognize", headers=self.headers, content=photo)
        first, second, _ = events(response)
        for result, color in [(first, 70), (second, 170)]:
            data = np.frombuffer(base64.b64decode(result["vehicle"]), np.uint8)
            car = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.assertEqual(car.shape, (196, 266, 3))
            np.testing.assert_allclose(car[90, 100], color, atol=2)

    async def test_frozen_frame_can_be_read_without_writing_a_temporary_file(self):
        image = np.full((160, 240, 3), 155, np.uint8)
        photo = cv2.imencode(".jpg", image)[1].tobytes()

        async def chunks():
            yield photo[:1]
            yield photo[1:4]
            yield photo[4:]

        with patch("tempfile.tempdir", str(self.folder / "nonexistent")):
            response = await self.client.post("/recognize", headers=self.headers, content=chunks())
        self.assertEqual(events(response)[0]["plate"], "А123ВС 77")

    async def test_large_photo_preserves_detail_for_manual_review(self):
        image = np.full((300, 1120, 3), 225, np.uint8)
        cv2.putText(image, "A123BC77", (72, 220), cv2.FONT_HERSHEY_DUPLEX, 6, (5, 5, 5), 10)
        self.models.readings = lambda frame, box: [PlateReading("А123ВС77", (60, 40, 1060, 260), .97)]
        photo = cv2.imencode(".png", image)[1]
        result = await self.client.post("/recognize", headers=self.headers, content=photo.tobytes())
        data = np.frombuffer(base64.b64decode(events(result)[0]["jpeg"]), np.uint8)
        crop = cv2.imdecode(data, cv2.IMREAD_COLOR)
        self.assertEqual(crop.shape, (220, 1000, 3))
        self.assertLess(float(cv2.absdiff(crop, image[40:260, 60:1060]).mean()), 1)

    async def test_video_returns_media_time_and_one_result_per_number(self):
        path = self.folder / "тест.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 6, (240, 160))
        try:
            for value in (0, 0, 140, 180, 140, 120):
                writer.write(np.full((160, 240, 3), value, np.uint8))
        finally:
            writer.release()
        response = await self.client.post("/recognize", headers=self.headers, content=path.read_bytes())
        self.assertEqual(response.status_code, 200)
        results = events(response)
        found, = [event for event in results if "plate" in event]
        self.assertEqual(found["plate"], "А123ВС 77")
        self.assertAlmostEqual(found["seconds"], 0.5, places=2)
        scene = cv2.imdecode(np.frombuffer(base64.b64decode(found["scene"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(scene.shape, (160, 240, 3))
        self.assertTrue(results[-1]["done"])
        vehicle = cv2.imdecode(np.frombuffer(base64.b64decode(found["vehicle"]), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(vehicle.shape, scene.shape)
        self.assertAlmostEqual(vehicle.mean(), 180, delta=3)
        self.assertEqual(results[-1]["frames"], 6)
        self.assertIn("Записей пока нет.", (await self.client.get("/entries")).text)

    async def test_repeated_video_frames_save_work_only_after_confirmation(self):
        path = self.folder / "static.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 6, (240, 160))
        try:
            for value in (0, 60, 180):
                for _ in range(4):
                    writer.write(np.full((160, 240, 3), value, np.uint8))
        finally:
            writer.release()
        observed = []

        def detect(frame, box):
            value = int(frame[0, 0, 0])
            observed.append(value)
            if not value:
                return []
            text = "А123ВС77" if value < 128 else "Х456МТ196"
            return [PlateReading(text, (30, 100, 210, 140), .96)]

        self.models.readings = detect
        response = await self.client.post("/recognize", headers=self.headers, content=path.read_bytes())
        results = events(response)
        self.assertEqual([r["plate"] for r in results if "plate" in r], ["А123ВС 77", "Х456МТ 196"])
        self.assertEqual([r["frames"] for r in results if "position" in r], list(range(1, 13)))
        self.assertEqual(len(observed), 5)

    async def test_alternating_region_at_one_position_never_confirms_either_version(self):
        path = self.folder / "conflict.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 6, (240, 160))
        try:
            for value in (50, 180, 50, 180):
                writer.write(np.full((160, 240, 3), value, np.uint8))
        finally:
            writer.release()

        def detect(frame, box):
            plate = "А123ВС77" if frame[0, 0, 0] < 128 else "А123ВС777"
            return [PlateReading(plate, (30, 100, 210, 140), 0.96)]

        self.models.readings = detect
        response = await self.client.post("/recognize", headers=self.headers, content=path.read_bytes())
        self.assertEqual([r["plate"] for r in events(response) if "plate" in r], [])

    async def test_native_inference_error_returns_a_safe_result_and_releases_the_next_upload(self):
        class InferenceFailure(Exception):
            pass

        def fail(frame):
            raise InferenceFailure("private model input")

        photo = cv2.imencode(".png", np.full((160, 240, 3), 155, np.uint8))[1].tobytes()
        with patch.object(self.models, "vehicles", fail):
            response = await self.client.post("/recognize", headers=self.headers, content=photo)
        self.assertIn("error", events(response)[0])
        self.assertNotIn("private", response.text)
        retry = await self.client.post("/recognize", headers=self.headers, content=photo)
        self.assertEqual(events(retry)[0]["plate"], "А123ВС 77")

    async def test_rejects_bad_files_and_recovers_for_empty_scene(self):
        response = await self.client.post("/recognize", headers=self.headers, content=b"#EXTM3U")
        self.assertEqual(response.status_code, 415)
        response = await self.client.post("/recognize", headers=self.headers, content=b"\xff\xd8\xffbroken")
        self.assertIn("error", events(response)[0])
        headers = self.headers | {"Content-Length": str(201 * 1024 * 1024)}
        response = await self.client.post("/recognize", headers=headers, content=b"hi")
        self.assertEqual(response.status_code, 413)
        empty = cv2.imencode(".png", np.zeros((160, 240, 3), np.uint8))[1]
        response = await self.client.post("/recognize", headers=self.headers, content=empty.tobytes())
        self.assertEqual(events(response), [{"done": True, "frames": 1}])
