import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import httpx
import numpy as np

from plate_reader.config import Settings
from plate_reader.journal import Journal
from plate_reader.models import PlateReading
from plate_reader.web import Operator, create_app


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


class UploadTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(self.folder / "journal.sqlite3")
        operator, password = Operator.temporary()
        app = create_app(journal, operator, list, models=CloseUp(), settings=Settings(()))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        self.assertEqual((await self.client.post("/recognize", content=b"test")).status_code, 302)
        page = await self.client.get("/login")
        csrf = page.text.split('name="csrf" value="')[1].split('"')[0]
        await self.client.post("/login", data={"username": "operator", "password": password, "csrf": csrf})
        page = await self.client.get("/")
        self.headers = {"X-CSRF-Token": page.text.split('name="csrf" value="')[1].split('"')[0]}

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
        self.assertEqual(done["frames"], 1)
        self.assertIn("Записей пока нет.", (await self.client.get("/entries")).text)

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
        self.assertEqual(results[-1]["frames"], 6)
        self.assertIn("Записей пока нет.", (await self.client.get("/entries")).text)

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
