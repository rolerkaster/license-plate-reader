import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from werkzeug.security import generate_password_hash

from plate_reader.config import Settings
from plate_reader.journal import Journal, Search
from plate_reader.models import PlateReading
from plate_reader.playback import VideoPlayer
from plate_reader.web import Operator, create_app


class Car:
    def vehicles(self, frame):
        return [(0, 0, 240, 160)] if frame.any() else []

    def readings(self, frame, vehicle):
        return [PlateReading("А123ВС77", (30, 100, 210, 140), 0.95)]


class VideoDemoTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.journal = Journal(folder / "demo.sqlite3")
        self.video = folder / "въезд.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter.fourcc(*"MJPG"), 10, (240, 160))
        try:
            self.assertTrue(writer.isOpened())
            for value in (0, 120, 140, 160):
                writer.write(np.full((160, 240, 3), value, np.uint8))
        finally:
            writer.release()
        self.playing = Event()
        self.settings = Settings(cameras=(), analysis_fps=10)

    def test_preview_includes_frames_between_analysis_samples(self):
        settings = Settings(cameras=(), analysis_fps=2)
        player = self.enterContext(VideoPlayer(self.video, 1, settings, Car(), self.journal, self.playing))
        self.playing.set()
        player.thread.join(timeout=3)
        self.assertEqual(player.status()["state"], "done")
        self.assertAlmostEqual(player.preview.frame.mean(), 160, delta=3)
        self.assertEqual(self.journal.search(Search())[0], [])

    def test_bad_first_frame_does_not_promote_a_preview_to_an_analysis_sample(self):
        settings = Settings(cameras=(), analysis_fps=5, preview_fps=10)
        image = np.full((160, 240, 3), 170, np.uint8)
        with patch("cv2.VideoCapture") as capture:
            decoder = capture.return_value
            decoder.get.side_effect = [10, 0, 100, 200]
            decoder.grab.side_effect = [True, True, True, False]
            decoder.retrieve.side_effect = [(False, None), (True, image), (True, image)]
            with VideoPlayer(self.video, 1, settings, Car(), self.journal, self.playing) as player:
                self.playing.set()
                player.thread.join(timeout=3)
                self.assertEqual(player.status()["state"], "done")
                # Only t=0.2 s is an analysis frame. The first valid preview at
                # t=0.1 s cannot provide the second vote for the same plate.
                self.assertEqual(self.journal.search(Search())[0], [])

    def test_bad_file_fails_before_demo_starts(self):
        self.video.write_bytes(b"broken")
        with self.assertRaises(OSError):
            VideoPlayer(self.video, 1, self.settings, Car(), self.journal, self.playing)

    async def test_authenticated_start_runs_both_videos_and_saves_once_per_passage(self):
        players = [self.enterContext(VideoPlayer(self.video, i, self.settings, Car(), self.journal, self.playing))
                   for i in (1, 2)]
        operator = Operator(generate_password_hash("test password"), "testing key")
        app = create_app(self.journal, operator, lambda: [p.status() for p in players],
                         previews={p.camera.id: p for p in players}, playing=self.playing)
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        url = "/frame.jpg?camera=video-1"
        self.assertEqual((await client.get(url)).status_code, 302)
        self.assertEqual((await client.post("/playback", data={"action": "play"})).status_code, 302)
        self.assertFalse(self.playing.is_set())

        def token(page):
            return page.text.split('name="csrf" value="')[1].split('"')[0]

        login = await client.get("/login")
        await client.post("/login", data={"username": "operator", "password": "test password", "csrf": token(login)})
        page = await client.get("/")
        self.assertIn("Запустить", page.text)
        self.assertEqual((await client.post("/playback", data={"action": "play"})).status_code, 400)
        self.assertFalse(self.playing.is_set())
        self.assertEqual(self.journal.search(Search())[0], [])
        response = await client.post("/playback", data={"csrf": token(page), "action": "play"})
        self.assertEqual(response.status_code, 302)
        for player in players:
            player.thread.join(timeout=3)
            self.assertEqual(player.status()["state"], "done")
        entries = await client.get("/entries")
        self.assertEqual(entries.text.count('class="plate">А123ВС 77'), 2)
        for i in (1, 2):
            self.assertIn(f"Видео {i} · въезд.avi", entries.text)
        result = await client.get(url)
        self.assertEqual(result.headers["content-type"], "image/jpeg")
        self.assertEqual(result.headers["cache-control"], "no-store")
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(result.content, np.uint8), cv2.IMREAD_COLOR))
        self.assertEqual((await client.get("/frame.jpg?camera=unknown")).status_code, 404)
