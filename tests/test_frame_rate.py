import re
import unittest
from os import environ
from pathlib import Path
from sqlite3 import OperationalError
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
import numpy as np

from plate_reader.config import Camera, Settings, load_settings
from plate_reader.journal import Journal
from plate_reader.streams import CameraImage, CameraWorker
from plate_reader.web import create_app


class FrameRateTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.journal = Journal(Path(self.enterContext(TemporaryDirectory())) / "journal.db")
        self.settings = Settings((Camera("a", "Въезд", 1), Camera("b", "Выезд", 2)))
        self.workers = self.make_workers()

    def make_workers(self):
        saved = self.journal.camera_fps()
        return {c.id: CameraWorker(c, self.settings, Mock(), self.journal, fps=saved.get(c.id))
                for c in self.settings.cameras}

    async def test_camera_picker_saves_only_valid_changes_and_restores_auto(self):
        app = create_app(self.journal, lambda: [w.status() for w in self.workers.values()], previews=self.workers)
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        page = (await client.get("/")).text
        self.assertEqual(page.count('class="fps-mode"'), 2)
        self.assertEqual(page.count('value="auto" selected'), 2)
        csrf = re.search(r'data-csrf="([^"]+)"', page)[1]
        url = "/camera-fps"
        form = {"camera": "a", "fps": "10", "csrf": csrf}
        self.assertEqual((await client.post(url, data=dict(form, csrf="bad"))).status_code, 400)
        self.assertEqual((await client.post(url, data=dict(form, camera="missing"))).status_code, 404)
        for value in ("", "0", "7", "30.5", "31", "NaN"):
            self.assertEqual((await client.post(url, data=dict(form, fps=value))).status_code, 400)
        with patch.object(self.journal, "set_camera_fps", side_effect=OperationalError):
            self.assertEqual((await client.post(url, data=form)).status_code, 503)
        self.assertIsNone(self.workers["a"].status()["fps_mode"])
        for fps in (5, 10, 15, 20, 25, 30):
            result = await client.post(url, data=dict(form, fps=str(fps)))
            self.assertEqual(result.json()["fps_mode"], fps)
            a, b = (await client.get("/camera-status")).json()
            self.assertEqual((a["fps_mode"], a["requested_fps"]), (fps, fps))
            self.assertEqual((b["fps_mode"], b["requested_fps"]), (None, 30))
            self.assertEqual(self.make_workers()["a"].status()["fps_mode"], fps)
        self.assertIn('value="30" selected', (await client.get("/")).text)
        self.assertIsNone((await client.post(url, data=dict(form, fps="auto"))).json()["fps_mode"])
        self.assertEqual(self.journal.camera_fps(), {})

    def test_auto_starts_at_30_and_preserves_jittered_frames(self):
        settings = load_settings(Path(__file__).resolve().parents[1] / "config.example.json")
        worker = CameraWorker(settings.cameras[0], settings, Mock(), self.journal)
        self.assertEqual(worker.status()["requested_fps"], 30)
        self.assertEqual(settings.analysis_fps, 6)
        clock = 100
        sample = CameraImage(np.zeros((40, 60, 3), np.uint8))

        def stream(*args, fps):
            nonlocal clock
            self.assertEqual(fps, 30)
            for i in range(120):
                clock = 100 + i / 30 + (.025 if i % 3 == 1 else 0)
                yield sample
            self.assertEqual(len(worker.preview_at), 120)
            worker.stop()

        with patch("plate_reader.streams.http_frames", stream), patch("plate_reader.streams.monotonic", lambda: clock):
            worker.capture()

    def test_live_rate_changes_reopen_only_the_target_stream_without_reporting_failures(self):
        worker = self.workers["a"]
        requests = []
        sample = CameraImage(np.zeros((40, 60, 3), np.uint8))

        def stream(*args, fps):
            requests.append(fps)
            yield sample
            if len(requests) == 1:
                worker.set_fps(10)
            elif len(requests) == 2:
                worker.set_fps(None)
            else:
                worker.stop()
            yield sample
            self.fail("continued using the old stream")

        with patch("plate_reader.streams.http_frames", stream), patch.object(worker.stop_event, "wait") as wait:
            worker.capture()
        wait.assert_not_called()
        self.assertEqual(requests, [30, 10, 30])
        self.assertEqual(worker.status()["reconnects"], 0)

    def test_auto_lowers_the_rate_on_slow_input_then_probes_a_faster_rate_while_live(self):
        worker = self.workers["a"]
        clock = 100
        requests = []
        opened_at = []
        sample = CameraImage(np.zeros((40, 60, 3), np.uint8))

        def stream(*args, fps):
            nonlocal clock
            requests.append(fps)
            opened_at.append(clock)
            if len(requests) == 5:
                worker.stop()
                return
            speed = 8 if fps == 30 else fps
            for _ in range(speed * 150):
                clock += 1 / speed
                yield sample
            self.fail("auto did not adapt during an open stream")

        with patch("plate_reader.streams.http_frames", stream), patch("plate_reader.streams.monotonic", lambda: clock):
            worker.capture()
        self.assertEqual(requests, [30, 15, 30, 15, 30])
        self.assertAlmostEqual(opened_at[1] - opened_at[0], 12, delta=1)
        self.assertAlmostEqual(opened_at[2] - opened_at[1], 60, delta=1)
        self.assertAlmostEqual(opened_at[4] - opened_at[3], 120, delta=1)
        self.assertEqual(worker.status()["reconnects"], 0)

    def test_manual_rate_does_not_change_after_a_short_drop(self):
        worker = self.workers["b"]
        worker.set_fps(25)
        requests = []

        def stream(*args, fps):
            requests.append(fps)
            if len(requests) == 2:
                worker.stop()
                return
            yield CameraImage(np.zeros((40, 60, 3), np.uint8))
            raise httpx.ReadError("dropped")

        with patch("plate_reader.streams.http_frames", stream), patch.object(worker.stop_event, "wait"):
            worker.capture()
        self.assertEqual(requests, [25, 25])
        self.assertEqual(worker.status()["reconnects"], 1)

    def test_rtsp_changes_only_preview_rate_without_reopening_stream(self):
        camera = Camera("c", "Шлагбаум", rtsp_env="TEST_RTSP")
        worker = CameraWorker(camera, Settings((camera,)), Mock(), self.journal)
        clock = 100
        sample = CameraImage(np.zeros((40, 60, 3), np.uint8))

        def stream(*args):
            nonlocal clock
            for mode, expected in ((None, 30), (5, 5), (None, 30)):
                worker.set_fps(mode)
                self.assertIsNone(worker.status()["requested_fps"])
                before = len(worker.preview_at)
                for _ in range(30):
                    clock += 1 / 30
                    yield sample
                self.assertEqual(len(worker.preview_at) - before, expected)
            worker.stop()

        with (
            patch.dict(environ, TEST_RTSP="rtsp://example.test"),
            patch("plate_reader.streams.rtsp_frames", stream),
            patch("plate_reader.streams.monotonic", lambda: clock),
        ):
            worker.capture()
        self.assertEqual(worker.status()["reconnects"], 0)
