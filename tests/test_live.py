import asyncio
import re
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import cv2
import httpx
import numpy as np

from plate_reader.config import Camera, Settings
from plate_reader.journal import Journal
from plate_reader.models import PlateReading
from plate_reader.preview import Preview
from plate_reader.streams import CameraWorker, Frame, Overlay, mjpeg_frames
from plate_reader.tracking import PassageReader
from plate_reader.web import create_app


class Car:
    def vehicles(self, frame):
        return [(10, 30, 230, 150)]

    def readings(self, frame, vehicle):
        plate = "А123ВС77" if frame[0, 0, 0] < 128 else "Х456МТ196"
        return [PlateReading(plate, (30, 100, 210, 140), 0.95)]


class StreamTest(unittest.TestCase):
    def test_long_reconnect_reuses_only_a_visually_unchanged_parked_passage(self):
        camera = Camera("a", "Въезд", 1)
        reader = PassageReader(camera, Car(), Settings((camera,)))
        parked = np.full((160, 240, 3), 60, np.uint8)
        parked[40:85, 25:210] = 150
        parked[100:140, 30:210] = 220
        cv2.putText(parked, "A123BC77", (35, 128), cv2.FONT_HERSHEY_DUPLEX, 1, (20,) * 3, 2)
        entries = []

        def process(tick, connection, frame):
            reader.process(frame, tick, tick, lambda: tick, entries.append, connection=connection)
            return Preview.annotations(reader)[0][1]

        process(0, 1, parked)
        self.assertEqual(process(.5, 1, parked), "А123ВС77")
        # A VPN outage can exceed two minutes. Reconfirm from fresh frames.
        resumed = cv2.add(parked, (5, 5, 5, 0))
        self.assertEqual(process(125, 2, resumed), "")
        self.assertEqual(process(125.5, 2, resumed), "А123ВС77")
        self.assertEqual([row.read_at for row in entries], [.5])

        # The same plate and detector box alone cannot bridge a long outage.
        changed = parked.copy()
        changed[40:85, 25:210] = 0
        process(250, 3, changed)
        process(250.5, 3, changed)
        self.assertEqual([row.read_at for row in entries], [.5, 250.5])

    def test_unchanged_vehicle_without_readable_plate_keeps_its_yellow_box_between_frames(self):
        camera = Camera("a", "Въезд", 1)
        models = Mock(vehicles=Mock(return_value=[(10, 30, 230, 150)]), readings=Mock(return_value=[]))
        reader = PassageReader(camera, models, Settings((camera,)))
        image = np.random.default_rng(42).integers(0, 255, (160, 240, 3), dtype=np.uint8)
        reader.process(image, 0, 0, lambda: 0, self.fail)
        overlay = Overlay.capture(0, image, reader)
        self.assertEqual(overlay.for_frame(.7, image), (((10, 30, 230, 150), ""),))
        self.assertEqual(overlay.for_frame(.7, np.roll(image, 40, axis=1)), ())
        self.assertEqual(overlay.for_frame(2, image), ())

    def test_busy_journal_retries_the_original_confirmation_without_a_new_frame(self):
        from sqlite3 import OperationalError

        camera = Camera("a", "Въезд", 1)
        journal = Mock()
        journal.append.side_effect = [OperationalError("busy"), None]
        worker = CameraWorker(camera, Settings((camera,)), Car(), journal)
        image = np.zeros((160, 240, 3), np.uint8)
        samples = iter([Frame(image, tick, tick, 1) for tick in (1, 1.5)])

        def advance(*args):
            worker.latest = next(samples, None)
            if worker.latest is None:
                worker.stop()
            return worker.latest

        with patch.object(worker, "wait_for_frame", side_effect=advance):
            worker.recognize()
        first, second = journal.append.call_args_list
        self.assertIs(first.args[0], second.args[0])
        self.assertEqual(worker.analysis_errors, 0)

    def test_stationary_number_remains_visible_at_vpn_rates_only_while_its_pixels_match(self):
        camera = Camera("a", "Въезд", 1)
        reader = PassageReader(camera, Car(), Settings((camera,), max_fps=2))
        frame = np.full((160, 240, 3), 50, np.uint8)
        sign = frame[100:140, 30:210]
        sign[:] = 200
        cv2.putText(sign, "A123BC77", (5, 28), cv2.FONT_HERSHEY_DUPLEX, 1, (20,) * 3, 2)
        entries = []
        reader.process(frame, 0, 0, lambda: 0, entries.append)
        pending = Overlay.capture(0, frame, reader)
        self.assertEqual(pending.for_frame(.5, frame), ())
        reader.process(frame, .5, .5, lambda: .5, entries.append)
        confirmed = Overlay.capture(.5, frame, reader)
        annotation = (((10, 30, 230, 150), "А123ВС77"),)
        for delay in (.5, 1, 1.4):
            # Snow, lighting and the camera clock can change outside the sign.
            fresh = cv2.add(frame, (5, 5, 5, 0))
            fresh[:75] = 220
            self.assertEqual(confirmed.for_frame(.5 + delay, fresh), annotation)
        self.assertEqual(confirmed.for_frame(.4, frame), ())
        self.assertEqual(confirmed.for_frame(2.6, frame), ())
        self.assertEqual(confirmed.for_frame(1, frame[:150]), ())
        self.assertEqual(confirmed.for_frame(1, np.roll(frame, 12, axis=1)), ())
        different = frame.copy()
        different[100:140, 158:210] = 200
        self.assertEqual(confirmed.for_frame(1, different), ())
        self.assertEqual(len(entries), 1)

    def test_fragmented_jpeg_markers_and_coalesced_frames_preserve_the_originals(self):
        first, second = [cv2.imencode(".jpg", np.full((150, 300, 3), c, np.uint8))[1].tobytes()
                         for c in (20, 200)]

        class Chunks(httpx.SyncByteStream):
            def __iter__(self):
                yield b"--frame\r\n" + first[:1]
                yield first[1:20]
                yield first[20:-1]
                yield first[-1:] + b"\r\n--frame\r\n" + second

        frames = list(mjpeg_frames(httpx.Response(200, stream=Chunks()), 15))
        self.assertEqual([frame.jpeg for frame in frames], [first, second])
        self.assertEqual([round(frame.image.mean()) for frame in frames], [20, 200])

    def test_jpeg_limit_also_applies_when_the_final_chunk_completes_the_image(self):
        jpeg = cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))[1].tobytes()
        with patch("plate_reader.streams.MAX_JPEG_BYTES", len(jpeg) - 1), self.assertRaises(OSError):
            list(mjpeg_frames(httpx.Response(200, content=jpeg), 15))


class LiveTest(unittest.IsolatedAsyncioTestCase):
    def test_direct_vpn_connection_is_retried_promptly_after_a_long_outage(self):
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream?maxfps=25&mode=single&key=kept",
                            max_fps=2)
        worker = CameraWorker(camera, settings, Car(), Mock())
        attempts, pauses, rates, modes = [], [], [], []
        clock = 0

        def disconnected(request):
            nonlocal clock
            attempts.append(clock)
            rates.append(request.url.params.get_list("maxfps"))
            modes.append(request.url.params.get_list("mode"))
            self.assertEqual(request.url.params["key"], "kept")
            if clock >= 78:
                worker.stop()
                return httpx.Response(200, content=b"")
            clock += request.extensions["timeout"]["connect"]
            raise httpx.ConnectTimeout("unavailable")

        def wait(seconds):
            nonlocal clock
            pauses.append(seconds)
            clock += seconds

        with (
            patch("httpx.HTTPTransport.handle_request", side_effect=disconnected),
            patch.object(worker.stop_event, "wait", side_effect=wait),
        ):
            worker.capture()
        self.assertLessEqual(max(b - a for a, b in pairwise(attempts)), 8)
        self.assertEqual(pauses[:3], [1, 2, 4])
        self.assertTrue(all(p == 4 for p in pauses[3:]))
        self.assertEqual(rates, [["2"]] * len(attempts))
        self.assertEqual(modes, [["jpeg"]] * len(attempts))

    def test_http_errors_still_back_off_even_when_the_vpn_is_reachable(self):
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream")
        worker = CameraWorker(camera, settings, Car(), Mock())
        pauses = []

        def wait(seconds):
            pauses.append(seconds)
            if len(pauses) == 6:
                worker.stop()

        with (
            patch("httpx.HTTPTransport.handle_request", side_effect=lambda req: httpx.Response(503)),
            patch.object(worker.stop_event, "wait", side_effect=wait),
        ):
            worker.capture()
        self.assertEqual(pauses, [1, 2, 4, 8, 15, 15])

    def test_reconnect_confirms_again_before_reusing_a_stationary_passage(self):
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,))
        dark = np.full((160, 240, 3), 60, np.uint8)
        light = np.full_like(dark, 180)

        def replay(sequence):
            entries = []
            worker = CameraWorker(camera, settings, Car(), entries)
            samples = iter(sequence)
            states = []

            def advance(connection, after):
                if worker.overlay:
                    states.append((len(entries), worker.overlay.vehicles[0][1]))
                sample = next(samples, None)
                if sample is None:
                    worker.stop()
                    return None
                tick, generation, image = sample
                worker.latest = Frame(image, tick, tick, generation)
                return worker.latest

            with patch.object(worker, "wait_for_frame", side_effect=advance):
                worker.recognize()
            return states

        first = [(0, 1, dark), (.4, 1, dark)]
        for gap in (1.1, 7, 47):
            with self.subTest(gap=gap):
                start = .4 + gap
                states = replay(first + [(start, 3, dark), (start + .4, 3, dark)])
                self.assertEqual(states, [(0, ""), (1, "А123ВС77"), (1, ""), (1, "А123ВС77")])
        # Do not carry a vote over a disconnection, even under the normal occlusion limit.
        self.assertEqual(replay(first[:1] + [(1.1, 2, dark), (1.5, 2, dark)]),
                         [(0, ""), (0, ""), (1, "А123ВС77")])
        # Two short drops with only one observation between them cannot create a duplicate.
        self.assertEqual(replay(first + [(5, 2, dark), (10, 3, dark), (10.4, 3, dark)])[-1],
                         (1, "А123ВС77"))
        for image, start, text in ((light, 2, "Х456МТ196"), (dark, 65, "А123ВС77"),
                                   (dark.repeat(2, axis=0), 2, "А123ВС77")):
            with self.subTest(shape=image.shape, start=start, text=text):
                self.assertEqual(replay(first + [(start, 2, image), (start + .4, 2, image)])[-1], (2, text))

    def test_vpn_limit_and_retries_reduce_traffic_without_changing_analysis_settings(self):
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream", max_fps=4)
        worker = CameraWorker(camera, settings, Car(), Journal(Path(self.enterContext(TemporaryDirectory())) / "db"))
        jpeg = cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))[1].tobytes()
        requests = []
        clock = 100

        class Frames(httpx.SyncByteStream):
            def __iter__(self):
                nonlocal clock
                yield jpeg
                if len(requests) == 3:
                    for _ in range(65):
                        clock += 1
                        yield jpeg
                if len(requests) == 4:
                    worker.stop()
                raise httpx.ReadError("interrupted")

        def connect(request):
            requests.append(int(request.url.params["maxfps"]))
            return httpx.Response(200, stream=Frames())

        with (
            patch("httpx.HTTPTransport.handle_request", side_effect=connect),
            patch("plate_reader.streams.monotonic", side_effect=lambda: clock),
            patch.object(worker.stop_event, "wait", return_value=False),
        ):
            worker.capture()
        self.assertEqual(requests, [4, 2, 1, 2])
        self.assertEqual(settings.analysis_fps, 6)
        self.assertEqual(worker.status()["requested_fps"], 2)
        for invalid in (0, 31, True, 1.5):
            with self.assertRaises(ValueError):
                Settings((camera,), max_fps=invalid)

    def test_bad_inference_does_not_stop_later_readings_or_reopen_the_camera(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream", confirmation_frames=1)
        stop, failed, saved = Event(), Event(), Event()

        class BadFirstFrame(Car):
            def vehicles(self, frame):
                if not failed.is_set():
                    failed.set()
                    raise ValueError("private contents of a model error")
                return super().vehicles(frame)

        class Frames(httpx.SyncByteStream):
            def __iter__(self):
                jpeg = cv2.imencode(".jpg", np.full((160, 240, 3), 100, np.uint8))[1].tobytes()
                yield jpeg
                failed.wait(1)
                while not stop.wait(.06):
                    yield jpeg

        class RecordingJournal(Journal):
            def append(self, record):
                super().append(record)
                saved.set()

        journal = RecordingJournal(folder / "journal.sqlite3")
        worker = CameraWorker(camera, settings, BadFirstFrame(), journal)
        with (
            patch("httpx.HTTPTransport.handle_request", return_value=httpx.Response(200, stream=Frames())),
            self.assertLogs("plate_reader.streams", level="ERROR") as messages,
        ):
            worker.start()
            try:
                self.assertTrue(saved.wait(3))
                self.assertEqual(worker.status()["reconnects"], 0)
                self.assertEqual(worker.status()["analysis_errors"], 1)
                self.assertTrue(worker.status()["last_analysis_error"])
                self.assertNotIn("private", str(worker.status()))
            finally:
                worker.stop()
                stop.set()
                worker.join()
        self.assertNotIn("private", str(messages.output))

    def test_slow_preview_does_not_show_a_vehicle_from_a_future_analysis(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), preview_fps=1, stream_url="http://example.test/stream")
        observed, stop = Event(), Event()
        clock = 100

        class AppearingCar(Car):
            def vehicles(self, frame):
                if not frame.any():
                    observed.set()
                    return []
                return super().vehicles(frame)

        class Frames(httpx.SyncByteStream):
            def __iter__(self):
                nonlocal clock
                yield cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))[1].tobytes()
                observed.wait(1)
                clock += 0.45
                yield cv2.imencode(".jpg", np.full((160, 240, 3), 180, np.uint8))[1].tobytes()
                stop.wait(3)

        worker = CameraWorker(camera, settings, AppearingCar(), Journal(folder / "journal.sqlite3"))
        with (
            patch("httpx.HTTPTransport.handle_request", return_value=httpx.Response(200, stream=Frames())),
            patch("plate_reader.streams.monotonic", side_effect=lambda: clock),
        ):
            worker.start()
            try:
                for _ in range(100):
                    if worker.status()["analysis_fps"] > 0:
                        break
                    stop.wait(0.01)
                self.assertGreater(worker.status()["analysis_fps"], 0)
                self.assertFalse(worker.preview.frame.any())
                self.assertFalse(worker.preview.vehicles)
            finally:
                worker.stop()
                stop.set()
                worker.join()

    def test_rates_fall_while_the_stream_is_silent(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream")
        worker = CameraWorker(camera, settings, Car(), Journal(folder / "journal.sqlite3"))
        jpeg = cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))[1].tobytes()
        statuses = []
        clock = 100

        class Frames(httpx.SyncByteStream):
            def __iter__(self):
                nonlocal clock
                yield jpeg
                clock += 0.051
                yield jpeg
                statuses.append(worker.status())
                clock += 4.8
                statuses.append(worker.status())
                worker.stop()

        with (
            patch("httpx.HTTPTransport.handle_request", return_value=httpx.Response(200, stream=Frames())),
            patch("plate_reader.streams.monotonic", side_effect=lambda: clock),
        ):
            worker.capture()
        for rate in ("input_fps", "preview_fps"):
            self.assertGreater(statuses[0][rate], 19)
            self.assertLess(statuses[1][rate], 1)
        expected_mbps = len(jpeg) * 8 / .051 / 1_000_000
        self.assertAlmostEqual(statuses[0]["input_mbps"], expected_mbps, delta=.01)
        self.assertLess(statuses[1]["input_mbps"], expected_mbps / 10)
        self.assertIsNone(worker.status()["input_mbps"])

    def test_backoff_requires_continuous_frames_to_reset(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url="http://example.test/stream")
        worker = CameraWorker(camera, settings, Car(), Journal(folder / "journal.sqlite3"))
        jpeg = cv2.imencode(".jpg", np.zeros((160, 240, 3), np.uint8))[1].tobytes()
        delays = []
        clock = 100

        class Frames(httpx.SyncByteStream):
            def __iter__(self):
                nonlocal clock
                yield jpeg
                for interval in ([12] if len(delays) == 2 else [2] * 5):
                    clock += interval
                    yield jpeg

        def reconnect(delay):
            nonlocal clock
            delays.append(delay)
            clock += delay
            if len(delays) == 4:
                worker.stop()

        with (
            patch("httpx.HTTPTransport.handle_request", side_effect=[
                httpx.Response(503), httpx.Response(503),
                httpx.Response(200, stream=Frames()), httpx.Response(200, stream=Frames()),
            ]),
            patch("plate_reader.streams.monotonic", side_effect=lambda: clock),
            patch.object(worker.stop_event, "wait", side_effect=reconnect),
        ):
            worker.capture()
        self.assertEqual(delays, [1, 2, 4, 1])

    async def test_live_feeds_recover_independently_and_publish_confirmed_plates(self):
        stop, outage = Event(), Event()
        allow_analysis = Event()
        connections = []
        originals = {}

        class SlowCar(Car):
            def vehicles(self, frame):
                allow_analysis.wait(6)
                return super().vehicles(frame)

        class ZoneMinder(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                query = parse_qs(urlsplit(self.path).query)
                connections.append((query["monitor"][0], query["maxfps"][0]))
                first = query["monitor"] == ["1"]
                if first and outage.is_set():
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                frame = np.full((160, 240, 3), 60 if first else 170, np.uint8)
                jpeg = cv2.imencode(".jpg", frame)[1].tobytes()
                originals[query["monitor"][0]] = jpeg
                while not stop.wait(0.06) and not (first and outage.is_set()):
                    try:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    except ConnectionError:
                        return

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), ZoneMinder))
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(server.shutdown)
        directory = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(directory / "journal.sqlite3")
        cameras = (Camera("a", "Въезд", 1), Camera("b", "Выезд", 2))
        settings = Settings(cameras=cameras, analysis_fps=6,
                            stream_url=f"http://127.0.0.1:{server.server_port}/zms?token=private")
        workers = {c.id: CameraWorker(c, settings, SlowCar(), journal) for c in cameras}
        for worker in workers.values():
            self.addCleanup(worker.join)
            self.addCleanup(worker.stop)
            worker.start()
        self.addCleanup(stop.set)
        self.addCleanup(allow_analysis.set)
        app = create_app(journal, lambda: [w.status() for w in workers.values()], previews=workers)
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        first, second = "/frame.jpg?camera=a", "/frame.jpg?camera=b"
        page = await client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertNotIn("private", page.text)
        self.assertIn(first, page.text)
        self.assertIn(second, page.text)

        async def wait_for(path, text, count=1):
            async with asyncio.timeout(7):
                while (result := await client.get(path)).text.count(text) < count:
                    await asyncio.sleep(0.05)
                return result

        await wait_for("/camera-status", '"state":"live"', count=2)
        # Video must advance even when both recognition threads are busy.
        initial = await client.get(first)
        self.assertEqual(initial.status_code, 200)
        fresh = await client.get(first, headers={"If-None-Match": initial.headers["etag"]})
        self.assertEqual(fresh.status_code, 200)
        self.assertCountEqual(connections, [("1", "30"), ("2", "30")])
        allow_analysis.set()
        await wait_for("/entries", "А123ВС 77")
        entries = await wait_for("/entries", "Х456МТ 196")
        self.assertEqual(entries.text.count('class="plate"'), 2)
        # A separate overlay keeps even confirmed plates out of the original JPEG.
        original = await client.get(first + "&quality=source&overlay=separate")
        self.assertEqual(original.content, originals["1"])
        self.assertIn("A123BC77", original.headers["X-Vehicles"])
        self.assertEqual(original.headers["cache-control"], "no-store")
        for url in (first, second):
            result = await client.get(url)
            self.assertEqual(result.headers["content-type"], "image/jpeg")
            self.assertEqual(result.headers["cache-control"], "no-store")
            image = cv2.imdecode(np.frombuffer(result.content, np.uint8), cv2.IMREAD_COLOR)
            self.assertGreater(int(image[30, 120, 1]), int(image[30, 120, 2]) + 60)
            tag = result.headers["etag"]
            fresh = await client.get(url, headers={"If-None-Match": tag})
            self.assertEqual(fresh.status_code, 200)
            self.assertNotEqual(fresh.headers["etag"], tag)

        outage.set()
        status = await wait_for("/camera-status", "HTTP 503")
        self.assertNotIn("private", status.text)
        self.assertEqual([c["state"] for c in status.json()], ["reconnecting", "live"])
        self.assertIsNone(status.json()[0]["detections"])
        self.assertEqual(status.json()[1]["detections"], {"total": 1, "confirmed": 1})
        self.assertIsNone(status.json()[0]["analysis_ms"])
        self.assertGreater(status.json()[1]["analysis_ms"], 0)
        self.assertEqual((await client.get(first)).status_code, 204)
        self.assertEqual((await client.get(second)).status_code, 200)
        outage.clear()
        await wait_for("/camera-status", '"state":"live"', count=2)
        async with asyncio.timeout(5):
            while True:
                resumed = await client.get(first + "&overlay=separate")
                if "A123BC77" in resumed.headers.get("X-Vehicles", ""):
                    break
                await asyncio.sleep(.05)
        # Re-confirm the stationary car on fresh frames without a second journal entry.
        self.assertEqual((await client.get("/entries")).text.count("А123ВС 77</span>"), 1)
        status = await client.get("/camera-status")
        self.assertNotIn("private", status.text)
        recovered, uninterrupted = status.json()
        self.assertEqual([recovered["state"], uninterrupted["state"]], ["live", "live"])
        self.assertGreaterEqual(recovered["reconnects"], 2)
        self.assertIn("HTTP 503", recovered["last_failure"])
        self.assertEqual(uninterrupted["reconnects"], 0)
        page = (await client.get("/")).text
        self.assertEqual(page.count("<summary>Диагностика</summary>"), 2)
        for camera in (recovered, uninterrupted):
            self.assertIn(f'<dt>Количество сбоев связи</dt><dd class="interruptions">{camera["reconnects"]}</dd>', page)
        self.assertGreater(uninterrupted["input_fps"], uninterrupted["analysis_fps"])
        self.assertGreater(uninterrupted["preview_fps"], uninterrupted["analysis_fps"])

        before = len(connections)
        csrf = re.search(r'data-csrf="([^"]+)"', page)[1]
        result = await client.post("/camera-fps", data={"camera": "b", "fps": "10", "csrf": csrf})
        self.assertEqual(result.status_code, 200)
        async with asyncio.timeout(5):
            while len(connections) == before:
                await asyncio.sleep(.05)
        changed = (await wait_for("/camera-status", '"state":"live"', count=2)).json()
        self.assertEqual(connections[before:], [("2", "10")])
        self.assertEqual([c["fps_mode"] for c in changed], [None, 10])
        self.assertEqual([c["reconnects"] for c in changed], [recovered["reconnects"], 0])

    def test_short_vpn_stall_recovers_on_the_same_connection(self):
        stop, resume = Event(), Event()
        connections = []

        class PausingCamera(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                connections.append(1)
                self.send_response(200)
                self.end_headers()
                for value in (20, 200):
                    jpeg = cv2.imencode(".jpg", np.full((160, 240, 3), value, np.uint8))[1]
                    self.wfile.write(jpeg.tobytes())
                    resume.wait(10)
                stop.wait(10)

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), PausingCamera))
        Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(server.shutdown)
        directory = Path(self.enterContext(TemporaryDirectory()))
        camera = Camera("a", "Въезд", 1)
        settings = Settings((camera,), stream_url=f"http://127.0.0.1:{server.server_port}/zms")
        worker = CameraWorker(camera, settings, Car(), Journal(directory / "journal.sqlite3"))
        self.addCleanup(worker.join)
        self.addCleanup(worker.stop)
        self.addCleanup(stop.set)
        self.addCleanup(resume.set)
        worker.start()
        for _ in range(100):
            if worker.preview is not None:
                break
            stop.wait(0.02)
        self.assertIsNotNone(worker.preview)
        stop.wait(6.3)
        self.assertIsNone(worker.preview)
        self.assertEqual(worker.status()["state"], "stalled")
        resume.set()
        for _ in range(100):
            if worker.preview is not None:
                break
            stop.wait(0.02)
        self.assertEqual(worker.status()["state"], "live")
        self.assertGreater(worker.preview.frame.mean(), 150)
        self.assertEqual(len(connections), 1)
