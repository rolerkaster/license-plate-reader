import argparse
import re
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from plate_reader.__main__ import maintenance, vpn_interface
from plate_reader.config import load_settings
from plate_reader.journal import Journal
from plate_reader.models import Box, PlateReading
from plate_reader.tracking import PassageReader, Recognition
from plate_reader.web import create_app

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.json"
CAR = (20, 20, 280, 150)
PLATE = (65, 85, 235, 125)


def journal_client(journal: Journal) -> httpx.AsyncClient:
    app = create_app(journal, list)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1")


def snapshot_links(page_html: str) -> list[str]:
    return re.findall(r'href="([^"]+/snapshots/[0-9]+\.jpg)"', page_html)


def frame_with_plate(text: str) -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((170, 300, 3), 64, dtype=np.uint8)
    left, top, right, bottom = PLATE
    image = np.full((bottom - top, right - left, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    frame[top:bottom, left:right] = image
    return frame, image


class ControlledScene:
    vehicle_visible = True
    reading: PlateReading | None = None

    def vehicles(self, frame: np.ndarray) -> list[Box]:
        return [CAR] if self.vehicle_visible else []

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        return [self.reading] if self.reading is not None else []


class PassageJournalTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.journal = Journal(directory / "journal.sqlite3")
        self.scene = ControlledScene()
        settings = load_settings(PILOT_CONFIG)
        self.reader = PassageReader(settings.cameras[0], self.scene, settings)
        self.client = await self.enterAsyncContext(journal_client(self.journal))
        self.started_at = int(time())

    def process_frame(self, frame: np.ndarray, tick: int, reading: PlateReading | None = None,
                      *, vehicle_visible: bool = True) -> None:
        self.scene.vehicle_visible = vehicle_visible
        self.scene.reading = reading
        frame_time = self.started_at + tick
        self.reader.process(frame, tick, frame_time, lambda: frame_time + 1, self.journal.append)

    async def entries(self) -> str:
        response = await self.client.get("/entries")
        self.assertEqual(response.status_code, 200)
        return response.text

    async def test_detector_gaps_keep_one_parked_passage_until_the_space_is_empty(self):
        frame, _ = frame_with_plate("A123BC186")
        reading = PlateReading("А123ВС186", PLATE, .95)
        for tick in (0, 1):
            self.process_frame(frame, tick, reading)
        for tick in range(2, 72):
            self.process_frame(frame, tick, vehicle_visible=False)
        for tick in (72, 73):
            self.process_frame(frame, tick, reading)

        entries = await self.entries()
        self.assertEqual(len(snapshot_links(entries)), 1)
        self.assertIn("А123ВС 186", entries)
        self.assertIn(self.date_at(2), entries)

        for tick in (74, 75, 76):
            self.process_frame(np.zeros_like(frame), tick, vehicle_visible=False)
        for tick in (77, 78):
            self.process_frame(frame, tick, reading)
        self.assertEqual(len(snapshot_links(await self.entries())), 2)

    async def test_region_change_needs_a_changed_sign_despite_camera_shake_and_blur(self):
        parked, _ = frame_with_plate("A123BC186")
        for tick in (0, 1):
            self.process_frame(parked, tick, PlateReading("А123ВС186", PLATE, .95))

        shifted = np.roll(parked, (1, 1), axis=(0, 1))
        for tick in (2, 3):
            self.process_frame(shifted, tick, PlateReading("А123ВС188", (66, 86, 236, 126), .95))
        blurred = cv2.GaussianBlur(parked, (9, 9), 1.8)
        for tick in (4, 5):
            self.process_frame(blurred, tick, PlateReading("А123ВС188", PLATE, .95))
        entries = await self.entries()
        self.assertIn("А123ВС 186", entries)
        self.assertNotIn("А123ВС 188", entries)

        replacement, _ = frame_with_plate("A123BC188")
        for tick in (6, 7):
            self.process_frame(replacement, tick, PlateReading("А123ВС188", PLATE, .95))
        entries = await self.entries()
        self.assertEqual(len(snapshot_links(entries)), 2)
        self.assertIn("А123ВС 188", entries)
        self.assertIn(self.date_at(6), entries)
        self.assertIn(self.date_at(8), entries)

    def date_at(self, tick: int) -> str:
        return datetime.fromtimestamp(self.started_at + tick).strftime("%d.%m.%Y %H:%M:%S")

    async def test_operator_sees_two_digit_region_on_confirmation_and_opens_snapshot(self):
        frame, plate_image = frame_with_plate("A123BC77")
        reading = PlateReading("А123ВС77", PLATE, 0.95)
        self.process_frame(np.zeros_like(frame), 0, vehicle_visible=False)
        self.process_frame(frame, 1)
        self.process_frame(frame, 2, PlateReading("А128ВС77", PLATE, 0.95))
        self.assertIn("Записей пока нет.", await self.entries())
        self.process_frame(frame, 3, reading)
        self.assertIn("Записей пока нет.", await self.entries())

        self.process_frame(frame, 4, reading)
        entries = await self.entries()
        self.assertIn("А123ВС 77", entries)
        self.assertIn("<td>Въезд</td>", entries)
        self.assertNotIn("data-unknown", entries)
        self.assertRegex(entries, rf'{re.escape(self.date_at(1))}</td>\s+'
                                  rf'<td[^>]*>{re.escape(self.date_at(5))}</td>')
        (snapshot_url,) = snapshot_links(entries)
        self.assertIn(f'src="{snapshot_url}"', entries)
        self.assertIn('alt="Открыть снимок А123ВС 77"', entries)
        snapshot = await self.client.get(snapshot_url)
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.headers["content-type"], "image/jpeg")
        decoded = cv2.imdecode(np.frombuffer(snapshot.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        np.testing.assert_allclose(decoded, plate_image, atol=25)
        self.assertIn(f'href="{snapshot_url}?vehicle=1"', entries)
        car = await self.client.get(snapshot_url + "?vehicle=1")
        self.assertEqual(car.headers["content-type"], "image/jpeg")
        decoded_car = cv2.imdecode(np.frombuffer(car.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded_car.shape, frame.shape)
        self.assertLess(float(cv2.absdiff(decoded_car, frame).mean()), 2)

    async def test_operator_sees_three_digit_region_when_appearance_is_unknown_after_reconnection(self):
        frame, _ = frame_with_plate("X456MT196")
        reading = PlateReading("Х456МТ196", PLATE, 0.95)
        self.process_frame(np.zeros_like(frame), 0, vehicle_visible=False)
        self.reader.reset()
        self.process_frame(frame, 1, reading)
        self.assertIn("Записей пока нет.", await self.entries())

        self.process_frame(frame, 2, reading)
        entries = await self.entries()
        self.assertIn("Х456МТ 196", entries)
        self.assertIn("<td>Въезд</td>", entries)
        self.assertIn("data-unknown", entries)
        self.assertRegex(entries, rf'Не установлено</td>\s+'
                                  rf'<td[^>]*>{re.escape(self.date_at(3))}</td>')

    async def test_unconfirmed_passages_stay_out_of_the_journal(self):
        frame = np.zeros((170, 300, 3), dtype=np.uint8)
        for text, confidence in (("А123ВС", 0.95), ("А123ВС77", 0.60), ("Б123ВС77", 0.95)):
            with self.subTest(text=text, confidence=confidence):
                self.reader.reset()
                for tick in range(3):
                    self.process_frame(frame, tick, PlateReading(text, PLATE, confidence))

                self.assertIn("Записей пока нет.", await self.entries())


class JournalAccessTest(unittest.IsolatedAsyncioTestCase):
    def test_vpn_requires_a_private_address_and_explicit_subnet(self):
        for value in ("0.0.0.0/0", "0.0.0.0/32", "8.8.8.8/24", "10.0.0.1"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                vpn_interface(value)

    async def test_vpn_limits_journal_to_its_host_and_client_subnet(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        app = create_app(Journal(folder / "journal.sqlite3"), list, vpn=vpn_interface("10.0.0.1/22"))
        url = "http://10.0.0.1:8080"
        transport = httpx.ASGITransport(app, client=("10.0.3.8", 51300))
        async with httpx.AsyncClient(transport=transport, base_url=url) as client:
            self.assertEqual((await client.get("/")).status_code, 200)
            self.assertEqual((await client.get("/", headers={"Host": "example.org"})).status_code, 400)
        outside = httpx.ASGITransport(app, client=("10.0.4.1", 51300))
        async with httpx.AsyncClient(transport=outside, base_url=url) as client:
            for path in ("/", "/camera-status", "/static/journal.css", "/frame.jpg"):
                result = await client.get(path, headers={"X-Forwarded-For": "10.0.3.8"})
                self.assertEqual(result.status_code, 403)

    async def test_existing_database_keeps_plate_and_only_shows_car_for_new_records(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "журнал.sqlite3"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE recognitions (id INTEGER PRIMARY KEY AUTOINCREMENT,
                       camera_id TEXT, camera_name TEXT, plate TEXT, appeared_at REAL, read_at REAL,
                       snapshot BLOB NOT NULL)""")
            db.execute("INSERT INTO recognitions VALUES (1, 'a', 'Въезд', 'А123ВС77', NULL, ?, ?)",
                       (time(), b"old"))
        Journal(path).append(Recognition("a", "Въезд", "Х456МТ196", None, time(), b"new", b"car"))
        client = await self.enterAsyncContext(journal_client(Journal(path)))
        rows = (await client.get("/entries")).text
        self.assertNotIn("/snapshots/1.jpg?vehicle", rows)
        self.assertIn("/snapshots/2.jpg?vehicle=1", rows)
        self.assertEqual((await client.get("/snapshots/1.jpg")).content, b"old")
        self.assertEqual((await client.get("/snapshots/1.jpg?vehicle=1")).status_code, 404)
        self.assertEqual((await client.get("/snapshots/2.jpg?vehicle=1")).content, b"car")

    async def test_record_and_direct_snapshot_expire_at_thirty_days_after_reading(self):
        now = int(time())
        directory = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(directory / "journal.sqlite3")
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", now - 60, now, b"sample jpeg", b"car"))
        client = await self.enterAsyncContext(journal_client(journal))

        with patch("plate_reader.journal.time", return_value=now + 30 * 86400 - 1) as clock:
            rows = await client.get("/entries")
            self.assertIn("А123ВС 77", rows.text)
            (snapshot_url,) = snapshot_links(rows.text)
            snapshot = await client.get(snapshot_url)
            self.assertEqual(snapshot.status_code, 200)
            self.assertEqual(snapshot.headers["cache-control"], "no-store")
            self.assertEqual(snapshot.content, b"sample jpeg")
            self.assertEqual((await client.get(snapshot_url + "?vehicle=1")).content, b"car")

            clock.return_value = now + 30 * 86400
            self.assertIn("Записей пока нет.", (await client.get("/entries")).text)
            self.assertEqual((await client.get(snapshot_url)).status_code, 404)
            self.assertEqual((await client.get(snapshot_url + "?vehicle=1")).status_code, 404)

    async def test_operator_combines_plate_camera_and_reading_period(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(directory / "journal.sqlite3")
        reading = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0) - timedelta(days=1)
        since, until = reading, reading + timedelta(minutes=5)
        earlier = reading - timedelta(minutes=15)
        later = reading + timedelta(minutes=15)
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", earlier.timestamp(), reading.timestamp(), b"match"))
        journal.append(Recognition("entrance", "Въезд", "Х456МТ196", None, reading.timestamp(), b"different plate"))
        journal.append(Recognition("exit", "Выезд", "А123ВС77", None, reading.timestamp(), b"different camera"))
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", None, earlier.timestamp(), b"read too early"))
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", reading.timestamp(), later.timestamp(), b"read too late"))
        client = await self.enterAsyncContext(journal_client(journal))

        filters = {"plate": "a123bc 77", "camera": "entrance",
                   "since": since.isoformat(timespec="minutes"), "until": until.isoformat(timespec="minutes")}
        for path in ("/", "/entries"):
            with self.subTest(path=path):
                result = await client.get(path, params=filters)
                self.assertEqual(result.status_code, 200)
                self.assertIn("А123ВС 77", result.text)
                links = snapshot_links(result.text)
                self.assertEqual(len(links), 1)
                self.assertEqual((await client.get(links[0])).content, b"match")

    async def test_local_journal_and_snapshots_open_without_sign_in(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(directory / "journal.sqlite3")
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", None, time(), b"sample jpeg", b"car"))
        client = await self.enterAsyncContext(journal_client(journal))
        for path in ("/", "/entries", "/camera-status", "/snapshots/1.jpg", "/snapshots/1.jpg?vehicle=1"):
            with self.subTest(path=path):
                response = await client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("set-cookie", response.headers)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.headers["cross-origin-resource-policy"], "same-origin")

        page = await client.get("/")
        self.assertIn("А123ВС 77", page.text)
        self.assertNotIn("Выйти", page.text)
        self.assertEqual((await client.get("/static/journal.css")).status_code, 200)
        self.assertEqual((await client.get("/", headers={"Host": "example.org"})).status_code, 400)
        self.assertEqual((await client.get("/login")).status_code, 404)
        self.assertEqual((await client.post("/login")).status_code, 404)
        self.assertEqual((await client.post("/logout")).status_code, 404)

    async def test_pagination_links_keep_filters(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        client = await self.enterAsyncContext(journal_client(Journal(directory / "journal.sqlite3")))

        index = await client.get("/", params={"page": 2, "plate": "А123ВС", "camera": "entrance"})
        match = re.search(r'href="([^"]+)">Назад', index.text)
        assert match is not None
        url = httpx.URL(unescape(match.group(1)))
        self.assertEqual(url.params["plate"], "А123ВС")
        self.assertEqual(url.params["camera"], "entrance")
        self.assertEqual(url.params["page"], "1")
        self.assertEqual((await client.get(url)).status_code, 200)


class JournalMaintenanceTest(unittest.TestCase):
    def test_automatic_cleanup_deletes_expired_record_and_keeps_current_snapshot(self):
        now = int(time())
        directory = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(directory / "journal.sqlite3")
        expired_at = now - 30 * 86400
        journal.append(Recognition("entrance", "Въезд", "А123ВС77", None, expired_at, b"expired jpeg"))
        journal.append(Recognition("entrance", "Въезд", "А123ВС97", expired_at - 60, now, b"current jpeg"))

        stop = Event()
        with (
            patch.object(stop, "wait", side_effect=[False, True]),
            patch("plate_reader.__main__.monotonic", side_effect=[0.0, 30.0]),
            patch("plate_reader.journal.time", return_value=now),
        ):
            maintenance(journal, [], stop)

        with journal.connect() as database:
            rows = database.execute("SELECT plate, snapshot FROM recognitions").fetchall()
        self.assertEqual([tuple(row) for row in rows], [("А123ВС97", b"current jpeg")])
