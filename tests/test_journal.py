import re
import unittest
from datetime import datetime
from html import unescape
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

import cv2
import httpx
import numpy as np
from werkzeug.security import generate_password_hash

from plate_reader.config import load_settings
from plate_reader.journal import Journal
from plate_reader.models import Box, PlateReading
from plate_reader.tracking import PassageReader, Recognition
from plate_reader.web import Operator, create_app

PILOT_CONFIG = Path(__file__).resolve().parents[1] / "config.example.json"
CAR = (20, 20, 280, 150)
PLATE = (65, 85, 235, 125)


def journal_client(journal: Journal) -> httpx.AsyncClient:
    operator = Operator(generate_password_hash("test password"), "testing key")
    app = create_app(journal, operator, list)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1")


def page_csrf(page: httpx.Response) -> str:
    match = re.search(r'name="csrf" value="([^"]+)"', page.text)
    assert match is not None
    return match.group(1)


async def login_operator(test: unittest.TestCase, client: httpx.AsyncClient) -> None:
    csrf = page_csrf(await client.get("/login"))
    response = await client.post("/login", data={"username": "operator", "password": "test password", "csrf": csrf})
    test.assertEqual(response.status_code, 302)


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
        await login_operator(self, self.client)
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
        self.assertRegex(entries, rf'{re.escape(self.date_at(1))}</td>\s+'
                                  rf'<td[^>]*>{re.escape(self.date_at(5))}</td>')
        link = re.search(r'href="([^"]+)"[^>]*>Открыть', entries)
        assert link is not None
        snapshot = await self.client.get(link.group(1))
        self.assertEqual(snapshot.status_code, 200)
        self.assertEqual(snapshot.headers["content-type"], "image/jpeg")
        decoded = cv2.imdecode(np.frombuffer(snapshot.content, dtype=np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_allclose(decoded, plate_image, atol=25)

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
    async def test_operator_can_find_current_record_and_open_its_snapshot(self):
        now = time()
        with TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "journal.sqlite3")
            journal.append(Recognition("entrance", "Въезд", "А123ВС77", None, now, b"sample jpeg"))
            journal.append(Recognition("entrance", "Въезд", "А123ВС97", None, now - 31 * 86400, b"old"))
            journal.append(Recognition("exit", "Выезд", "Х123МТ77", None, now, b"different camera"))
            client = await self.enterAsyncContext(journal_client(journal))
            self.assertEqual((await client.get("/snapshots/1.jpg")).status_code, 302)
            await login_operator(self, client)
            rows = (await client.get("/entries?plate=123&camera=entrance")).text
            self.assertIn("А123ВС 77", rows)
            self.assertIn("Не установлено", rows)
            self.assertNotIn("А123ВС 97", rows)
            self.assertNotIn("Х123МТ", rows)
            self.assertEqual((await client.get("/snapshots/1.jpg")).content, b"sample jpeg")
            self.assertEqual((await client.get("/snapshots/2.jpg")).status_code, 404)

    async def test_session_protects_journal_and_logout(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        client = await self.enterAsyncContext(journal_client(Journal(directory / "journal.sqlite3")))
        for path in ("/", "/entries", "/camera-status"):
            response = await client.get(path)
            self.assertEqual(response.status_code, 302)
            self.assertEqual(response.headers["location"], "/login")

        login = await client.get("/login")
        self.assertEqual(login.headers["cache-control"], "no-store")
        self.assertIn("httponly", login.headers["set-cookie"].lower())
        self.assertIn("samesite=strict", login.headers["set-cookie"].lower())
        self.assertEqual((await client.get("/static/journal.css")).status_code, 200)
        self.assertEqual((await client.get("/login", headers={"Host": "example.org"})).status_code, 400)
        self.assertEqual((await client.post("/login", data={"csrf": "invalid"})).status_code, 400)
        self.assertEqual((await client.post("/login", data={"padding": "x" * 17_000})).status_code, 413)

        await login_operator(self, client)
        status = await client.get("/camera-status")
        self.assertEqual(status.json(), [])
        self.assertEqual((await client.post("/logout")).status_code, 400)
        csrf = page_csrf(await client.get("/"))
        logout = await client.post("/logout", files={"csrf": (None, csrf)})
        self.assertEqual(logout.status_code, 302)
        self.assertEqual((await client.get("/camera-status")).headers["location"], "/login")

    async def test_pagination_links_keep_filters(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        client = await self.enterAsyncContext(journal_client(Journal(directory / "journal.sqlite3")))
        await login_operator(self, client)

        index = await client.get("/", params={"page": 2, "plate": "А123ВС", "camera": "entrance"})
        match = re.search(r'href="([^"]+)">Назад', index.text)
        assert match is not None
        url = httpx.URL(unescape(match.group(1)))
        self.assertEqual(url.params["plate"], "А123ВС")
        self.assertEqual(url.params["camera"], "entrance")
        self.assertEqual(url.params["page"], "1")
        self.assertEqual((await client.get(url)).status_code, 200)
