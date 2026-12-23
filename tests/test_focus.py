import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from plate_reader.config import Camera, Settings
from plate_reader.focus import CameraFocus, FocusArea
from plate_reader.journal import Journal
from plate_reader.models import PlateReading
from plate_reader.tracking import PassageReader
from plate_reader.web import create_app


class WideRoad:
    def vehicles(self, frame):
        # A nearby car is visible even on the full frame. The distant car
        # becomes visible to the vehicle model only on the extra crop.
        if frame.shape[:2] == (400, 800):
            return [(20, 200, 320, 390)]
        if frame.shape[:2] == (200, 400):
            return [(100, 25, 300, 180)]
        return []

    def readings(self, frame, vehicle):
        if vehicle == (20, 200, 320, 390):
            return [PlateReading("А123ВС77", (50, 300, 200, 340), 0.96)]
        if vehicle == (500, 25, 700, 180):
            return [PlateReading("Х456МТ196", (520, 135, 655, 155), 0.99)]
        return []


class FocusTest(unittest.TestCase):
    def test_vehicle_cut_by_the_focus_boundary_is_not_tracked_twice(self):
        class CutRoad(WideRoad):
            def vehicles(self, frame):
                if frame.shape[:2] == (400, 800):
                    return super().vehicles(frame)
                return [(0, 0, 125, 195)]

        focus = CameraFocus()
        focus.set("gate", FocusArea(.25, .5, .75, 1))
        camera = Camera("gate", "Въезд")
        reader = PassageReader(camera, CutRoad(), Settings((camera,)), focus=focus)
        reader.process(np.zeros((400, 800, 3), np.uint8), 0, 0, lambda: 0, self.fail)
        self.assertEqual([track.box for track in reader.visible], [(20, 200, 320, 390)])

    def test_only_ordered_relative_coordinates_can_be_used(self):
        for box in ((-1, 0, 1, 1), (0, 0, 1, 2), (0, .7, .4, .5), (0, .5, .5, .5),
                    (.5, 0, 0, 1), (0, 0, float("nan"), .5), (True, 0, 1, .5),
                    (0, 0, "0.5", .5)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                FocusArea(*box)

    def test_settings_survive_a_restart_and_a_failed_save_does_not_change_the_detector(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        path = directory / "camera-focus.json"
        areas = CameraFocus(path)
        first = FocusArea(.25, .75, .5, 1)
        second = FocusArea(.1, .2, .75, .8)
        areas.set("gate", first)
        areas.set("exit", second)
        self.assertEqual(CameraFocus(path).get("exit").pixels(2000, 1000), (200, 200, 1500, 800))
        with patch.object(Path, "replace", side_effect=OSError), self.assertRaises(OSError):
            areas.set("gate", second)
        self.assertEqual(areas.get("gate"), first)
        self.assertEqual(CameraFocus(path).get("gate"), first)
        self.assertEqual(list(directory.iterdir()), [path])
        areas.set("gate", None)
        restored = CameraFocus(path)
        self.assertIsNone(restored.get("gate"))
        self.assertEqual(restored.get("exit"), second)

    def test_partial_or_duplicate_detections_on_the_crop_do_not_obscure_a_passage(self):
        class BothViews(WideRoad):
            def vehicles(self, frame):
                if frame.shape[:2] == (400, 800):
                    return super().vehicles(frame)
                return [(15, 5, 325, 186), (40, 90, 210, 170)]

        focus = CameraFocus()
        focus.set("gate", FocusArea(0, .5, .5, 1))
        camera = Camera("gate", "Въезд")
        reader = PassageReader(camera, BothViews(), Settings((camera,)), focus=focus)
        frame = np.zeros((400, 800, 3), np.uint8)
        entries = []
        for tick in (1, 1.2):
            reader.process(frame, tick, tick, lambda t=tick: t, entries.append)
        self.assertEqual([e.plate for e in entries], ["А123ВС77"])
        self.assertEqual(len(reader.visible), 1)

    def test_selected_area_adds_a_distant_car_and_keeps_source_coordinates(self):
        focus = CameraFocus()
        focus.set("gate", FocusArea(0.5, 0, 1, 0.5))
        camera = Camera("gate", "Въезд")
        reader = PassageReader(camera, WideRoad(), Settings((camera,)), focus=focus)
        frame = np.zeros((400, 800, 3), np.uint8)
        frame[135:155, 520:655] = 190
        entries = []
        for tick in (1, 1.2):
            reader.process(frame, tick, tick, lambda t=tick: t, entries.append)
        self.assertCountEqual([e.plate for e in entries], ["А123ВС77", "Х456МТ196"])
        distant = next(e for e in entries if e.plate == "Х456МТ196")
        crop = cv2.imdecode(np.frombuffer(distant.snapshot, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(crop.shape, (20, 135, 3))
        self.assertAlmostEqual(crop.mean(), 190, delta=1)


class FocusWebTest(unittest.IsolatedAsyncioTestCase):
    async def test_changing_camera_focus_requires_a_valid_form_without_sign_in(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        focus = CameraFocus(directory / "areas.json")
        status = {"id": "gate", "name": "Въезд", "state": "starting"}
        app = create_app(Journal(directory / "journal.db"), lambda: [status],
                         previews={"gate": object()}, focus=focus)
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://127.0.0.1"))
        url = "/camera-focus"
        page = await client.get("/")
        diagnostics = page.text.split('<details class="diagnostics">')[1].split("</details>")[0]
        self.assertIn("Зона поиска для дальних машин", diagnostics)
        form = {"action": "set", "camera": "gate", "left": .25, "top": .75, "right": .5, "bottom": 1}
        self.assertEqual((await client.post(url, data=form)).status_code, 400)
        self.assertEqual((await client.post(url, data=dict(form, csrf="invalid"))).status_code, 400)
        self.assertEqual((await client.post(url, data={"padding": "x" * 17_000})).status_code, 413)
        form["csrf"] = page.text.split('name="csrf" value="')[1].split('"')[0]
        self.assertEqual((await client.post(url, data=dict(form, camera="bad"))).status_code, 404)
        for value in ("nan", "inf", "1.5", ".2", ""):
            self.assertEqual((await client.post(url, data=dict(form, bottom=value))).status_code, 400)
        self.assertIsNone(focus.get("gate"))
        result = await client.post(url, data=form)
        self.assertEqual(result.json(), {"focus": [.25, .75, .5, 1]})
        self.assertEqual(focus.get("gate"), FocusArea(.25, .75, .5, 1))
        self.assertEqual((await client.get("/camera-status")).json()[0]["focus"], [.25, .75, .5, 1])
        self.assertNotIn("focus", status)
        self.assertEqual((await client.post(url, data=dict(form, action="reset"))).json(), {"focus": None})
        self.assertIsNone(focus.get("gate"))
