import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from plate_reader.config import Settings
from plate_reader.demo import process_photos
from plate_reader.journal import Journal, Search
from plate_reader.models import PlateReading


class PhotoScene:
    def vehicles(self, frame):
        return [(0, 0, 240, 160)] if frame.any() else []

    def readings(self, frame, vehicle):
        return [PlateReading("А123ВС77", (30, 100, 210, 140), 0.95)]


class PhotoDemoTest(unittest.TestCase):
    def test_repeated_photos_are_separate_passages_and_invalid_files_are_skipped(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        journal = Journal(folder / "demo.sqlite3")
        car, empty, broken = folder / "машина.png", folder / "empty.png", folder / "broken.jpg"
        frame = np.zeros((160, 240, 3), dtype=np.uint8)
        cv2.imencode(".png", frame)[1].tofile(empty)
        cv2.imencode(".png", frame + 127)[1].tofile(car)
        broken.write_bytes(b"")
        counts = process_photos([car, broken, empty, car], Settings(cameras=()), PhotoScene(), journal)
        self.assertEqual(counts, (3, 2))
        rows, _ = journal.search(Search())
        self.assertEqual([row["plate"] for row in rows], ["А123ВС77", "А123ВС77"])
        for row in rows:
            self.assertIsNone(row["appeared_at"])
            self.assertTrue(journal.snapshot(row["id"]))
