import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from werkzeug.security import generate_password_hash

from plate_reader.journal import Journal
from plate_reader.tracking import Recognition
from plate_reader.web import Operator, create_app


class JournalAccessTest(unittest.TestCase):
    def test_operator_can_find_current_record_and_open_its_snapshot(self):
        now = time()
        with TemporaryDirectory() as directory:
            journal = Journal(Path(directory) / "journal.sqlite3")
            journal.append(Recognition("entrance", "Въезд", "А123ВС77", None, now, b"sample jpeg"))
            journal.append(Recognition("entrance", "Въезд", "А123ВС97", None, now - 31 * 86400, b"old"))
            journal.append(Recognition("exit", "Выезд", "Х123МТ77", None, now, b"different camera"))
            app = create_app(journal, Operator(generate_password_hash("test password"), "testing key"),
                             list)
            client = app.test_client()
            self.assertEqual(client.get("/snapshots/1.jpg").status_code, 302)
            login_page = client.get("/login").get_data(as_text=True)
            match = re.search(r'name="csrf" value="([^"]+)"', login_page)
            assert match is not None
            token = match.group(1)
            login = client.post("/login", data={"username": "operator", "password": "test password",
                                                "csrf": token})
            self.assertEqual(login.status_code, 302)
            rows = client.get("/entries?plate=123&camera=entrance").get_data(as_text=True)
            self.assertIn("А123ВС 77", rows)
            self.assertIn("Не установлено", rows)
            self.assertNotIn("А123ВС 97", rows)
            self.assertNotIn("Х123МТ", rows)
            self.assertEqual(client.get("/snapshots/1.jpg").data, b"sample jpeg")
            self.assertEqual(client.get("/snapshots/2.jpg").status_code, 404)
