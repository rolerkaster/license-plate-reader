import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import time

from .tracking import Recognition

RETENTION_SECONDS = 30 * 24 * 60 * 60
PAGE_SIZE = 30


@dataclass(frozen=True)
class Search:
    plate: str = ""
    camera: str = ""
    since: float | None = None
    until: float | None = None
    page: int = 1


class Journal:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as database:
            database.execute("PRAGMA journal_mode = WAL")
            database.executescript("""
                CREATE TABLE IF NOT EXISTS recognitions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL,
                    plate TEXT NOT NULL,
                    appeared_at REAL,
                    read_at REAL NOT NULL,
                    snapshot BLOB NOT NULL,
                    vehicle_snapshot BLOB
                );
                CREATE INDEX IF NOT EXISTS recognition_time ON recognitions (read_at);
                CREATE INDEX IF NOT EXISTS recognition_camera_time ON recognitions (camera_id, read_at);
                CREATE TABLE IF NOT EXISTS camera_fps (
                    camera_id TEXT PRIMARY KEY,
                    fps INTEGER NOT NULL
                );
            """)
            database.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in database.execute("PRAGMA table_info(recognitions)")}
            if "vehicle_snapshot" not in columns:
                database.execute("ALTER TABLE recognitions ADD COLUMN vehicle_snapshot BLOB")
        self.purge()

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as database, database:
            database.row_factory = sqlite3.Row
            database.execute("PRAGMA secure_delete = ON")
            yield database

    def camera_fps(self) -> dict[str, int]:
        with self.connect() as database:
            return dict(database.execute("SELECT camera_id, fps FROM camera_fps"))

    def set_camera_fps(self, camera_id: str, fps: int | None) -> None:
        with self.connect() as database:
            if fps is None:
                database.execute("DELETE FROM camera_fps WHERE camera_id = ?", (camera_id,))
            else:
                database.execute("INSERT OR REPLACE INTO camera_fps (camera_id, fps) VALUES (?, ?)",
                                 (camera_id, fps))

    def append(self, item: Recognition) -> None:
        with self.connect() as database:
            database.execute("""
                INSERT INTO recognitions (camera_id, camera_name, plate, appeared_at, read_at, snapshot, vehicle_snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (item.camera_id, item.camera_name, item.plate, item.appeared_at, item.read_at,
                  item.snapshot, item.vehicle_snapshot))

    def search(self, filters: Search) -> tuple[list[sqlite3.Row], bool]:
        cutoff = time() - RETENTION_SECONDS
        since = max(cutoff, filters.since) if filters.since is not None else cutoff
        with self.connect() as database:
            rows = database.execute("""
                SELECT id, camera_id, camera_name, plate, appeared_at, read_at,
                       vehicle_snapshot IS NOT NULL AS has_vehicle
                FROM recognitions
                WHERE read_at >= ? AND read_at > ?
                    AND (? = '' OR instr(plate, ?) > 0)
                    AND (? = '' OR camera_id = ?) AND (? IS NULL OR read_at <= ?)
                ORDER BY read_at DESC, id DESC
                LIMIT ? OFFSET ?
            """, (since, cutoff,
                  filters.plate, filters.plate, filters.camera, filters.camera, filters.until,
                  filters.until, PAGE_SIZE + 1, (filters.page - 1) * PAGE_SIZE)).fetchall()
        return rows[:PAGE_SIZE], len(rows) > PAGE_SIZE

    def cameras(self) -> dict[str, str]:
        with self.connect() as database:
            rows = database.execute("""
                SELECT camera_id, camera_name FROM recognitions WHERE read_at > ? ORDER BY id
            """, (time() - RETENTION_SECONDS,))
            return {row["camera_id"]: row["camera_name"] for row in rows}

    def snapshot(self, record_id: int, *, vehicle: bool = False) -> bytes | None:
        column = "vehicle_snapshot" if vehicle else "snapshot"
        with self.connect() as database:
            row = database.execute(f"SELECT {column} FROM recognitions WHERE id = ? AND read_at > ?",
                                   (record_id, time() - RETENTION_SECONDS)).fetchone()
        return row[column] if row else None

    def purge(self) -> None:
        with self.connect() as database:
            database.execute("DELETE FROM recognitions WHERE read_at <= ?", (time() - RETENTION_SECONDS,))
