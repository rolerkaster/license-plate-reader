"""One independent reader per local video. The media clock drives tracking."""

import logging
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time

from .config import Camera, Settings
from .journal import Journal
from .preview import Preview
from .tracking import PassageReader, RecognitionBackend
from .video import video_frames

log = logging.getLogger(__name__)


class VideoPlayer:
    def __init__(self, path: Path, number: int, settings: Settings,
                 models: RecognitionBackend, journal: Journal, playing: Event):
        self.camera = Camera(f"video-{number}", f"Видео {number} · {path.name}")
        self.reader = PassageReader(self.camera, models, settings)
        self.journal = journal
        self.playing = playing
        self.stop = Event()
        self.thread = Thread(target=self.run, name=self.camera.id)
        self.frames = video_frames(path, settings.analysis_fps)
        self.offset, frame = next(self.frames)
        self.preview = Preview(frame)
        self.count = 0
        self.state = "ready"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def wait_preview(self, previous: str | None) -> Preview:
        return self.preview

    def status(self) -> dict:
        state = self.state
        if state in ("ready", "playing") and self.playing.is_set():
            state = "playing"
        elif state == "playing":
            state = "paused"
        labels = {"ready": "Готово к запуску", "paused": "Пауза", "playing": "Обработка",
                  "done": "Завершено", "error": "Ошибка обработки"}
        return {"id": self.camera.id, "name": self.camera.name, "state": state,
                "label": labels[state], "performance": f"{self.offset:.1f} с · записей {self.count}"}

    def run(self) -> None:
        try:
            self.process()
        except Exception:
            self.state = "error"
            log.exception("Не удалось обработать %s", self.camera.name)
        finally:
            self.frames.close()

    def process(self) -> None:
        offset, frame = self.offset, self.preview.frame
        while not self.stop.is_set():
            if not self.playing.wait(0.1):
                continue
            self.state = "playing"
            started = monotonic()
            self.count += self.reader.process(frame, offset, time(), time, self.journal.append)
            self.preview = Preview.capture(frame, self.reader)
            self.offset = offset
            following = next(self.frames, None)
            if following is None:
                self.state = "done"
                return
            offset, frame = following
            # Slow inference stretches playback instead of skipping evidence.
            self.stop.wait(max(0, offset - self.offset - (monotonic() - started)))
