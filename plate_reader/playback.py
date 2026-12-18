"""One independent reader per local video. The media clock drives tracking."""

import logging
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, time

from .config import Camera, Settings
from .focus import CameraFocus
from .journal import Journal
from .preview import Preview
from .tracking import PassageReader, RecognitionBackend
from .video import playback_frames

log = logging.getLogger(__name__)


class VideoPlayer:
    def __init__(self, path: Path, number: int, settings: Settings,
                 models: RecognitionBackend, journal: Journal, playing: Event, *,
                 focus: CameraFocus | None = None):
        self.camera = Camera(f"video-{number}", f"Видео {number} · {path.name}")
        self.reader = PassageReader(self.camera, models, settings, focus=focus)
        self.journal = journal
        self.playing = playing
        self.stop = Event()
        self.thread = Thread(target=self.run, name=self.camera.id)
        self.changed = Condition()
        self.frames = playback_frames(path, settings.analysis_fps, settings.preview_fps)
        self.offset, frame, self.analyze_first = next(self.frames)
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
        with self.changed:
            if previous:
                self.changed.wait_for(lambda: self.preview.tag != previous or self.state in ("done", "error"),
                                      timeout=0.5)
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
        offset, frame, analyze = self.offset, self.preview.frame, self.analyze_first
        last_analysis = -1.0
        while not self.stop.is_set():
            if not self.playing.wait(0.1):
                continue
            self.state = "playing"
            started = monotonic()
            if analyze:
                self.count += self.reader.process(frame, offset, time(), time, self.journal.append)
                last_analysis = offset
            with self.changed:
                labels = Preview.annotations(self.reader) if offset - last_analysis <= 0.4 else ()
                self.preview = Preview(frame, labels)
                self.offset = offset
                self.changed.notify_all()
            following = next(self.frames, None)
            if following is None:
                self.state = "done"
                return
            offset, frame, analyze = following
            # Slow inference stretches playback instead of skipping evidence.
            self.stop.wait(max(0, offset - self.offset - (monotonic() - started)))
