import logging
from collections import deque
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from os import environ
from sqlite3 import Error as DatabaseError
from statistics import median
from threading import Condition, Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from .config import Camera, Settings
from .journal import Journal
from .models import RecognitionModels
from .tracking import PassageReader

log = logging.getLogger(__name__)
JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
MAX_JPEG_BYTES = 16 * 1024 * 1024
STREAM_TIMEOUT = 6


def mjpeg_frames(response: requests.Response) -> Iterator[np.ndarray]:
    buffer = bytearray()
    last_frame = monotonic()
    for chunk in response.iter_content(chunk_size=8192):
        buffer.extend(chunk)
        while buffer:
            start = buffer.find(JPEG_START)
            if start == -1:
                del buffer[:-1]
                break
            if start:
                del buffer[:start]
            end = buffer.find(JPEG_END, 2)
            if end == -1:
                if len(buffer) > MAX_JPEG_BYTES:
                    raise OSError("Слишком большой кадр MJPEG")
                break
            end += len(JPEG_END)
            raw = bytes(buffer[:end])
            del buffer[:end]
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                last_frame = monotonic()
                yield frame
        if monotonic() - last_frame > STREAM_TIMEOUT:
            raise OSError("Нет кадров MJPEG")


def zoneminder_auth(session: requests.Session, login_url: str | None) -> dict[str, str]:
    if not login_url:
        return {}
    response = session.post(login_url, data={"user": environ["ZONEMINDER_USER"],
                                            "pass": environ["ZONEMINDER_PASSWORD"]},
                            timeout=(5, STREAM_TIMEOUT), allow_redirects=False)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise TypeError("Неожиданный ответ API ZoneMinder")
    if isinstance(payload.get("access_token"), str) and payload["access_token"]:
        return {"token": payload["access_token"]}
    legacy = payload.get("credentials", "")
    if isinstance(legacy, str) and legacy.startswith("auth=") and not payload.get("append_password"):
        return {"auth": legacy.removeprefix("auth=")}
    raise ValueError("У ZoneMinder нет токена для живого потока")


def http_frames(camera: Camera, settings: Settings) -> Generator[np.ndarray, None, None]:
    if settings.stream_url is None:
        raise ValueError("Не настроен URL потока ZoneMinder")
    with requests.Session() as session:
        params = {"mode": "jpeg", "monitor": str(camera.monitor),
                  "maxfps": str(max(1, round(settings.analysis_fps))), "buffer": "0"}
        params.update(zoneminder_auth(session, settings.login_url))
        with session.get(settings.stream_url, params=params, stream=True, timeout=(5, STREAM_TIMEOUT),
                         allow_redirects=False) as response:
            response.raise_for_status()
            if response.status_code != 200:
                raise OSError("Неожиданный ответ на запрос потока ZoneMinder")
            yield from mjpeg_frames(response)


def rtsp_frames(url: str) -> Generator[np.ndarray, None, None]:
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                   cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_TIMEOUT * 1000])
    try:
        if not capture.isOpened():
            raise OSError("Не удалось открыть RTSP-поток")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def validate_stream_credentials(settings: Settings) -> None:
    needs_login = settings.login_url and any(camera.monitor is not None for camera in settings.cameras)
    if needs_login and not (environ.get("ZONEMINDER_USER") and environ.get("ZONEMINDER_PASSWORD")):
        raise ValueError("Задайте ZONEMINDER_USER и ZONEMINDER_PASSWORD для входа в ZoneMinder.")
    for camera in settings.cameras:
        if camera.rtsp_env:
            url = urlsplit(environ.get(camera.rtsp_env, ""))
            if url.scheme not in ("rtsp", "rtsps") or not url.hostname:
                raise ValueError(f"Задайте RTSP-адрес камеры {camera.name} в {camera.rtsp_env}.")


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    received_at: float
    received_tick: float
    connection: int


class CameraWorker:
    def __init__(self, camera: Camera, settings: Settings, models: RecognitionModels, journal: Journal):
        self.camera = camera
        self.settings = settings
        self.reader = PassageReader(camera, models, settings)
        self.journal = journal
        self.stop_event = Event()
        self.changed_frame = Condition()
        self.latest: Frame | None = None
        self.state = "connecting"
        self.last_frame_at = 0.0
        self.processed_at: deque[float] = deque(maxlen=2000)
        self.delays: deque[float] = deque(maxlen=50)
        self.threads = [Thread(target=self.capture, daemon=True, name=f"capture-{camera.id}"),
                        Thread(target=self.recognize, daemon=True, name=f"recognition-{camera.id}")]

    def start(self) -> None:
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        with self.changed_frame:
            self.changed_frame.notify_all()

    def join(self) -> None:
        for thread in self.threads:
            if thread.ident is not None:
                thread.join(timeout=STREAM_TIMEOUT + 1)

    def capture(self) -> None:
        generation, backoff = 0, 1
        while not self.stop_event.is_set():
            generation += 1
            frames = (rtsp_frames(environ[self.camera.rtsp_env]) if self.camera.rtsp_env
                      else http_frames(self.camera, self.settings))
            try:
                for image in frames:
                    if self.stop_event.is_set():
                        return
                    received_tick = monotonic()
                    with self.changed_frame:
                        self.latest = Frame(image, time(), received_tick, generation)
                        self.last_frame_at = received_tick
                        self.state = "live"
                        self.changed_frame.notify()
                    backoff = 1
            except (OSError, TypeError, ValueError, requests.RequestException, cv2.error) as error:
                # URLs and API responses may contain credentials.
                log.info("Поток %s прерван (%s)", self.camera.id, type(error).__name__)
            finally:
                frames.close()
                with self.changed_frame:
                    self.latest = None
                    self.state = "reconnecting"
            self.stop_event.wait(backoff)
            backoff = min(backoff * 2, 15)

    def wait_for_frame(self, connection: int, after: float) -> Frame | None:
        def ready() -> bool:
            return self.stop_event.is_set() or (
                self.latest is not None and (self.latest.connection != connection
                                            or self.latest.received_tick >= after)
            )

        with self.changed_frame:
            return self.latest if self.changed_frame.wait_for(ready, timeout=1) else None

    def recognize(self) -> None:
        last_tick, connection = 0.0, 0
        interval = 1 / self.settings.analysis_fps
        while not self.stop_event.is_set():
            frame = self.wait_for_frame(connection, last_tick + interval * 0.9)
            if self.stop_event.is_set():
                break
            if frame is None:
                continue
            if frame.connection != connection or frame.received_tick - last_tick > STREAM_TIMEOUT:
                self.reader.reset()
            last_tick, connection = frame.received_tick, frame.connection
            try:
                found = self.reader.process(frame.image, frame.received_tick, frame.received_at,
                                            time, self.journal.append)
            except (DatabaseError, OSError, cv2.error, RuntimeError):
                log.exception("Ошибка обработки кадра камеры %s", self.camera.id)
                self.stop_event.wait(1)
                continue
            processed = monotonic()
            with self.changed_frame:
                self.processed_at.append(processed)
                if found:
                    self.delays.append(processed - frame.received_tick)

    def status(self) -> dict:
        now = monotonic()
        with self.changed_frame:
            state = "reconnecting" if self.state == "live" and now - self.last_frame_at > STREAM_TIMEOUT else self.state
            recent = [tick for tick in self.processed_at if tick >= now - 20]
            delay = median(self.delays) if self.delays else None
        labels = {"live": "Поток доступен", "connecting": "Подключение", "reconnecting": "Переподключение"}
        rate = (len(recent) - 1) / max(0.001, recent[-1] - recent[0]) if len(recent) >= 2 else 0
        performance = f"{rate:.1f} кадр/с" if state == "live" else ""
        if delay is not None and performance:
            performance += f" · обработка кадра {delay * 1000:.0f} мс"
        return {"id": self.camera.id, "name": self.camera.name, "state": state,
                "label": labels[state], "performance": performance}
