import logging
import ssl
from collections import deque
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from os import environ
from sqlite3 import Error as DatabaseError
from statistics import median
from threading import Condition, Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .config import Camera, Settings
from .focus import CameraFocus
from .journal import Journal
from .models import RecognitionModels
from .preview import Annotations, Preview
from .tracking import PassageReader

log = logging.getLogger(__name__)
JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
MAX_JPEG_BYTES = 16 * 1024 * 1024
STALE_AFTER = 6
MAX_OVERLAY_AGE = 0.4


@dataclass(frozen=True)
class CameraImage:
    image: np.ndarray
    jpeg: bytes | None = None


def mjpeg_frames(response: httpx.Response, timeout: int) -> Iterator[CameraImage]:
    buffer = bytearray()
    last_frame = monotonic()
    search_from = 2
    for chunk in response.iter_bytes():
        buffer.extend(chunk)
        while buffer:
            start = buffer.find(JPEG_START)
            if start == -1:
                del buffer[:-1]
                break
            if start:
                del buffer[:start]
            end = buffer.find(JPEG_END, search_from)
            length = len(buffer) if end == -1 else end + len(JPEG_END)
            if length > MAX_JPEG_BYTES:
                raise OSError("Слишком большой кадр MJPEG")
            if end == -1:
                # Only the last byte can start an end marker in the next chunk.
                search_from = max(2, len(buffer) - 1)
                break
            search_from = 2
            raw = bytes(memoryview(buffer)[:length])
            del buffer[:length]
            try:
                frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                frame = None
            if frame is not None:
                last_frame = monotonic()
                yield CameraImage(frame, raw)
        if monotonic() - last_frame > timeout:
            raise TimeoutError("Нет кадров MJPEG")


def zoneminder_auth(client: httpx.Client, login_url: str | None) -> dict[str, str]:
    if not login_url:
        return {}
    response = client.post(login_url, data={"user": environ["ZONEMINDER_USER"],
                                          "pass": environ["ZONEMINDER_PASSWORD"]})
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


def http_frames(camera: Camera, settings: Settings) -> Generator[CameraImage, None, None]:
    if settings.stream_url is None:
        raise ValueError("Не настроен URL потока ZoneMinder")
    # ZoneMinder is reached via VPN. Keep SSL_CERT_FILE usable without proxy settings.
    with httpx.Client(timeout=httpx.Timeout(settings.stream_timeout_seconds, connect=8), follow_redirects=False,
                      trust_env=settings.use_proxy, verify=ssl.create_default_context()) as client:
        params = {"mode": "jpeg", "monitor": str(camera.monitor),
                  "maxfps": str(max(settings.preview_fps, ceil(settings.analysis_fps))), "buffer": "0"}
        params.update(zoneminder_auth(client, settings.login_url))
        url = httpx.URL(settings.stream_url)
        url = url.copy_with(params=[*url.params.multi_items(), *params.items()])
        with client.stream("GET", url) as response:
            response.raise_for_status()
            if response.status_code != 200:
                raise OSError("Неожиданный ответ на запрос потока ZoneMinder")
            yield from mjpeg_frames(response, settings.stream_timeout_seconds)


def rtsp_frames(url: str, timeout: int) -> Generator[CameraImage, None, None]:
    capture = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                   cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout * 1000])
    try:
        if not capture.isOpened():
            raise OSError("Не удалось открыть RTSP-поток")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield CameraImage(frame)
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


@dataclass(frozen=True)
class Overlay:
    tick: float
    shape: tuple[int, ...]
    vehicles: Annotations

    def for_frame(self, tick: float, image: np.ndarray) -> Annotations:
        if self.shape == image.shape and 0 <= tick - self.tick <= MAX_OVERLAY_AGE:
            return self.vehicles
        return ()


def stream_error(error: Exception) -> str:
    # Never send exception messages, URLs or API responses to the browser or log.
    if isinstance(error, httpx.HTTPStatusError):
        return f"ZoneMinder ответил HTTP {error.response.status_code}"
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        return "Нет связи с ZoneMinder. Проверьте VPN и адрес сервера."
    if isinstance(error, httpx.TimeoutException):
        return "Истекло время ожидания ответа ZoneMinder."
    if isinstance(error, TimeoutError):
        return "Поток не содержит читаемых кадров MJPEG."
    if isinstance(error, (httpx.RemoteProtocolError, httpx.ReadError)):
        return "Соединение с ZoneMinder прервано."
    return "Не удалось получить видеопоток."


class CameraWorker:
    def __init__(self, camera: Camera, settings: Settings, models: RecognitionModels, journal: Journal,
                 *, focus: CameraFocus | None = None):
        self.camera = camera
        self.settings = settings
        self.reader = PassageReader(camera, models, settings, focus=focus)
        self.journal = journal
        self.stop_event = Event()
        self.changed_frame = Condition()
        self.latest: Frame | None = None
        self._preview: Preview | None = None
        self.state = "connecting"
        self.problem = ""
        self.last_frame_at = 0.0
        self.reconnects = 0
        self.last_failure = ""
        self.received_at: deque[float] = deque(maxlen=600)
        self.preview_at: deque[float] = deque(maxlen=600)
        self.overlay: Overlay | None = None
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
                thread.join(timeout=STALE_AFTER + 1)

    def capture(self) -> None:
        generation, backoff = 0, 1
        while not self.stop_event.is_set():
            generation += 1
            stable_since = None
            next_preview = 0.0
            interval = 1 / self.settings.preview_fps
            problem = "Поток прерван."
            frames = (rtsp_frames(environ[self.camera.rtsp_env], self.settings.stream_timeout_seconds)
                      if self.camera.rtsp_env
                      else http_frames(self.camera, self.settings))
            try:
                for captured in frames:
                    if self.stop_event.is_set():
                        return
                    image = captured.image
                    received_tick = monotonic()
                    with self.changed_frame:
                        if stable_since is None:
                            log.info("%s · поток доступен · %d×%d", self.camera.name, image.shape[1], image.shape[0])
                            self.problem = ""
                        if stable_since is None or received_tick - self.last_frame_at > STALE_AFTER:
                            stable_since = received_tick
                        self.latest = Frame(image, time(), received_tick, generation)
                        self.received_at.append(received_tick)
                        if received_tick >= next_preview:
                            labels = self.overlay.for_frame(received_tick, image) if self.overlay else ()
                            self._preview = Preview(image, labels, captured.jpeg)
                            self.preview_at.append(received_tick)
                            next_preview = max(next_preview + interval, received_tick + interval * 0.5)
                        self.last_frame_at = received_tick
                        self.state = "live"
                        self.changed_frame.notify_all()
                    if received_tick - stable_since >= 10:
                        backoff = 1
            except (OSError, TypeError, ValueError, httpx.HTTPError, cv2.error) as error:
                problem = stream_error(error)
            finally:
                frames.close()
                with self.changed_frame:
                    self.latest = None
                    self._preview = None
                    self.overlay = None
                    self.received_at.clear()
                    self.preview_at.clear()
                    self.processed_at.clear()
                    self.state = "reconnecting"
                    if not self.stop_event.is_set():
                        self.reconnects += 1
                        self.last_failure = f"{datetime.now():%d.%m %H:%M:%S} · {problem}"
                    self.problem = problem
                    self.changed_frame.notify_all()
            if self.stop_event.is_set():
                break
            log.warning("%s · %s Повтор через %d с · сбоев %d",
                        self.camera.name, problem, backoff, self.reconnects)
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
        last_tick, next_tick, connection = 0.0, 0.0, 0
        interval = 1 / self.settings.analysis_fps
        while not self.stop_event.is_set():
            frame = self.wait_for_frame(connection, next_tick)
            if self.stop_event.is_set():
                break
            if frame is None:
                continue
            if frame.connection != connection:
                self.reader.reset()
                next_tick = 0.0
            last_tick, connection = frame.received_tick, frame.connection
            next_tick = max(next_tick + interval, last_tick + interval * 0.5)
            try:
                found = self.reader.process(frame.image, frame.received_tick, frame.received_at,
                                            time, self.journal.append)
            except (DatabaseError, OSError, cv2.error, RuntimeError):
                log.exception("Ошибка обработки кадра камеры %s", self.camera.id)
                with self.changed_frame:
                    if self.latest and self.latest.connection == frame.connection:
                        self.problem = "Ошибка распознавания. Повторяем обработку."
                        self.changed_frame.notify_all()
                self.stop_event.wait(1)
                continue
            processed = monotonic()
            with self.changed_frame:
                if self.latest and self.latest.connection == frame.connection:
                    self.overlay = Overlay(last_tick, frame.image.shape, Preview.annotations(self.reader))
                    preview = self._preview
                    if preview is not None and self.preview_at[-1] >= last_tick:
                        labels = self.overlay.for_frame(self.preview_at[-1], preview.frame)
                        if labels != preview.vehicles:
                            self._preview = Preview(preview.frame, labels, preview.source_jpeg)
                    self.problem = ""
                    self.changed_frame.notify_all()
                    self.processed_at.append(processed)
                    if found:
                        self.delays.append(processed - frame.received_tick)

    @property
    def preview(self) -> Preview | None:
        return self.wait_preview(None)

    def wait_preview(self, previous: str | None) -> Preview | None:
        with self.changed_frame:
            if previous:
                self.changed_frame.wait_for(
                    lambda: self._preview is None or self._preview.tag != previous or self.stop_event.is_set(),
                    timeout=1,
                )
            if monotonic() - self.last_frame_at > STALE_AFTER:
                return None
            return self._preview

    def status(self) -> dict:
        now = monotonic()

        def rate(ticks: deque[float]) -> float:
            recent = [tick for tick in ticks if tick >= now - 5]
            if len(recent) < 2:
                return 0.0
            # Include a long wait after the last sample, without penalising a
            # healthy stream for the fraction of a frame still in progress.
            between_frames = (len(recent) - 1) / max(0.001, recent[-1] - recent[0])
            over_window = len(recent) / max(0.001, now - recent[0])
            return round(min(between_frames, over_window), 1)

        with self.changed_frame:
            state = "stalled" if self.state == "live" and now - self.last_frame_at > STALE_AFTER else self.state
            problem = "Нет свежего кадра. Ждём продолжения потока." if state == "stalled" else self.problem
            reconnects, last_failure = self.reconnects, self.last_failure
            input_rate = rate(self.received_at)
            preview_rate, analysis_rate = rate(self.preview_at), rate(self.processed_at)
            delay = median(self.delays) if self.delays else None
        labels = {"stalled": "Задержка видео", "live": "Поток доступен",
                  "connecting": "Подключение", "reconnecting": "Переподключение"}
        performance = (f"Видео {preview_rate:.1f} кадр/с · анализ {analysis_rate:.1f} кадр/с"
                       if state == "live" else "")
        if delay is not None and performance:
            performance += f" · обработка кадра {delay * 1000:.0f} мс"
        return {"id": self.camera.id, "name": self.camera.name, "state": state,
                "input_fps": input_rate, "preview_fps": preview_rate, "analysis_fps": analysis_rate,
                "reconnects": reconnects, "last_failure": last_failure,
                "label": labels[state], "performance": problem or performance}
