import logging
import sqlite3
import ssl
from collections import deque
from collections.abc import Generator, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from os import environ
from statistics import median
from threading import Condition, Event, Thread
from time import monotonic, time
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .config import FPS_CHOICES, Camera, Settings
from .focus import CameraFocus
from .journal import Journal
from .models import RecognitionModels
from .preview import Annotations, Preview
from .tracking import PassageReader, PlatePatch, Recognition

log = logging.getLogger(__name__)
JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
MAX_JPEG_BYTES = 16 * 1024 * 1024
STALE_AFTER = 6
VPN_CONNECT_TIMEOUT = 4
VPN_RETRY_LIMIT = 4
MAX_OVERLAY_AGE = 0.4
MAX_STATIONARY_AGE = 1.5
PREVIEW_JITTER = 0.030  # Allow slightly less than one frame at 30 FPS.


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


def request_limit(settings: Settings) -> int:
    return min(settings.max_fps or 30, max(settings.preview_fps, ceil(settings.analysis_fps)))


class AutoRate:
    """Measure delivered frames independently for each ZoneMinder connection."""

    PROBE_SECONDS = 60

    def __init__(self, ceiling: int):
        self.ceiling = ceiling
        self.last_probe: float | None = None
        self.probe_delay = self.PROBE_SECONDS
        self.window_start: float | None = None
        self.frames = 0
        self.healthy_since = 0.0

    def lower(self, fps: int, now: float) -> int:
        # A camera with a lower native rate shouldn't reopen every minute.
        if self.last_probe is not None and now - self.last_probe < 30:
            self.probe_delay = min(self.probe_delay * 2, 600)
        self.last_probe = None
        return max(1, fps // 2)

    def observe(self, fps: int, now: float, *, restart: bool) -> int:
        if restart or self.window_start is None:
            self.window_start = self.healthy_since = now
            self.frames = 0
            return fps
        self.frames += 1
        elapsed = now - self.window_start
        if elapsed < 12:
            return fps
        delivered = self.frames / elapsed
        self.window_start = now
        self.frames = 0
        if delivered < fps * 0.55:
            return self.lower(fps, now)
        if delivered < fps * 0.8:
            self.healthy_since = now
            return fps
        if self.last_probe is not None and now - self.last_probe >= 30:
            self.probe_delay = self.PROBE_SECONDS
            self.last_probe = None
        if fps < self.ceiling and now - self.healthy_since >= self.probe_delay:
            self.last_probe = now
            return min(self.ceiling, fps * 2)
        return fps


def http_frames(camera: Camera, settings: Settings, *, fps: int | None = None) -> Generator[CameraImage, None, None]:
    if settings.stream_url is None:
        raise ValueError("Не настроен URL потока ZoneMinder")
    # ZoneMinder is reached via VPN. Keep SSL_CERT_FILE usable without proxy settings.
    connect_timeout = 8 if settings.use_proxy else VPN_CONNECT_TIMEOUT
    with httpx.Client(timeout=httpx.Timeout(settings.stream_timeout_seconds, connect=connect_timeout),
                      follow_redirects=False,
                      trust_env=settings.use_proxy, verify=ssl.create_default_context()) as client:
        params = {"mode": "jpeg", "monitor": str(camera.monitor),
                  "maxfps": str(fps or request_limit(settings)), "buffer": "0"}
        params.update(zoneminder_auth(client, settings.login_url))
        url = httpx.URL(settings.stream_url).copy_merge_params(params)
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
    patches: tuple[PlatePatch | None, ...]

    @classmethod
    def capture(cls, tick: float, image: np.ndarray, reader: PassageReader) -> "Overlay":
        # A stationary vehicle can be visible long before its plate is legible.
        # Never use the body alone to carry a confirmed text to a later frame.
        patches = tuple(
            track.confirmed_patch if track.candidate else PlatePatch(track.box, PlatePatch.sample(image, track.box))
            for track in reader.visible
        )
        return cls(tick, image.shape, Preview.annotations(reader), patches)

    def for_frame(self, tick: float, image: np.ndarray) -> Annotations:
        age = tick - self.tick
        if self.shape != image.shape or not 0 <= age <= MAX_STATIONARY_AGE:
            return ()
        if age <= MAX_OVERLAY_AGE:
            return self.vehicles
        return tuple(item for item, patch in zip(self.vehicles, self.patches, strict=True)
                     if patch and patch.matches(image))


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
                 *, focus: CameraFocus | None = None, fps: int | None = None):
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
        self.fps_mode = fps if fps in FPS_CHOICES else None
        self.auto_rate = AutoRate(request_limit(settings))
        self.requested_fps = None if camera.rtsp_env else (self.fps_mode or self.auto_rate.ceiling)
        self.last_failure = ""
        self.analysis_errors = 0
        self.last_analysis_error = ""
        self.received: deque[tuple[float, int]] = deque(maxlen=600)
        self.preview_at: deque[float] = deque(maxlen=600)
        self.overlay: Overlay | None = None
        self.processed: deque[tuple[float, float]] = deque(maxlen=200)
        self.delays: deque[float] = deque(maxlen=50)
        self.threads = [Thread(target=self.capture, daemon=True, name=f"capture-{camera.id}"),
                        Thread(target=self.recognize, daemon=True, name=f"recognition-{camera.id}")]

    def set_fps(self, fps: int | None) -> None:
        with self.changed_frame:
            if fps == self.fps_mode:
                return
            self.fps_mode = fps
            if not self.camera.rtsp_env:
                self.auto_rate = AutoRate(request_limit(self.settings))
                self.requested_fps = fps or self.auto_rate.ceiling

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
            next_preview = None
            preview_limit = None
            problem = "Поток прерван."
            unreachable = False
            switching = False
            with self.changed_frame:
                active_fps = self.requested_fps
            frames = (rtsp_frames(environ[self.camera.rtsp_env], self.settings.stream_timeout_seconds)
                      if self.camera.rtsp_env
                      else http_frames(self.camera, self.settings, fps=active_fps))
            try:
                for captured in frames:
                    if self.stop_event.is_set():
                        return
                    image = captured.image
                    received_tick = monotonic()
                    with self.changed_frame:
                        restart = stable_since is None or received_tick - self.last_frame_at > STALE_AFTER
                        if active_fps and self.fps_mode is None and active_fps == self.requested_fps:
                            self.requested_fps = self.auto_rate.observe(active_fps, received_tick, restart=restart)
                        if active_fps != self.requested_fps:
                            switching = True
                            break
                        if stable_since is None:
                            log.info("%s · поток доступен · %d×%d", self.camera.name, image.shape[1], image.shape[0])
                            self.problem = ""
                        if restart:
                            stable_since = received_tick
                        self.latest = Frame(image, time(), received_tick, generation)
                        self.received.append((received_tick, len(captured.jpeg) if captured.jpeg else 0))
                        limit = self.fps_mode or self.settings.preview_fps
                        if preview_limit != limit:
                            preview_limit = limit
                            next_preview = None
                        if next_preview is None or received_tick >= next_preview:
                            labels = self.overlay.for_frame(received_tick, image) if self.overlay else ()
                            self._preview = Preview(image, labels, captured.jpeg)
                            self.preview_at.append(received_tick)
                            # Keep a fixed schedule through jitter. Reset after a long pause.
                            interval = 1 / limit
                            if next_preview is None or received_tick - next_preview > interval + PREVIEW_JITTER:
                                next_preview = received_tick + interval - PREVIEW_JITTER
                            else:
                                next_preview += interval
                        self.last_frame_at = received_tick
                        self.state = "live"
                        self.changed_frame.notify_all()
                    if received_tick - stable_since >= 10:
                        backoff = 1
            except (OSError, TypeError, ValueError, httpx.HTTPError, cv2.error) as error:
                problem = stream_error(error)
                unreachable = (not self.settings.use_proxy
                               and isinstance(error, (httpx.ConnectTimeout, httpx.ConnectError)))
            finally:
                frames.close()
                with self.changed_frame:
                    switching = switching or active_fps != self.requested_fps
                    self.latest = None
                    if not switching:
                        self._preview = None
                    self.overlay = None
                    self.received.clear()
                    self.preview_at.clear()
                    self.processed.clear()
                    self.delays.clear()
                    self.state = "connecting" if switching else "reconnecting"
                    if not switching and not self.stop_event.is_set():
                        self.reconnects += 1
                        self.last_failure = f"{datetime.now():%d.%m %H:%M:%S} · {problem}"
                    self.problem = "" if switching else problem
                    self.changed_frame.notify_all()
            if self.stop_event.is_set():
                break
            if switching:
                backoff = 1
                continue
            # A missing VPN route warrants a prompt retry. HTTP errors, auth
            # failures and broken streams still get the full server backoff.
            delay = min(backoff, VPN_RETRY_LIMIT) if unreachable else backoff
            log.warning("%s · %s Повтор через %d с · сбоев %d",
                        self.camera.name, problem, delay, self.reconnects)
            self.stop_event.wait(delay)
            with self.changed_frame:
                # Failed logins and missing VPN routes tell us nothing about bandwidth.
                if (active_fps and active_fps == self.requested_fps and self.fps_mode is None
                        and stable_since is not None and self.last_frame_at - stable_since < 10
                        and not self.stop_event.is_set()):
                    self.requested_fps = self.auto_rate.lower(active_fps, self.last_frame_at)
            backoff = min(backoff * 2, 15)

    def wait_for_frame(self, connection: int, after: float) -> Frame | None:
        def ready() -> bool:
            return self.stop_event.is_set() or (
                self.latest is not None and (self.latest.connection != connection
                                            or self.latest.received_tick >= after)
            )

        with self.changed_frame:
            return self.latest if self.changed_frame.wait_for(ready, timeout=1) else None

    def save_confirmation(self, item: Recognition) -> None:
        # Retry the same snapshot and timestamp even if the car has already left.
        for attempt in range(3):
            try:
                self.journal.append(item)
                return
            except sqlite3.OperationalError:
                if attempt == 2 or self.stop_event.wait(.25 * (attempt + 1)):
                    raise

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
                next_tick = 0.0
            last_tick, connection = frame.received_tick, frame.connection
            next_tick = max(next_tick + interval, last_tick + interval * 0.5)
            try:
                found = self.reader.process(frame.image, frame.received_tick, frame.received_at,
                                            time, self.save_confirmation, connection=connection)
            except Exception as error:  # noqa: BLE001 — isolate one frame, never log exception payloads
                # This is the boundary of a long-lived worker. Some native model
                # exceptions inherit directly from Exception and may include user data.
                log.error("Ошибка обработки кадра камеры %s (%s)", self.camera.id, type(error).__name__)
                with self.changed_frame:
                    if self.latest and self.latest.connection == frame.connection:
                        self.analysis_errors += 1
                        self.last_analysis_error = f"{datetime.now():%d.%m %H:%M:%S}"
                        if isinstance(error, sqlite3.Error):
                            self.problem = "Не удалось сохранить запись. Проверьте журнал и свободное место."
                            self.last_analysis_error += " · ошибка записи в журнал"
                        else:
                            self.problem = "Ошибка распознавания. Повторяем обработку."
                        self.changed_frame.notify_all()
                self.stop_event.wait(1)
                continue
            processed = monotonic()
            with self.changed_frame:
                if self.latest and self.latest.connection == frame.connection:
                    self.overlay = Overlay.capture(last_tick, frame.image, self.reader)
                    preview = self._preview
                    if preview is not None and self.preview_at[-1] >= last_tick:
                        labels = self.overlay.for_frame(self.preview_at[-1], preview.frame)
                        if labels != preview.vehicles:
                            self._preview = Preview(preview.frame, labels, preview.source_jpeg)
                    self.problem = ""
                    self.changed_frame.notify_all()
                    self.processed.append((processed, processed - frame.received_tick))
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

        def rate(ticks: Iterable[float]) -> float:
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
            fps_mode, requested_fps = self.fps_mode, self.requested_fps
            analysis_errors, last_analysis_error = self.analysis_errors, self.last_analysis_error
            received = [(tick, size) for tick, size in self.received if tick >= now - 5]
            input_rate = rate(tick for tick, _ in received)
            # Only MJPEG supplies original packet sizes. OpenCV exposes decoded RTSP pixels.
            input_mbps = None
            if len(received) >= 2 and received[-1][1]:
                mean_bytes = sum(size for _, size in received) / len(received)
                input_mbps = round(input_rate * mean_bytes * 8 / 1_000_000, 2)
            processed = [(tick, delay) for tick, delay in self.processed if tick >= now - 5]
            preview_rate, analysis_rate = rate(self.preview_at), rate(tick for tick, _ in processed)
            analysis_ms = round(median(delay for _, delay in processed) * 1000, 2) if processed else None
            delay = median(self.delays) if self.delays else None
            detections = None
            if state == "live" and self.overlay and now - self.overlay.tick <= STALE_AFTER:
                vehicles = self.overlay.vehicles
                detections = {"total": len(vehicles), "confirmed": sum(bool(text) for _, text in vehicles)}
        labels = {"stalled": "Задержка видео", "live": "Поток доступен",
                  "connecting": "Подключение", "reconnecting": "Переподключение"}
        performance = (f"Видео {preview_rate:.1f} FPS · анализ {analysis_rate:.1f} FPS"
                       if state == "live" else "")
        if delay is not None and performance:
            performance += f" · до записи {delay * 1000:.0f} мс"
        return {"id": self.camera.id, "name": self.camera.name, "state": state,
                "detections": detections,
                "input_fps": input_rate, "preview_fps": preview_rate, "analysis_fps": analysis_rate,
                "input_mbps": input_mbps, "analysis_ms": analysis_ms,
                "fps_mode": fps_mode, "requested_fps": requested_fps,
                "reconnects": reconnects, "last_failure": last_failure,
                "analysis_errors": analysis_errors, "last_analysis_error": last_analysis_error,
                "label": labels[state], "performance": problem or performance}
