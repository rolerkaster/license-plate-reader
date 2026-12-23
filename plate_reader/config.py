import json
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

FPS_CHOICES = (5, 10, 15, 20, 25, 30)


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    monitor: int | None = None
    rtsp_env: str | None = None


@dataclass(frozen=True)
class Settings:
    cameras: tuple[Camera, ...]
    stream_url: str | None = None
    login_url: str | None = None
    analysis_fps: float = 6
    inference_threads: int = 2
    ocr_confidence: float = 0.75
    confirmation_frames: int = 2
    occlusion_seconds: float = 1.5
    use_proxy: bool = False
    preview_fps: int = 30
    stream_timeout_seconds: int = 15
    max_fps: int | None = None
    vehicle_model: str = "nano"

    def __post_init__(self):
        if self.vehicle_model not in ("nano", "s"):
            raise ValueError("Для vehicle_model выберите nano или s.")
        if self.max_fps is not None and (type(self.max_fps) is not int or not 1 <= self.max_fps <= 30):
            raise ValueError("zoneminder.max_fps должен быть целым числом от 1 до 30.")
        if type(self.stream_timeout_seconds) is not int or not 6 <= self.stream_timeout_seconds <= 60:
            raise ValueError("stream_timeout_seconds должен быть целым числом от 6 до 60.")
        if type(self.preview_fps) is not int or not 1 <= self.preview_fps <= 30:
            raise ValueError("preview_fps должен быть целым числом от 1 до 30.")
        if not isinstance(self.use_proxy, bool):
            raise TypeError("Для zoneminder.use_proxy укажите true или false.")
        if not 0 < self.analysis_fps <= 30 or not 1 <= self.inference_threads <= 32:
            raise ValueError("Проверьте analysis_fps (0–30) и inference_threads (1–32).")
        if not 0 < self.ocr_confidence <= 1 or not 1 <= self.confirmation_frames <= 10:
            raise ValueError("Проверьте ocr_confidence (0–1) и confirmation_frames (1–10).")
        if not 0 < self.occlusion_seconds <= 10:
            raise ValueError("occlusion_seconds должен быть больше 0 и не больше 10.")


def load_settings(path: Path) -> Settings:
    with path.open(encoding="utf-8-sig") as file:
        data = json.load(file)
    cameras = tuple(Camera(**camera) for camera in data.pop("cameras"))
    zone = data.pop("zoneminder", {})
    if not cameras or any(not camera.id or not camera.name for camera in cameras):
        raise ValueError("Укажите камеры с непустыми id и name.")
    if len({camera.id for camera in cameras}) != len(cameras):
        raise ValueError("У каждой камеры должен быть свой id.")
    for camera in cameras:
        if (camera.monitor is None) == (camera.rtsp_env is None):
            raise ValueError(f"Для {camera.id} укажите monitor или rtsp_env.")
        if camera.monitor is not None and (type(camera.monitor) is not int or camera.monitor < 1):
            raise ValueError(f"Некорректный monitor для {camera.id}.")
    settings = Settings(cameras=cameras, **zone, **data)
    if any(camera.monitor is not None for camera in cameras) and not settings.stream_url:
        raise ValueError("Укажите zoneminder.stream_url для камер с monitor.")
    for url in (settings.stream_url, settings.login_url):
        if url and (urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname):
            raise ValueError("Адреса ZoneMinder должны начинаться с http:// или https://.")
    return settings
