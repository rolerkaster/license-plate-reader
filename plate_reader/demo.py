from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time

import cv2
import numpy as np
import uvicorn

from .config import Camera, Settings
from .focus import CameraFocus
from .journal import Journal
from .playback import VideoPlayer
from .tracking import PassageReader, RecognitionBackend
from .web import Operator, create_app

PHOTOS = Camera("photos", "Демо · Фотографии")


def process_photos(paths: list[Path], settings: Settings, models: RecognitionBackend,
                   journal: Journal) -> tuple[int, int]:
    processed = with_readings = 0
    for path in paths:
        data = np.fromfile(path, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if frame is None:
            continue
        processed += 1
        # Each photo is a separate scene. Repeating it exercises confirmation,
        # but does not measure the quality of tracking a moving car.
        reader = PassageReader(PHOTOS, models, settings)
        for tick in range(settings.confirmation_frames):
            if reader.process(frame, tick / settings.analysis_fps, time(), time, journal.append):
                with_readings += 1
                break
    return processed, with_readings


def photo_status(photos: Path, settings: Settings, models: RecognitionBackend, journal: Journal) -> dict:
    paths = sorted(path for path in photos.iterdir()
                   if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise ValueError("В каталоге нет файлов JPEG, PNG или BMP.")
    print(f"Обработка фотографий на CPU · {len(paths)}")
    processed, found = process_photos(paths, settings, models, journal)
    if not processed:
        raise ValueError("Не удалось прочитать ни одну фотографию.")
    print(f"Прочитано фото · {processed} из {len(paths)}. С номером · {found}.")
    return {"id": PHOTOS.id, "name": PHOTOS.name, "state": "demo",
            "label": f"С номером · {found} из {processed} фото",
            "performance": "Указано время обработки фотографий"}


def demo(photos: Path | None, videos: list[Path] | None, port: int, settings: Settings,
         models: RecognitionBackend) -> None:
    with TemporaryDirectory() as directory, ExitStack() as stack:
        folder = Path(directory)
        journal = Journal(folder / "journal.sqlite3")
        operator, password = Operator.temporary()
        if photos is not None:
            status = photo_status(photos, settings, models, journal)
            app = create_app(journal, operator, lambda: [status], models=models, settings=settings)
        elif videos:
            playing = Event()
            focus = CameraFocus()
            players = [stack.enter_context(VideoPlayer(path, i, settings, models, journal, playing, focus=focus))
                       for i, path in enumerate(videos, 1)]
            app = create_app(journal, operator, lambda: [player.status() for player in players],
                             previews={p.camera.id: p for p in players}, playing=playing,
                             focus=focus, models=models, settings=settings)
            print("Войдите в журнал и нажмите «Запустить».")
        else:
            app = create_app(journal, operator, list, models=models, settings=settings)
            print("Войдите и выберите фото или видео для проверки.")
        print(f"http://127.0.0.1:{port}/  operator  {password}", flush=True)
        uvicorn.run(app, host="127.0.0.1", port=port,
                    proxy_headers=False, access_log=False, log_config=None)
