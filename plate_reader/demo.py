import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

import cv2
import numpy as np
import uvicorn

from .config import Camera, Settings
from .journal import Journal
from .models import RecognitionModels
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


def demo(photos: Path, port: int, model_dir: Path, settings: Settings) -> None:
    paths = sorted(path for path in photos.iterdir()
                   if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not paths:
        raise ValueError("В каталоге нет файлов JPEG, PNG или BMP.")
    print(f"Обработка фотографий на CPU · {len(paths)}")
    models = RecognitionModels(model_dir, settings)
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        journal = Journal(folder / "journal.sqlite3")
        processed, found = process_photos(paths, settings, models, journal)
        if not processed:
            raise ValueError("Не удалось прочитать ни одну фотографию.")
        password = secrets.token_urlsafe(12)
        Operator.create(folder / "operator.json", password)
        operator = Operator.load(folder / "operator.json")
        status = {"id": PHOTOS.id, "name": PHOTOS.name, "state": "demo",
                  "label": f"С номером · {found} из {processed} фото",
                  "performance": "Указано время обработки фотографий"}
        print(f"Прочитано фото · {processed} из {len(paths)}. С номером · {found}.")
        print(f"http://127.0.0.1:{port}/  operator  {password}", flush=True)
        uvicorn.run(create_app(journal, operator, lambda: [status]), host="127.0.0.1", port=port,
                    proxy_headers=False, access_log=False, log_config=None)
