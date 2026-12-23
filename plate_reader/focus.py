"""Optional additional vehicle search, stored in relative source coordinates."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .reading import Box


@dataclass(frozen=True)
class FocusArea:
    left: float
    top: float
    right: float
    bottom: float

    def __post_init__(self):
        if (any(type(value) not in (int, float) for value in self.coordinates())
                or not 0 <= self.left < self.right <= 1 or not 0 <= self.top < self.bottom <= 1):
            raise ValueError("Проверьте границы зоны поиска.")

    def coordinates(self) -> tuple[float, float, float, float]:
        return (self.left, self.top, self.right, self.bottom)

    def pixels(self, width: int, height: int) -> Box:
        return (round(self.left * width), round(self.top * height),
                round(self.right * width), round(self.bottom * height))


class CameraFocus:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = Lock()
        self._areas: dict[str, FocusArea] = {}
        if path and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict) or not all(isinstance(area, list) for area in data.values()):
                    raise ValueError
                self._areas = {camera: FocusArea(*area) for camera, area in data.items()}
            except (TypeError, ValueError) as error:
                raise ValueError(f"Проверьте файл зон поиска {path}.") from error

    def get(self, camera: str) -> FocusArea | None:
        # Writers replace the complete snapshot. Camera threads never wait on disk I/O.
        return self._areas.get(camera)

    def set(self, camera: str, area: FocusArea | None) -> None:
        with self._lock:
            updated = self._areas.copy()
            if area is None:
                updated.pop(camera, None)
            else:
                updated[camera] = area
            if self._path:
                self._save(self._path, updated)
            self._areas = updated

    @staticmethod
    def _save(path: Path, areas: dict[str, FocusArea]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
                temporary = Path(file.name)
                json.dump({key: value.coordinates() for key, value in areas.items()}, file,
                          ensure_ascii=False, indent=2)
            temporary.replace(path)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
