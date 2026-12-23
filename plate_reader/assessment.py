import csv
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from .config import Camera, Settings
from .focus import CameraFocus
from .plates import supported_plate
from .tracking import PassageReader, Recognition, RecognitionBackend
from .video import video_frames


@dataclass(frozen=True)
class ExpectedPassage:
    start: float
    end: float
    plate: str

    def contains(self, timestamp: float) -> bool:
        return self.start <= timestamp <= self.end


@dataclass(frozen=True)
class PassageMatch:
    result: str
    read: Recognition
    needs_video_review: bool = False


def load_labels(path: Path) -> list[ExpectedPassage]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"start_s", "end_s", "plate"}.issubset(rows.fieldnames or []):
            raise ValueError("В CSV нужны колонки start_s,end_s,plate.")
        expected = []
        for line, row in enumerate(rows, start=2):
            try:
                start, end = float(row["start_s"]), float(row["end_s"])
                plate = supported_plate(row["plate"])
                if not plate or not (isfinite(start) and isfinite(end) and 0 <= start < end):
                    raise ValueError
            except (TypeError, AttributeError, ValueError):
                raise ValueError(f"Некорректный проезд в строке {line} разметки.") from None
            expected.append(ExpectedPassage(start, end, plate))
        return sorted(expected, key=lambda passage: passage.end)


def score_passages(expected: list[ExpectedPassage], reads: list[Recognition]) -> dict:
    counts = dict.fromkeys(("correct", "wrong", "missed", "duplicates", "unlabelled"), 0)
    matched_reads: set[int] = set()
    results: dict[int, PassageMatch] = {}
    for passage_index, passage in enumerate(expected):
        for index, read in enumerate(reads):
            if index not in matched_reads and read.plate == passage.plate and passage.contains(read.read_at):
                matched_reads.add(index)
                results[passage_index] = PassageMatch("correct", read)
                counts["correct"] += 1
                break

    additional_reads = []
    for index, read in enumerate(reads):
        if index in matched_reads:
            continue
        visible = [i for i, passage in enumerate(expected) if passage.contains(read.read_at)]
        needs_review = len(visible) > 1
        if any(results[i].result == "correct" and expected[i].plate == read.plate
               for i in visible if i in results):
            kind = "duplicates"
        else:
            candidates = [i for i in visible if i not in results]
            if candidates:
                closest = min(candidates, key=lambda i: abs(read.read_at - (expected[i].start + expected[i].end) / 2))
                results[closest] = PassageMatch("wrong", read, needs_video_review=needs_review)
                counts["wrong"] += 1
                continue
            kind = "unlabelled"
        counts[kind] += 1
        additional_reads.append({"result": kind, "read_s": round(read.read_at, 3), "plate": read.plate,
                                 "needs_video_review": needs_review})

    counts["missed"] = len(expected) - len(results)
    passages = []
    for index, item in enumerate(expected):
        match = results.get(index)
        passages.append({"start_s": item.start, "end_s": item.end, "plate": item.plate,
                         "result": match.result if match else "missed", "read_plate": match.read.plate if match else None,
                         "read_s": round(match.read.read_at, 3) if match else None,
                         "needs_video_review": match.needs_video_review if match else False})
    return {"counts": counts, "passages": passages, "additional_reads": additional_reads}


def assess(video: Path, expected: list[ExpectedPassage], camera: Camera, lighting: str,
           models: RecognitionBackend, settings: Settings, *, focus: CameraFocus | None = None) -> dict:
    reader = PassageReader(camera, models, settings, focus=focus)
    area = focus.get(camera.id) if focus else None
    reads: list[Recognition] = []
    image_times: list[float] = []
    processed = 0
    for offset, frame in video_frames(video, settings.analysis_fps):
        started = perf_counter()
        reader.process(frame, offset, offset, partial(float, offset), reads.append, connection=1)
        image_times.append(perf_counter() - started)
        processed += 1
    return {"video": str(video), "camera": camera.id, "lighting": lighting,
            "labelled_passages": len(expected),
            "recognition_settings": {
                **({"focus_area": area.coordinates()} if area else {}),
                "analysis_fps": settings.analysis_fps,
                "inference_threads": settings.inference_threads,
                "ocr_confidence": settings.ocr_confidence,
                "confirmation_frames": settings.confirmation_frames,
                "occlusion_seconds": settings.occlusion_seconds,
            },
            "processed_frames": processed, "median_processing_ms": round(1000 * median(image_times), 1),
            **score_passages(expected, reads)}
