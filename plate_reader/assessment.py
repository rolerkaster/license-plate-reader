import csv
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from .config import Camera, Settings
from .plates import supported_plate
from .tracking import PassageReader, Recognition, RecognitionBackend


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
           models: RecognitionBackend, settings: Settings) -> dict:
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    reader = PassageReader(camera, models, settings)
    reads: list[Recognition] = []
    image_times: list[float] = []
    processed = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Не удалось открыть видео {video}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise OSError(f"Не удалось определить частоту кадров видео {video}.")
        next_frame, previous_time, index = 0.0, -1.0, 0
        while capture.grab():
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if isfinite(position) and position > previous_time:
                offset = position
            else:
                offset = max(index / fps, previous_time + 1 / fps)
            previous_time = offset
            index += 1
            if offset + 1e-6 < next_frame:
                continue
            next_frame = max(next_frame + 1 / settings.analysis_fps, offset + 1 / fps)
            ok, frame = capture.retrieve()
            if not ok:
                continue
            started = perf_counter()
            reader.process(frame, offset, offset, partial(float, offset), reads.append)
            image_times.append(perf_counter() - started)
            processed += 1
    finally:
        capture.release()
    if not processed:
        raise OSError(f"В видео {video} не удалось прочитать кадры.")
    return {"video": str(video), "camera": camera.id, "lighting": lighting,
            "labelled_passages": len(expected),
            "recognition_settings": {
                "analysis_fps": settings.analysis_fps,
                "inference_threads": settings.inference_threads,
                "ocr_confidence": settings.ocr_confidence,
                "confirmation_frames": settings.confirmation_frames,
                "occlusion_seconds": settings.occlusion_seconds,
            },
            "processed_frames": processed, "median_processing_ms": round(1000 * median(image_times), 1),
            **score_passages(expected, reads)}
