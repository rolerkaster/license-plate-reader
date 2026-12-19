"""Reproducible smoke test for the plate detector and OCR on drawn signs."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from plate_reader.config import Settings
from plate_reader.models import DEVICES, OCR_MODELS, RecognitionModels
from plate_reader.plates import LATIN, normalize
from plate_reader.tracking import RecognitionBackend
from plate_reader.uploads import frame_readings
from scripts.make_upload_samples import example

SCENARIOS = ("clear", "low", "tilt", "night", "blur", "jpeg")
LETTERS = sorted(LATIN)


def examples(seed: int, count: int) -> Iterator[tuple[str, str, np.ndarray]]:
    rng = Random(seed)
    for index in range(count):
        regions = ("02", "52", "66", "77", "96", "99") if index % 2 else ("102", "116", "163", "174", "196", "777")
        region = rng.choice(regions)
        text = f"{rng.choice(LETTERS)}{rng.randint(1, 999):03d}{rng.choice(LETTERS)}{rng.choice(LETTERS)}{region}"
        width = rng.choice([130, 165, 190, 245, 325, 420, 575, 740, 960])
        scene = SCENARIOS[index // 2 % len(SCENARIOS)]
        image = example(text, rng.choice([cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX]))
        if scene == "tilt":
            transform = cv2.getRotationMatrix2D((480, 270), rng.choice([-16, -10, 11, 17]), 1)
            image = cv2.warpAffine(image, transform, (960, 540))
        if scene == "night":
            image = cv2.convertScaleAbs(image, alpha=.30, beta=5)
        if scene == "low":
            image = cv2.convertScaleAbs(image, alpha=.32, beta=130)
        image = cv2.resize(image, (width, round(width * 9 / 16)), interpolation=cv2.INTER_AREA)
        if scene == "blur":
            image = cv2.GaussianBlur(image, (5, 5), .85)
        if scene == "night":
            noise = np.random.default_rng(index).normal(0, 4, image.shape)
            image = np.clip(image + noise, 0, 255).astype(np.uint8)
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 40 if scene == "jpeg" else 85])[1]
        yield normalize(text), scene, cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


def benchmark(models: RecognitionBackend, seed: int, count: int, *, wide: bool = False) -> dict:
    by_scene = {key: dict.fromkeys(("correct", "wrong", "missed"), 0) for key in SCENARIOS}
    times = []
    positions = Random(seed)
    threshold = Settings(cameras=()).ocr_confidence
    for expected, scene, image in examples(seed, count):
        if wide:
            height, width = image.shape[:2]
            canvas = np.full((1520, 2688, 3), 40, np.uint8)
            x, y = positions.randint(0, 2688 - width), positions.randint(0, 1520 - height)
            canvas[y:y + height, x:x + width] = image
            image = canvas
        start = perf_counter()
        if wide:
            reads = frame_readings(image, models, threshold)
        else:
            reads = models.readings(image, (0, 0, image.shape[1], image.shape[0]))
        times.append(1000 * (perf_counter() - start))
        found = {reading.text for reading in reads}
        outcome = "correct" if found == {expected} else "wrong" if found else "missed"
        by_scene[scene][outcome] += 1
    totals = {key: sum(stats[key] for stats in by_scene.values()) for key in ("correct", "wrong", "missed")}
    return {"synthetic": True, "seed": seed, "wide": wide, "samples": count, "counts": totals, "scenarios": by_scene,
            "median_ms": round(median(times), 1), "mean_ms": round(sum(times) / count, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнить OCR на синтетических табличках без доступа к камерам.")
    parser.add_argument("--ocr", choices=OCR_MODELS, default="global")
    parser.add_argument("--device", choices=DEVICES, default="auto")
    parser.add_argument("--rectify", action="store_true")
    parser.add_argument("--wide", action="store_true", help="Проверить поиск на широких снимках 2688 × 1520")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count должен быть положительным")
    settings = Settings(cameras=())
    try:
        models = RecognitionModels.ready(args.model_dir, settings, ocr_model=args.ocr, rectify=args.rectify,
                                         device=args.device)
    except ValueError as error:
        parser.error(str(error))
    report = benchmark(models, args.seed, args.count, wide=args.wide)
    report.update(ocr=args.ocr, rectify=args.rectify, confidence=models.min_confidence,
                  device=models.device, inference_threads=settings.inference_threads, opencv=cv2.__version__)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
