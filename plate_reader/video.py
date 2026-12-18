from collections.abc import Generator
from math import isfinite
from pathlib import Path

import cv2
import numpy as np


def video_frames(video: Path, analysis_fps: float) -> Generator[tuple[float, np.ndarray], None, None]:
    """Sample local video by media time, independently of inference speed."""
    for offset, frame, _ in playback_frames(video, analysis_fps):
        yield offset, frame


def playback_frames(video: Path, analysis_fps: float, preview_fps: int = 0
                    ) -> Generator[tuple[float, np.ndarray, bool], None, None]:
    """Decode the union of preview and analysis samples on independent media clocks."""
    if not video.is_file():
        raise FileNotFoundError(f"Видеофайл не найден — {video}")
    decoded = False
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise OSError(f"Не удалось открыть видео {video}.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise OSError(f"Не удалось определить частоту кадров видео {video}.")
        next_frame, previous_time, index = 0.0, -1.0, 0
        next_preview = 0.0
        while capture.grab():
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if isfinite(position) and position > previous_time:
                offset = position
            else:
                offset = max(index / fps, previous_time + 1 / fps)
            previous_time = offset
            index += 1
            analyze = offset + 1e-6 >= next_frame
            preview = preview_fps and offset + 1e-6 >= next_preview
            if not analyze and not preview:
                continue
            if analyze:
                next_frame = max(next_frame + 1 / analysis_fps, offset + 1 / fps)
            if preview:
                next_preview = max(next_preview + 1 / preview_fps, offset + 1 / fps)
            ok, frame = capture.retrieve()
            if not ok:
                continue
            decoded = True
            yield offset, frame, analyze
    finally:
        capture.release()
    if not decoded:
        raise OSError(f"В видео {video} не удалось прочитать кадры.")
