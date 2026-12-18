from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fast_alpr import ALPR, BaseOCR, OcrResult

from .config import Settings
from .perspective import rectify_plate
from .plates import supported_plate
from .russian_ocr import MODEL_SHA256, MODEL_URL, RussianOCR

Box = tuple[int, int, int, int]
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck


@dataclass(frozen=True)
class PlateReading:
    text: str
    box: Box
    score: float


def tilted_single_line(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    if width < 1.25 * height:
        return False

    # A tilted plate occupies a taller axis-aligned box. Estimate the vertical
    # rise from long edges before applying the same single-line aspect ratio.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return False
    x1, y1, x2, y2 = lines.reshape(-1, 4).T
    dx, dy = x2 - x1, y2 - y1
    long_edges = (abs(dx) > 0.35 * width) & (abs(dy) < abs(dx))
    if not long_edges.any():
        return False
    slope = np.median(dy[long_edges] / dx[long_edges])
    corrected_height = height - width * abs(slope)
    return 0.12 * width <= corrected_height <= width / 2.1


def confident_reading(result: OcrResult | None, box: Box, threshold: float) -> PlateReading | None:
    if result is None or not (plate := supported_plate(result.text)):
        return None
    score = result.confidence
    if isinstance(score, list):
        if len(score) < len(plate):
            return None
        score = min(score[:len(plate)])
    return PlateReading(plate, box, score) if score >= threshold else None


def read_plate(frame: np.ndarray, box: Box, ocr: BaseOCR, min_confidence: float,
               *, rectify: bool = False) -> PlateReading | None:
    left, top, right, bottom = box
    height, width = bottom - top, right - left
    if width < 24 or height < 6:
        return None
    reading = read_original(frame, box, ocr, min_confidence)
    if reading or not rectify:
        return reading

    aligned = rectify_plate(frame[top:bottom, left:right])
    if aligned is None:
        return None
    first = confident_reading(ocr.predict(aligned[4:-4, 4:-4]), box, min_confidence)
    if not first:
        return None
    check = confident_reading(ocr.predict(aligned), box, min_confidence)
    return first if check and first.text == check.text else None


def read_original(frame: np.ndarray, box: Box, ocr: BaseOCR, min_confidence: float) -> PlateReading | None:
    left, top, right, bottom = box
    height, width = bottom - top, right - left
    image = frame[top:bottom, left:right]
    tilted = width < 2.1 * height
    if tilted and not tilted_single_line(image):
        return None

    raw = ocr.predict(image)
    original = confident_reading(raw, box, min_confidence)
    if original and not tilted:
        return original
    if tilted and original is None:
        return None

    # A tight crop can lose the last region digit. Check the full text with
    # more vertical context, keeping the detector's original box for tracking.
    margin = round(height * 0.15)
    expanded = frame[max(0, top - margin):bottom + margin, left:right]
    if expanded.shape == image.shape:
        return None
    retry = confident_reading(ocr.predict(expanded), box, min_confidence)
    if retry is None:
        return None
    if original:
        return original if retry.text == original.text else None
    if raw and supported_plate(raw.text) == retry.text:
        return retry

    # A changed reading needs independent confirmation on a second crop.
    dx, dy = round(width * 0.02), round(height * 0.08)
    wider = frame[max(0, top - dy):bottom + dy, max(0, left - dx):right + dx]
    if wider.shape in (expanded.shape, image.shape):
        return None
    check = confident_reading(ocr.predict(wider), box, min_confidence)
    return retry if check and check.text == retry.text else None


def download_model(path: Path, url: str, sha256: str | None = None) -> None:
    def verify(file_path: Path) -> None:
        if sha256:
            with file_path.open("rb") as source:
                if file_digest(source, "sha256").hexdigest() != sha256:
                    raise ValueError(f"Контрольная сумма модели {path.name} не совпадает.")

    if path.exists():
        verify(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            with httpx.stream("GET", url, follow_redirects=True,
                              timeout=httpx.Timeout(30, connect=10)) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    file.write(chunk)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        verify(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RecognitionModels:
    def __init__(self, model_dir: Path, settings: Settings, *,
                 ocr_model: str = "global", rectify: bool = False):
        cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.inference_threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        model_path = model_dir / "yolox_nano.onnx"
        download_model(model_path, YOLOX_URL)
        self.vehicle_detector = ort.InferenceSession(str(model_path), options, providers=providers)
        self.vehicle_input = self.vehicle_detector.get_inputs()[0].name
        ocr = None
        if ocr_model == "lddl-ru":
            path = model_dir / "ocr_plates.onnx"
            download_model(path, MODEL_URL, MODEL_SHA256)
            ocr = RussianOCR(path, options)
        elif ocr_model != "global":
            raise ValueError(f"Неизвестная модель OCR {ocr_model}.")
        self.rectify = rectify
        self.plate_model = ALPR(
            ocr=ocr,
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model="cct-xs-v2-global-model",
            detector_providers=providers,
            ocr_providers=providers,
            detector_sess_options=options,
            ocr_sess_options=options,
        )
        self.min_confidence = settings.ocr_confidence
        self.grid = np.concatenate([
            np.stack(np.meshgrid(np.arange(416 // stride), np.arange(416 // stride)), axis=-1)
            .reshape(-1, 2) for stride in (8, 16, 32)
        ])
        self.strides = np.repeat((8, 16, 32), [(416 // s) ** 2 for s in (8, 16, 32)])[:, None]

    def vehicles(self, frame: np.ndarray) -> list[Box]:
        height, width = frame.shape[:2]
        scale = 416 / max(height, width)
        resized = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        padded = np.full((416, 416, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        image = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        output = self.vehicle_detector.run(None, {self.vehicle_input: image})[0][0]
        scores = output[:, 4] * output[:, 5:][:, VEHICLE_CLASSES].max(axis=1)
        valid = (scores >= 0.30) & np.isin(output[:, 5:].argmax(axis=1), VEHICLE_CLASSES)
        if not valid.any():
            return []
        centers = (output[valid, :2] + self.grid[valid]) * self.strides[valid]
        sizes = np.exp(output[valid, 2:4]) * self.strides[valid]
        boxes = np.column_stack((centers - sizes / 2, sizes)) / scale
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores[valid].tolist(), 0.30, 0.45)
        result = []
        for index in np.asarray(indices).reshape(-1):
            x, y, w, h = boxes[index]
            box = (max(0, int(x)), max(0, int(y)), min(width, int(x + w)), min(height, int(y + h)))
            if box[2] - box[0] >= 12 and box[3] - box[1] >= 12:
                result.append(box)
        return result

    def readings(self, frame: np.ndarray, vehicle: Box) -> list[PlateReading]:
        x1, y1, x2, y2 = vehicle
        margin = max(3, round((x2 - x1) * 0.08))
        height, width = frame.shape[:2]
        left, top = max(0, x1 - margin), max(0, y1 - margin)
        crop = frame[top:min(height, y2 + margin), left:min(width, x2 + margin)]
        readings = []
        for detection in self.plate_model.detector.predict(crop):
            box = detection.bounding_box
            bounds = (left + max(0, box.x1), top + max(0, box.y1),
                      left + min(crop.shape[1], box.x2), top + min(crop.shape[0], box.y2))
            reading = read_plate(frame, bounds, self.plate_model.ocr, self.min_confidence,
                                 rectify=self.rectify)
            if reading:
                readings.append(reading)
        return readings
