from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fast_alpr import ALPR

from .config import Settings
from .plates import supported_plate

Box = tuple[int, int, int, int]
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck


@dataclass(frozen=True)
class PlateReading:
    text: str
    box: Box
    score: float


def download_vehicle_model(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            with httpx.stream("GET", YOLOX_URL, follow_redirects=True,
                              timeout=httpx.Timeout(30, connect=10)) as response:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    file.write(chunk)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class RecognitionModels:
    def __init__(self, model_dir: Path, settings: Settings):
        cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.inference_threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]
        model_path = model_dir / "yolox_nano.onnx"
        download_vehicle_model(model_path)
        self.vehicle_detector = ort.InferenceSession(str(model_path), options, providers=providers)
        self.vehicle_input = self.vehicle_detector.get_inputs()[0].name
        self.plate_model = ALPR(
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
        for result in self.plate_model.predict(crop):
            ocr = result.ocr
            if ocr is None or not (plate := supported_plate(ocr.text)):
                continue
            confidence = ocr.confidence
            if isinstance(confidence, list):
                confidence = min(confidence[:len(plate)], default=0) if len(confidence) >= len(plate) else 0
            if confidence < self.min_confidence:
                continue
            box = result.detection.bounding_box
            start_x, start_y = max(left, left + box.x1), max(top, top + box.y1)
            end_x, end_y = min(width, left + box.x2), min(height, top + box.y2)
            plate_width, plate_height = end_x - start_x, end_y - start_y
            if plate_width >= 24 and plate_height >= 6 and plate_width / plate_height >= 2.1:
                readings.append(PlateReading(plate, (start_x, start_y, end_x, end_y), confidence))
        return readings
