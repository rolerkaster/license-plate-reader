import logging
import sys
from contextlib import redirect_stdout
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import httpx
import numpy as np
import onnxruntime as ort
from fast_alpr import ALPR, OcrResult
from fast_alpr.default_ocr import DefaultOCR

from .config import Settings
from .reading import HYBRID_CONFIDENCE, Box, PlateReading, confident_reading, read_plate
from .russian_ocr import MODEL_SHA256, MODEL_URL, RussianOCR
from .tracking import overlap

__all__ = ["DEVICES", "OCR_MODELS", "Box", "PlateReading", "RecognitionModels", "confident_reading",
           "download_model", "read_plate"]

YOLOX_RELEASE = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0"
YOLOX_SHA256 = {
    "nano": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
    "s": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
}
VEHICLE_CLASSES = [2, 5, 7]  # COCO car, bus, truck
VEHICLE_CONFIDENCE = .30
VEHICLE_RETRY_CONFIDENCE = .25
OCR_MODELS = ("global", "lddl-ru", "hybrid")
GLOBAL_OCR = "cct-xs-v2-global-model"
DEVICES = ("auto", "cpu", "cuda")
CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
log = logging.getLogger(__name__)


def inference_providers(device: str) -> list[str | tuple[str, dict[str, str]]]:
    if device not in DEVICES:
        raise ValueError(f"Неизвестное устройство распознавания {device}.")
    if device != "cpu" and CUDA in ort.get_available_providers():
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        # Keep full float precision and avoid an exhaustive cuDNN search at startup.
        return [(CUDA, {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}), CPU]
    if device == "cuda":
        raise ValueError("CUDA недоступна. Проверьте установку onnxruntime-gpu или выберите --device cpu.")
    return [CPU]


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


class GlobalOCR(DefaultOCR):
    """Evaluate the different RGB crops of one plate in a single CCT call."""

    def predict_many(self, crops: list[np.ndarray]) -> list[OcrResult]:
        rgb = [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in crops]
        predictions = self.ocr_model.run(rgb, return_confidence=True)
        return [OcrResult(p.plate, p.char_probs.tolist() if p.char_probs is not None else 0.0)
                for p in predictions]


class RecognitionModels:
    @classmethod
    def ready(cls, model_dir: Path, settings: Settings, *, ocr_model: str, rectify: bool,
              device: str) -> "RecognitionModels":
        """Initialize GPU kernels before the first vehicle reaches the camera."""
        # Native fallback diagnostics sometimes go to stdout. Keep JSON reports parseable.
        with redirect_stdout(sys.stderr):
            models = cls(model_dir, settings, ocr_model=ocr_model, rectify=rectify, device=device)
            if models.device == "cuda":
                try:
                    models.warm_up()
                except Exception as error:
                    if device == "cuda":
                        raise ValueError("Не удалось выполнить проверку моделей на CUDA.") from error
                    log.warning("Проверка CUDA завершилась ошибкой (%s). Переключение на CPU.",
                                type(error).__name__)
                    models = cls(model_dir, settings, ocr_model=ocr_model, rectify=rectify, device="cpu")
            return models

    def __init__(self, model_dir: Path, settings: Settings, *,
                 ocr_model: str = "global", rectify: bool = False, device: str = "auto"):
        providers = inference_providers(device)
        cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.inference_threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        model_path = model_dir / f"yolox_{settings.vehicle_model}.onnx"
        download_model(model_path, f"{YOLOX_RELEASE}/{model_path.name}", YOLOX_SHA256[settings.vehicle_model])
        self.vehicle_detector = ort.InferenceSession(str(model_path), options, providers=providers)
        self.device = "cuda" if CUDA in self.vehicle_detector.get_providers() else "cpu"
        if self.device == "cpu" and providers != [CPU]:
            if device == "cuda":
                raise ValueError("Не удалось запустить CUDA. Проверьте драйвер NVIDIA и библиотеки CUDA и cuDNN.")
            log.warning("Не удалось запустить CUDA, распознавание продолжится на CPU")
            providers = [CPU]
        vehicle_input = self.vehicle_detector.get_inputs()[0]
        self.vehicle_input = vehicle_input.name
        self.side = vehicle_input.shape[-1]
        ocr = None
        if ocr_model in ("lddl-ru", "hybrid"):
            path = model_dir / "ocr_plates.onnx"
            download_model(path, MODEL_URL, MODEL_SHA256)
            ocr = RussianOCR(path, options, providers)
        elif ocr_model != "global":
            raise ValueError(f"Неизвестная модель OCR {ocr_model}.")
        self.fast_ocr = (GlobalOCR(hub_ocr_model=GLOBAL_OCR, providers=providers, sess_options=options)
                         if ocr_model == "hybrid" else None)
        self.rectify = rectify
        self.plate_model = ALPR(
            ocr=ocr,
            detector_model="yolo-v9-t-384-license-plate-end2end",
            ocr_model=GLOBAL_OCR,
            detector_providers=providers,
            ocr_providers=providers,
            detector_sess_options=options,
            ocr_sess_options=options,
        )
        self.min_confidence = max(settings.ocr_confidence, HYBRID_CONFIDENCE if self.fast_ocr else 0)
        self.grid = np.concatenate([
            np.stack(np.meshgrid(np.arange(self.side // stride), np.arange(self.side // stride)), axis=-1)
            .reshape(-1, 2) for stride in (8, 16, 32)
        ])
        self.strides = np.repeat((8, 16, 32), [(self.side // s) ** 2 for s in (8, 16, 32)])[:, None]

    def warm_up(self) -> None:
        # No camera input, passage tracking or persistence during this check.
        frame = np.zeros((234, 416, 3), dtype=np.uint8)
        self.vehicles(frame)
        self.plate_model.detector.predict(frame)
        crop = frame[:48, :200]
        self.plate_model.ocr.predict(crop)
        if self.fast_ocr:
            self.fast_ocr.predict_many([crop] * 3)

    def vehicles(self, frame: np.ndarray) -> list[Box]:
        height, width = frame.shape[:2]
        scale = self.side / max(height, width)
        resized = cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))))
        candidates = self._vehicle_candidates(resized, width, height, scale)
        strong = [box for box, score in candidates if score >= VEHICLE_CONFIDENCE]
        if strong or not candidates:
            return strong

        # A close-up can lose most of the car outline beyond the frame.
        # Only retry a near miss that covers at least half of the scene.
        initial, _ = candidates[0]
        left, top, right, bottom = initial
        if (right - left) * (bottom - top) < .5 * width * height:
            return []
        mirrored = self._vehicle_candidates(cv2.flip(resized, 1), width, height, scale)
        for (x1, y1, x2, y2), score in mirrored:
            other = (width - x2, y1, width - x1, y2)
            if score >= VEHICLE_CONFIDENCE and overlap(initial, other) >= .6:
                # Retain the extent of both detections for the plate search.
                return [(min(left, other[0]), min(top, y1), max(right, other[2]), max(bottom, y2))]
        return []

    def _vehicle_candidates(self, resized: np.ndarray, width: int, height: int,
                            scale: float) -> list[tuple[Box, float]]:
        padded = np.full((self.side, self.side, 3), 114, dtype=np.uint8)
        padded[:resized.shape[0], :resized.shape[1]] = resized
        image = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        output = self.vehicle_detector.run(None, {self.vehicle_input: image})[0][0]
        scores = output[:, 4] * output[:, 5:][:, VEHICLE_CLASSES].max(axis=1)
        valid = (scores >= VEHICLE_RETRY_CONFIDENCE) & np.isin(output[:, 5:].argmax(axis=1), VEHICLE_CLASSES)
        if not valid.any():
            return []
        centers = (output[valid, :2] + self.grid[valid]) * self.strides[valid]
        sizes = np.exp(output[valid, 2:4]) * self.strides[valid]
        boxes = np.column_stack((centers - sizes / 2, sizes)) / scale
        scores = scores[valid]
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), VEHICLE_RETRY_CONFIDENCE, 0.45)
        result = []
        for index in np.asarray(indices).reshape(-1):
            x, y, w, h = boxes[index]
            box = (max(0, int(x)), max(0, int(y)), min(width, int(x + w)), min(height, int(y + h)))
            if box[2] - box[0] >= 12 and box[3] - box[1] >= 12:
                result.append((box, float(scores[index])))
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
                                 rectify=self.rectify, fast_ocr=self.fast_ocr)
            if reading:
                readings.append(reading)
        return readings
