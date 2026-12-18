import unittest

import cv2
import numpy as np

from plate_reader.preview import Preview


def decode(jpeg: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


class PreviewTest(unittest.TestCase):
    def test_default_preview_preserves_full_hd_detail_and_aspect_ratio(self):
        frame = np.zeros((1520, 2688, 3), np.uint8)
        cv2.putText(frame, "A123BC196", (1200, 1020), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,) * 3, 2)
        image = decode(Preview(frame).jpeg())
        self.assertEqual(image.shape, (1080, 1910, 3))
        self.assertGreater(image[710:730, 850:960].max(), 220)

    def test_video_uses_native_size_or_economy_without_drawing_on_the_source(self):
        frame = np.full((1200, 2200, 3), 85, np.uint8)
        preview = Preview(frame, (((110, 150, 450, 480), "А123ВС77"),))
        annotated = decode(preview.jpeg("source"))
        self.assertGreater(annotated[150, 240, 1], 140)
        original = decode(preview.jpeg("source", overlay=False))
        self.assertEqual(original.shape, (1200, 2200, 3))
        self.assertEqual(original.max(), 85)
        self.assertEqual(decode(preview.jpeg("economy")).shape, (524, 960, 3))
        self.assertEqual(frame.max(), 85)

    def test_smaller_source_is_not_artificially_upscaled(self):
        small = np.zeros((300, 400, 3), np.uint8)
        for quality in ("source", "hd", "economy"):
            self.assertEqual(decode(Preview(small).jpeg(quality)).shape, small.shape)
