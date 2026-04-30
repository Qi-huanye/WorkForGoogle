import importlib.util
import sys
from pathlib import Path
import unittest

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "detect_image_onnx.py"


def load_module():
    spec = importlib.util.spec_from_file_location("detect_image_onnx", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OnnxDetectionTest(unittest.TestCase):
    def test_preprocess_letterboxes_to_640_square(self):
        mod = load_module()
        image = np.zeros((480, 320, 3), dtype=np.uint8)

        tensor, meta = mod.preprocess_image(image, 640)

        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(meta.scale, 640 / 480)
        self.assertEqual(meta.offset_x, 107)
        self.assertEqual(meta.offset_y, 0)

    def test_postprocess_restores_original_coordinates_and_applies_nms(self):
        mod = load_module()
        meta = mod.LetterboxMeta(
            original_width=320,
            original_height=480,
            input_size=640,
            scale=640 / 480,
            offset_x=107,
            offset_y=0,
        )
        output = np.zeros((1, 5, 3), dtype=np.float32)
        output[0, :, 0] = [320, 320, 120, 160, 0.90]
        output[0, :, 1] = [322, 322, 120, 160, 0.80]
        output[0, :, 2] = [160, 160, 80, 80, 0.20]

        detections = mod.postprocess_detections(
            output,
            meta,
            conf_threshold=0.5,
            iou_threshold=0.45,
        )

        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.confidence, np.float32(0.90))
        self.assertEqual(detection.x_min, 114)
        self.assertEqual(detection.y_min, 180)
        self.assertEqual(detection.x_max, 204)
        self.assertEqual(detection.y_max, 300)


if __name__ == "__main__":
    unittest.main()
