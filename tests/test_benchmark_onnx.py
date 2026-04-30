import importlib.util
import sys
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_onnx.py"


def load_module():
    spec = importlib.util.spec_from_file_location("benchmark_onnx", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BenchmarkOnnxTest(unittest.TestCase):
    def test_summarize_timings_reports_average_and_fps(self):
        mod = load_module()
        timings = [
            mod.TimingSample(preprocess_ms=1.0, inference_ms=4.0, postprocess_ms=0.5, total_ms=5.5),
            mod.TimingSample(preprocess_ms=3.0, inference_ms=6.0, postprocess_ms=1.5, total_ms=10.5),
        ]

        summary = mod.summarize_timings(timings)

        self.assertEqual(summary["preprocess_avg_ms"], 2.0)
        self.assertEqual(summary["inference_avg_ms"], 5.0)
        self.assertEqual(summary["postprocess_avg_ms"], 1.0)
        self.assertEqual(summary["total_avg_ms"], 8.0)
        self.assertEqual(summary["total_measured_ms"], 16.0)
        self.assertEqual(summary["fps"], 125.0)


if __name__ == "__main__":
    unittest.main()
