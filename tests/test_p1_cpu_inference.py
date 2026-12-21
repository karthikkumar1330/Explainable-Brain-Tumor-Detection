import inspect
import unittest
import numpy as np
import torch

import api.infrastructure.routes as api_routes
from classification.infrastructure.models import EfficientNetB0Model, PyTorchModelAdapter


class TestP1CpuInferenceOptimization(unittest.TestCase):
    """Regression tests for P1 CPU FP32 inference optimization."""

    def test_cpu_classifier_matches_exact_fp32_and_avoids_cpu_bfloat16(self):
        src_models = inspect.getsource(PyTorchModelAdapter.predict)
        self.assertNotIn("torch.bfloat16", src_models)
        self.assertIn('device_type == "cuda"', src_models)

        model = EfficientNetB0Model(pretrained=False, num_classes=4)
        model.eval()
        adapter = PyTorchModelAdapter(model=model, device=torch.device("cpu"))
        x = torch.randn(3, 224, 224)

        idx, conf, probs = adapter.predict(x)
        with torch.inference_mode():
            logits = model(x.unsqueeze(0))
            expected_probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

        self.assertEqual(idx, int(np.argmax(expected_probs)))
        self.assertAlmostEqual(conf, float(np.max(expected_probs)), places=5)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

    def test_segmentation_avoids_cpu_bfloat16_autocast(self):
        src_seg = inspect.getsource(api_routes.run_segmentation)
        src_pipe = inspect.getsource(api_routes._run_single_report_pipeline)
        self.assertNotIn("torch.bfloat16", src_seg)
        self.assertNotIn("torch.bfloat16", src_pipe)
        self.assertIn('device_type == "cuda"', src_seg)
        self.assertIn('device_type == "cuda"', src_pipe)


if __name__ == "__main__":
    unittest.main()
