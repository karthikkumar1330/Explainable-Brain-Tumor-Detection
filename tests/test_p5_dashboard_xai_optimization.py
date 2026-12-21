import inspect
import os
import tempfile
import unittest
import numpy as np
import torch

import api.infrastructure.routes as api_routes
from classification.infrastructure.models import EfficientNetB0Model
from dashboard.infrastructure.web_server import create_app
from explainable_ai.infrastructure.services import PyTorchXAIEngine


class TestP5DashboardAndXaiOptimization(unittest.TestCase):
    """Regression tests for P5 XAI deduplication, EigenCAM forward-only, and Flask template caching."""

    def test_eigencam_skips_backward_and_preserves_heatmap(self):
        model = EfficientNetB0Model(pretrained=False, num_classes=4)
        model.eval()
        engine = PyTorchXAIEngine(
            model=model,
            target_layer=model.backbone.features[8],
            device=torch.device("cpu"),
        )
        x = torch.randn(3, 224, 224)

        # Verify EigenCAM does not require gradients on input/weights
        heatmap = engine.generate_explanation(x, target_class=0, method="eigencam")
        self.assertEqual(heatmap.shape, (7, 7))
        self.assertGreaterEqual(float(np.min(heatmap)), 0.0)
        self.assertLessEqual(float(np.max(heatmap)), 1.0 + 1e-6)
        self.assertIsNone(engine.gradients)

        # Verify Grad-CAM still computes gradients properly
        heatmap_gc = engine.generate_explanation(x, target_class=0, method="gradcam")
        self.assertEqual(heatmap_gc.shape, (7, 7))
        self.assertIsNotNone(engine.gradients)

    def test_run_xai_no_longer_calls_generate_explanation_twice(self):
        src = inspect.getsource(api_routes._run_single_report_pipeline)
        self.assertNotIn("heatmap_raw = xai_engine.generate_explanation(", src)

    def test_flask_dashboard_routes_use_cached_render_template(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db_path = os.path.join(tmpdir, "p5_flask.db")
            app = create_app(db_path=db_path)
            app.config["TESTING"] = True
            client = app.test_client()
            res = client.get("/")
            self.assertEqual(res.status_code, 200)

        import dashboard.infrastructure.web_server as ws
        src = inspect.getsource(ws.create_app)
        self.assertIn('render_template("dashboard_doctor.html")', src)
        self.assertIn('render_template("dashboard_admin.html")', src)
        self.assertIn('render_template("dashboard_patient.html")', src)
        self.assertIn('render_template("index.html")', src)

    def test_doctor_dashboard_skips_403_telemetry_and_admin_checks_visibility(self):
        with open(os.path.join("dashboard", "presentation", "templates", "dashboard_doctor.html"), "r", encoding="utf-8") as f:
            doc_html = f.read()
        self.assertNotIn('fetchWithAuth("/api/health-telemetry")', doc_html)

        with open(os.path.join("dashboard", "presentation", "templates", "dashboard_admin.html"), "r", encoding="utf-8") as f:
            adm_html = f.read()
        self.assertIn("if (!document.hidden) fetchMonitoringData()", adm_html)


if __name__ == "__main__":
    unittest.main()
