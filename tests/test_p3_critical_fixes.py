import os
import sqlite3
import tempfile
import unittest

import api.infrastructure.routes as api_routes
from classification.domain.entities import PredictionResult


class TestP3CriticalFixes(unittest.TestCase):
    """Regression tests for P3 critical functional and data-integrity fixes."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = os.path.join(self.tmpdir.name, "p3_fixes_test.db")
        os.environ["DB_PATH"] = self.db_path
        api_routes.DEFAULT_DB_PATH = self.db_path

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_p3_1_prediction_result_imported_in_routes(self):
        """Ensure PredictionResult is bound in api.infrastructure.routes for ensemble_mode=True."""
        self.assertIs(getattr(api_routes, "PredictionResult", None), PredictionResult)

    def test_p3_2_pixel_spacing_mm_not_latency(self):
        """Ensure mri_scans.pixel_spacing_mm stores actual pixel spacing instead of segmentation_latency_sec."""
        from clinical_reporting.domain.entities import ClinicalReport, PatientInfo, ProcessingSummary
        from persistence.infrastructure.repository import SQLitePersistenceRepository

        repo = SQLitePersistenceRepository(db_path=self.db_path)
        repo.initialize_db()

        report = ClinicalReport(
            patient_info=PatientInfo(
                patient_id="pat-p3-2",
                name="Test Patient",
                age=40,
                gender="Female",
                scan_date="2026-12-01",
                ref_physician="Dr. Test",
                pixel_spacing_mm=0.45,
            ),
            processing_summary=ProcessingSummary(
                device="cpu",
                execution_time_sec=1.5,
                classification_model_path="cls.pth",
                segmentation_model_path="seg.pth",
                classification_latency_sec=0.2,
                segmentation_latency_sec=9.876,
                explainability_latency_sec=0.3,
            ),
            classification=PredictionResult(
                label=0,
                class_name="Glioma",
                confidence_score=0.9,
                probabilities={"Glioma": 0.9, "Meningioma": 0.05, "Pituitary": 0.03, "No Tumor": 0.02},
            ),
            segmentation_metrics=None,
            severity_assessment=None,
            original_image_path="scan.png",
            heatmap_image_path=None,
            overlay_image_path=None,
            segmentation_mask_path=None,
        )

        repo.save_report(report, output_dir=self.tmpdir.name)

        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT pixel_spacing_mm FROM mri_scans WHERE patient_id = 'pat-p3-2';").fetchone()
            self.assertIsNotNone(row)
            self.assertAlmostEqual(row[0], 0.45, places=4)
            self.assertNotAlmostEqual(row[0], 9.876, places=2)
        finally:
            conn.close()

    def test_p3_2b_unknown_pixel_spacing_uses_sentinel_not_assumed_one(self):
        """Ensure unknown pixel_spacing_mm (None) does not silently persist 1.0 mm/px."""
        from clinical_reporting.domain.entities import ClinicalReport, PatientInfo, ProcessingSummary
        from persistence.infrastructure.repository import SQLitePersistenceRepository

        repo = SQLitePersistenceRepository(db_path=self.db_path)
        repo.initialize_db()

        report = ClinicalReport(
            patient_info=PatientInfo(
                patient_id="pat-p3-2b",
                name="Unknown Spacing Patient",
                age=38,
                gender="Male",
                scan_date="2026-12-01",
                ref_physician="Dr. Test",
                pixel_spacing_mm=None,
            ),
            processing_summary=ProcessingSummary(
                device="cpu",
                execution_time_sec=1.0,
                classification_model_path="cls.pth",
                segmentation_model_path="seg.pth",
                classification_latency_sec=0.1,
                segmentation_latency_sec=0.5,
                explainability_latency_sec=0.2,
            ),
            classification=PredictionResult(
                label=3,
                class_name="No Tumor",
                confidence_score=0.98,
                probabilities={"Glioma": 0.01, "Meningioma": 0.0, "Pituitary": 0.01, "No Tumor": 0.98},
            ),
            segmentation_metrics=None,
            severity_assessment=None,
            original_image_path="scan.png",
            heatmap_image_path=None,
            overlay_image_path=None,
            segmentation_mask_path=None,
        )
        repo.save_report(report, output_dir=self.tmpdir.name)

        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT pixel_spacing_mm FROM mri_scans WHERE patient_id = 'pat-p3-2b';").fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], 0.0)
        finally:
            conn.close()

    def test_p3_3_pdf_regeneration_preserves_severity_and_xai(self):
        """Ensure _regenerate_pdf_internal preserves severity_assessment and XAI metadata from report JSON."""
        from unittest.mock import patch
        from clinical_reporting.domain.entities import ClinicalReport, PatientInfo, ProcessingSummary
        from clinical_reporting.infrastructure.generator import MarkdownJSONReportGenerator
        from clinical_reporting.application.services import ReportService
        from persistence.infrastructure.repository import SQLitePersistenceRepository
        from severity_assessment.domain.entities import SeverityAssessment, SeverityCategory

        repo = SQLitePersistenceRepository(db_path=self.db_path)
        repo.initialize_db()

        report = ClinicalReport(
            patient_info=PatientInfo(
                patient_id="pat-p3-3",
                name="Test P3-3",
                age=50,
                gender="Male",
                scan_date="2026-12-01",
                ref_physician="Dr. House",
                pixel_spacing_mm=0.5,
            ),
            processing_summary=ProcessingSummary(
                device="cpu",
                execution_time_sec=1.0,
                classification_model_path="cls.pth",
                segmentation_model_path="seg.pth",
                classification_latency_sec=0.1,
                segmentation_latency_sec=0.2,
                explainability_latency_sec=0.1,
            ),
            classification=PredictionResult(
                label=0,
                class_name="Glioma",
                confidence_score=0.95,
                probabilities={"Glioma": 0.95, "Meningioma": 0.02, "Pituitary": 0.02, "No Tumor": 0.01},
            ),
            segmentation_metrics=None,
            severity_assessment=SeverityAssessment(
                category=SeverityCategory.HIGH,
                rule_description="High-grade tumor indicators present.",
                educational_disclaimer="AI decision support only.",
            ),
            original_image_path="scan.png",
            heatmap_image_path=None,
            overlay_image_path=None,
            segmentation_mask_path=None,
            xai_method="gradcam_plus_plus",
            xai_explanation_text="Focal attention overlaps core tumor mass.",
            xai_overlap_percentage=78.5,
            quality_warnings=["Slight motion blur"],
        )

        # Generate real JSON using MarkdownJSONReportGenerator
        gen = MarkdownJSONReportGenerator()
        gen.generate(report, self.tmpdir.name)
        report_id = repo.save_report(report, output_dir=self.tmpdir.name)

        captured = {}

        def fake_generate_pdf(self_pdf, rebuilt_report, out_path):
            captured["report"] = rebuilt_report

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            svc = ReportService(db_path=self.db_path)
            with patch("clinical_reporting.infrastructure.pdf_generator.ReportLabPDFGenerator.generate_pdf", new=fake_generate_pdf):
                svc._regenerate_pdf_internal(conn, report_id, 1)
        finally:
            conn.close()

        rebuilt = captured.get("report")
        self.assertIsNotNone(rebuilt)
        self.assertIsNotNone(rebuilt.severity_assessment)
        self.assertEqual(rebuilt.severity_assessment.category, SeverityCategory.HIGH)
        self.assertEqual(rebuilt.severity_assessment.rule_description, "High-grade tumor indicators present.")
        self.assertEqual(rebuilt.xai_method, "gradcam_plus_plus")
        self.assertEqual(rebuilt.xai_explanation_text, "Focal attention overlaps core tumor mass.")
        self.assertAlmostEqual(rebuilt.xai_overlap_percentage, 78.5)
        self.assertEqual(rebuilt.quality_warnings, ["Slight motion blur"])

    def test_p3_4_quality_flags_date_filter_not_ambiguous(self):
        """Ensure /api/quality-flags with start_date/end_date qualifies f.created_at without SQL ambiguity."""
        from dashboard.infrastructure.web_server import create_app
        from persistence.infrastructure.repository import SQLitePersistenceRepository
        from security.domain.entities import Role, User
        from security.infrastructure.jwt_service import JWTService
        from security.infrastructure.password import PasswordHasher
        from security.infrastructure.repository import SQLiteUserRepository

        SQLitePersistenceRepository(db_path=self.db_path).initialize_db()
        user_repo = SQLiteUserRepository(db_path=self.db_path)
        user_repo.initialize_security_tables()
        admin = user_repo.get_by_email("admin@aurascan.ai")
        if not admin:
            admin = User(
                id=None, uuid="adm-p3-4", email="adm_p3_4@test.com",
                password_hash=PasswordHasher.hash_password("AuraScan@2026"),
                full_name="Admin", role=Role.ADMIN, is_verified=True, is_active=True,
            )
            user_repo.create_user(admin)
        tok = JWTService().create_access_token(
            user_uuid=admin.uuid, user_id=admin.id, email=admin.email, role=admin.role,
        )

        app = create_app(db_path=self.db_path)
        app.config["TESTING"] = True
        client = app.test_client()
        client.set_cookie("access_token", tok)
        res = client.get("/api/quality-flags?start_date=2026-01-01&end_date=2026-12-31&status=OPEN")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json(), [])

    def test_p3_5_invalid_role_raises_and_returns_400(self):
        """Ensure Role.from_string raises ValueError on invalid roles and admin endpoints return 400."""
        from fastapi.testclient import TestClient
        import run_api
        from api.routes import auth_routes
        from dashboard.infrastructure.web_server import create_app
        from persistence.infrastructure.repository import SQLitePersistenceRepository
        from security.domain.entities import Role, User
        from security.infrastructure.jwt_service import JWTService
        from security.infrastructure.password import PasswordHasher
        from security.infrastructure.repository import SQLiteUserRepository

        with self.assertRaises(ValueError):
            Role.from_string("superadmin_typo")

        auth_routes.DEFAULT_DB_PATH = self.db_path
        SQLitePersistenceRepository(db_path=self.db_path).initialize_db()
        user_repo = SQLiteUserRepository(db_path=self.db_path)
        user_repo.initialize_security_tables()
        admin = user_repo.get_by_email("admin@aurascan.ai")
        target = User(
            id=None, uuid="u-p3-5", email="u_p3_5@test.com",
            password_hash=PasswordHasher.hash_password("AuraScan@2026"),
            full_name="Target User", role=Role.DOCTOR, is_verified=True, is_active=True,
        )
        user_repo.create_user(target)
        tok = JWTService().create_access_token(
            user_uuid=admin.uuid, user_id=admin.id, email=admin.email, role=admin.role,
        )

        # Flask admin role endpoint returns 400
        app = create_app(db_path=self.db_path)
        app.config["TESTING"] = True
        fclient = app.test_client()
        fclient.set_cookie("access_token", tok)
        fres = fclient.put(f"/api/admin/users/{target.id}/role", json={"role": "invalid_role"})
        self.assertEqual(fres.status_code, 400)

        # FastAPI admin role endpoint returns 400
        aclient = TestClient(run_api.app)
        ares = aclient.put(
            f"/api/admin/users/{target.id}/role",
            json={"role": "invalid_role"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        self.assertEqual(ares.status_code, 400)
        # Ensure target role was NOT silently demoted to patient
        reloaded = user_repo.get_by_id(target.id)
        self.assertEqual(reloaded.role, Role.DOCTOR)

    def test_p3_6_gradcam_timing_starts_after_segmentation(self):
        """Ensure t_cam starts after segmentation completes so gradcam_latency_sec excludes segmentation."""
        import inspect
        src = inspect.getsource(api_routes._run_single_report_pipeline)
        seg_end_idx = src.index("seg_latency = time.time() - t_seg")
        t_cam_idx = src.index("t_cam = time.time()")
        cam_end_idx = src.index("cam_latency = time.time() - t_cam")
        self.assertGreater(t_cam_idx, seg_end_idx)
        self.assertGreater(cam_end_idx, t_cam_idx)

    def test_p3_7_numbered_canvas_instance_isolation(self):
        """Ensure NumberedCanvas isolates report_id/brand_name/report_title per instance without class mutation."""
        from clinical_reporting.infrastructure.pdf_generator import NumberedCanvas
        p1 = os.path.join(self.tmpdir.name, "c1.pdf")
        p2 = os.path.join(self.tmpdir.name, "c2.pdf")
        c1 = NumberedCanvas(p1, report_id="RPT-A", brand_name="BrandA", report_title="TitleA")
        c2 = NumberedCanvas(p2, report_id="RPT-B", brand_name="BrandB", report_title="TitleB")
        self.assertEqual(c1.report_id, "RPT-A")
        self.assertEqual(c2.report_id, "RPT-B")
        self.assertEqual(c1.brand_name, "BrandA")
        self.assertEqual(c2.brand_name, "BrandB")
        self.assertEqual(NumberedCanvas.default_report_id, "N/A")

    def test_p3_pixel_spacing_missing_zero_and_valid_calibration(self):
        """Ensure missing/zero spacing does not fabricate 1.0 mm/px, while positive spacing calculates mm metrics."""
        import numpy as np
        from api.domain.schemas import PatientIntake
        from clinical_reporting.application.builder import ReportDataBuilder
        from clinical_reporting.domain.entities import ClinicalReport, PatientInfo, ProcessingSummary
        from clinical_reporting.infrastructure.generator import MarkdownJSONReportGenerator
        from clinical_reporting.infrastructure.pdf_generator import ReportLabPDFGenerator
        from monitoring.infrastructure.consistency_checker import ConfidenceConsistencyChecker
        from monitoring.infrastructure.explainability_validator import ExplainabilityValidator
        from tumor_analysis.infrastructure.analyzer import OpenCVTumorAnalyzer

        # 1. Missing spacing on PatientIntake stays None (not 1.0)
        intake_missing = PatientIntake(patient_id="pat-px", name="Px Test", age=40, gender="Female")
        self.assertIsNone(intake_missing.pixel_spacing_mm)

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:32, 16:32] = 1  # 16x16 = 256 pixels
        img = np.ones((64, 64, 3), dtype=np.uint8) * 100
        analyzer = OpenCVTumorAnalyzer()

        # 2. Zero / None spacing preserves pixel metrics without fabricating mm^2
        for raw_sp in (None, 0.0):
            res_uncal = analyzer.analyze(mask, original_image=img, pixel_spacing_mm=raw_sp)
            self.assertEqual(res_uncal.pixel_count, 256)
            self.assertEqual(res_uncal.tumor_area_mm2, 0.0)
            self.assertFalse(res_uncal.metadata["is_calibrated_spacing"])
            self.assertIsNone(res_uncal.metadata["pixel_spacing_mm"])
            self.assertIsNotNone(res_uncal.stats)
            self.assertEqual(res_uncal.stats.area_mm2, 0.0)
            self.assertEqual(res_uncal.stats.perimeter_mm, 0.0)
            self.assertGreater(res_uncal.stats.perimeter_pixels, 0.0)

        # 3. Valid positive spacing computes accurate physical area
        res_cal = analyzer.analyze(mask, original_image=img, pixel_spacing_mm=0.5)
        self.assertTrue(res_cal.metadata["is_calibrated_spacing"])
        self.assertAlmostEqual(res_cal.tumor_area_mm2, 256 * 0.25, places=4)
        self.assertGreater(res_cal.stats.perimeter_mm, 0.0)

        # 4. Warning validators handle None/uncalibrated spacing safely
        ev = ExplainabilityValidator()
        ok, warns = ev.validate_explanation(np.ones((64, 64), dtype=np.float32), mask, 0.5, pixel_spacing_mm=None)
        self.assertTrue(ok)
        cc = ConfidenceConsistencyChecker()
        cr = cc.check_consistency("Glioma", 0.95, False, None, 0.0, 256, is_calibrated_spacing=False)
        self.assertTrue(cr.is_consistent)

        # 5. JSON/Markdown/PDF reporting marks uncalibrated spacing explicitly
        res_uncal = analyzer.analyze(mask, original_image=img, pixel_spacing_mm=None)
        rpt = ClinicalReport(
            patient_info=PatientInfo("pat-px", "Px Test", 40, "Female", "2026-12-01", "Dr. T", pixel_spacing_mm=None),
            processing_summary=ProcessingSummary("cpu", 1.0, "c.pth", "s.pth", 0.1, 0.1, 0.1),
            classification=PredictionResult(0, "Glioma", 0.9, {"Glioma": 0.9, "Meningioma": 0.05, "Pituitary": 0.03, "No Tumor": 0.02}),
            segmentation_metrics=res_uncal,
            severity_assessment=None,
            original_image_path="scan.png",
            heatmap_image_path=None,
            overlay_image_path=None,
            segmentation_mask_path=None,
        )
        gen = MarkdownJSONReportGenerator()
        md_path, json_path, pdf_path = gen.generate(rpt, self.tmpdir.name)
        with open(md_path, "r", encoding="utf-8") as mf:
            md_txt = mf.read()
        self.assertIn("Uncalibrated", md_txt)
        self.assertTrue(os.path.exists(pdf_path))
        ent_data = ReportDataBuilder().build(rpt)
        self.assertFalse(ent_data.segmentation_result.is_calibrated_spacing)
        self.assertEqual(ent_data.segmentation_result.pixel_count, 256)

        # 6. Dashboard templates handle uncalibrated spacing explicitly
        for tpl in ["dashboard_doctor.html", "dashboard_patient.html"]:
            with open(os.path.join("dashboard", "presentation", "templates", tpl), "r", encoding="utf-8") as tf:
                self.assertIn("isUncalibrated", tf.read())


if __name__ == "__main__":
    unittest.main()
