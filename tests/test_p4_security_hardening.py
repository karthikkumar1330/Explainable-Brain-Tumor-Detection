import os
import sqlite3
import tempfile
import unittest
from io import BytesIO

from fastapi.testclient import TestClient

import run_api
from api.infrastructure import routes as api_routes
from api.routes import auth_routes
from dashboard.infrastructure.web_server import create_app
from persistence.infrastructure.repository import SQLitePersistenceRepository
from security.domain.entities import Role, User
from security.infrastructure.jwt_service import JWTService
from security.infrastructure.password import PasswordHasher
from security.infrastructure.rate_limiter import RateLimiter
from security.infrastructure.repository import SQLiteUserRepository


class TestP4SecurityHardening(unittest.TestCase):
    """Regression tests for P4 security hardening fixes."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = os.path.join(self.tmpdir.name, "p4_security_test.db")
        os.environ["DB_PATH"] = self.db_path
        api_routes.DEFAULT_DB_PATH = self.db_path
        auth_routes.DEFAULT_DB_PATH = self.db_path

        self.persistence_repo = SQLitePersistenceRepository(db_path=self.db_path)
        self.persistence_repo.initialize_db()

        self.user_repo = SQLiteUserRepository(db_path=self.db_path)
        self.user_repo.initialize_security_tables()

        pwd_hash = PasswordHasher.hash_password("AuraScan@2026")
        self.doc_a = User(
            id=None, uuid="doc-a-p4", email="doc_a_p4@test.com",
            password_hash=pwd_hash, full_name="Doctor A", role=Role.DOCTOR,
            is_verified=True, is_active=True,
        )
        self.user_repo.create_user(self.doc_a)

        self.doc_b = User(
            id=None, uuid="doc-b-p4", email="doc_b_p4@test.com",
            password_hash=pwd_hash, full_name="Doctor B", role=Role.DOCTOR,
            is_verified=True, is_active=True,
        )
        self.user_repo.create_user(self.doc_b)

        self.patient = User(
            id=None, uuid="pat-x-p4", email="pat_x_p4@test.com",
            password_hash=pwd_hash, full_name="Patient X", role=Role.PATIENT,
            is_verified=True, is_active=True,
        )
        self.user_repo.create_user(self.patient)

        jwt_svc = JWTService()
        self.doc_a_token = jwt_svc.create_access_token(
            user_uuid=self.doc_a.uuid, user_id=self.doc_a.id,
            email=self.doc_a.email, role=self.doc_a.role,
        )
        self.doc_b_token = jwt_svc.create_access_token(
            user_uuid=self.doc_b.uuid, user_id=self.doc_b.id,
            email=self.doc_b.email, role=self.doc_b.role,
        )

        self.flask_app = create_app(db_path=self.db_path)
        self.flask_app.config["TESTING"] = True
        self.flask_client = self.flask_app.test_client()
        self.fastapi_client = TestClient(run_api.app)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_public_admin_registration_blocked_across_ui_flask_and_fastapi(self):
        # 1. Signup UI must not expose admin role option
        index_res = self.flask_client.get("/")
        self.assertEqual(index_res.status_code, 200)
        self.assertNotIn(b'<option value="admin">', index_res.data)

        # 2. Flask /api/auth/register rejects admin role
        flask_res = self.flask_client.post("/api/auth/register", json={
            "email": "attacker_flask@test.com",
            "password": "StrongPassword@123",
            "full_name": "Attacker",
            "role": "admin",
        })
        self.assertEqual(flask_res.status_code, 400)

        # 3. FastAPI /api/auth/register rejects admin role
        api_res = self.fastapi_client.post("/api/auth/register", json={
            "email": "attacker_api@test.com",
            "password": "StrongPassword@123",
            "full_name": "Attacker",
            "role": "admin",
        })
        self.assertEqual(api_res.status_code, 400)

    def test_filepath_traversal_and_non_mri_reads_blocked(self):
        headers = {"Authorization": f"Bearer {self.doc_a_token}"}

        for endpoint in ["/api/classification", "/api/segmentation", "/api/explainability"]:
            res = self.fastapi_client.post(
                endpoint,
                params={"filepath": os.path.abspath(".env.example")},
                headers=headers,
            )
            self.assertEqual(res.status_code, 400, f"{endpoint} allowed non-MRI file read")

            res_trav = self.fastapi_client.post(
                endpoint,
                params={"filepath": "../../Windows/System32/drivers/etc/hosts"},
                headers=headers,
            )
            self.assertEqual(res_trav.status_code, 400, f"{endpoint} allowed traversal")

        # Seed assignment so doc_a passes patient access check and reaches filepath validation
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO doctor_patient_assignments (doctor_id, patient_id, created_at) VALUES (?, 'pat-x-p4', '2026-08-10T12:00:00');",
                    (self.doc_a.id,),
                )
        finally:
            conn.close()

        # Report endpoint rejects arbitrary server files
        res_rep = self.fastapi_client.post(
            "/api/report",
            params={"filepath": os.path.abspath("outputs/clinical_reports.db")},
            json={
                "patient_id": "pat-x-p4",
                "name": "Patient X",
                "age": 35,
                "gender": "Female",
                "ref_physician": "Dr. A",
            },
            headers=headers,
        )
        self.assertEqual(res_rep.status_code, 400)

        # Upload endpoint sanitizes directory traversal in filename
        res_up = self.fastapi_client.post(
            "/api/upload",
            files={"file": ("../../evil_name.txt", BytesIO(b"not_an_image"), "text/plain")},
            headers=headers,
        )
        self.assertEqual(res_up.status_code, 400)

    def test_doctor_quality_flag_idor_blocked(self):
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO patients (patient_id, name, age, gender, created_at) VALUES (?, ?, 35, 'F', '2026-08-10T12:00:00');",
                    ("pat-x-p4", "Patient X"),
                )
                conn.execute(
                    "INSERT INTO mri_scans (id, patient_id, image_path, pixel_spacing_mm, ref_physician, scan_date, created_at) VALUES (501, 'pat-x-p4', 'scan.png', 0.5, 'Dr. A', '2026-08-10', '2026-08-10T12:00:00');"
                )
                conn.execute(
                    "INSERT INTO predictions (id, scan_id, predicted_class, confidence_score, prob_glioma, prob_meningioma, prob_pituitary, prob_no_tumor, tumor_pixel_count, tumor_area_mm2, tumor_percentage_brain, tumor_percentage_image, estimated_brain_pixel_count, rule_based_severity, severity_rule_description, created_at) "
                    "VALUES (601, 501, 'Glioma', 0.91, 0.91, 0.04, 0.03, 0.02, 500, 50.0, 1.0, 0.5, 50000, 'HIGH', 'Glioma detected', '2026-08-10T12:00:00');"
                )
                conn.execute(
                    "INSERT INTO doctor_patient_assignments (doctor_id, patient_id, created_at) VALUES (?, 'pat-x-p4', '2026-08-10T12:00:00');",
                    (self.doc_a.id,),
                )
                conn.execute(
                    "INSERT INTO reports (report_id, report_number, patient_id, status, created_at, updated_at) VALUES (801, 'RPT-P4-801', 'pat-x-p4', 'GENERATED', '2026-08-10T12:00:00', '2026-08-10T12:00:00');"
                )
                conn.execute(
                    """INSERT INTO prediction_quality_flags
                    (id, prediction_id, report_id, patient_id, flagged_by_user_id, flag_type, severity, description, status, created_at, updated_at)
                    VALUES (701, 601, 801, 'pat-x-p4', ?, 'OTHER', 'HIGH', 'Needs check', 'OPEN', '2026-08-10T12:00:00', '2026-08-10T12:00:00');""",
                    (self.doc_a.id,),
                )
        finally:
            conn.close()

        # Assigned doctor A sees the flag
        self.flask_client.set_cookie("access_token", self.doc_a_token)
        res_a_list = self.flask_client.get("/api/quality-flags")
        self.assertEqual(res_a_list.status_code, 200)
        self.assertEqual(len(res_a_list.get_json()), 1)

        res_a_detail = self.flask_client.get("/api/quality-flags/701")
        self.assertEqual(res_a_detail.status_code, 200)

        # Unassigned doctor B cannot list or inspect the flag
        self.flask_client.set_cookie("access_token", self.doc_b_token)
        res_b_list = self.flask_client.get("/api/quality-flags")
        self.assertEqual(res_b_list.status_code, 200)
        self.assertEqual(len(res_b_list.get_json()), 0)

        res_b_detail = self.flask_client.get("/api/quality-flags/701")
        self.assertEqual(res_b_detail.status_code, 403)

    def test_dashboard_templates_have_escape_html_and_random_flask_secret(self):
        self.assertNotEqual(
            self.flask_app.secret_key,
            "aurascan_dashboard_secret_key_84739201923",
        )
        for tpl in ["dashboard_admin.html", "dashboard_doctor.html", "dashboard_patient.html"]:
            path = os.path.join("dashboard", "presentation", "templates", tpl)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("function escapeHtml(", content, f"{tpl} missing escapeHtml")

    def test_rate_limiter_is_bounded(self):
        rl = RateLimiter(max_keys=5)
        for i in range(10):
            rl.is_rate_limited(f"k:{i}", max_requests=2, window_seconds=60)
        self.assertLessEqual(len(rl._requests), 5)


if __name__ == "__main__":
    unittest.main()
