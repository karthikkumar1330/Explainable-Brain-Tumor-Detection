import sqlite3
import datetime
import logging
import os
import threading
from typing import List, Dict, Any, Optional
from clinical_reporting.domain.entities import ClinicalReport
from persistence.domain.interfaces import IPersistenceRepository


class SQLitePersistenceRepository(IPersistenceRepository):
    """SQLite implementation of the persistence repository layer."""

    _initialized_dbs: set = set()
    _init_lock = threading.Lock()

    @classmethod
    def reset_init_cache(cls, db_path: Optional[str] = None) -> None:
        with cls._init_lock:
            if db_path is None:
                cls._initialized_dbs.clear()
            else:
                cls._initialized_dbs.discard(os.path.abspath(db_path))

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None) -> None:
        """Initializes the SQLite repository.

        Args:
            db_path: Path to the SQLite database file.
            logger: Optional logger instance.
        """
        self.db_path = db_path
        self.logger = logger or logging.getLogger("db_persistence")

    def _get_connection(self) -> sqlite3.Connection:
        """Creates a database connection with foreign keys and performance pragmas enabled."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row

        # Enforce foreign keys
        conn.execute("PRAGMA foreign_keys = ON;")

        # Per-connection performance pragmas (WAL mode is set once during initialize_db)
        try:
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA cache_size = -2000;")
            conn.execute("PRAGMA temp_store = MEMORY;")
        except Exception:
            pass

        return conn

    def _db_file_fingerprint(self) -> Optional[tuple]:
        if self.db_path == ":memory:" or not os.path.exists(self.db_path):
            return None
        st = os.stat(self.db_path)
        if st.st_size == 0:
            return None
        return (os.path.abspath(self.db_path), st.st_ino, st.st_ctime_ns)

    def ensure_initialized(self) -> None:
        """Fast hot-path guard: initializes DB schema once per DB file instance."""
        fp = self._db_file_fingerprint()
        if fp is not None:
            with self._init_lock:
                if fp in self._initialized_dbs:
                    return
        self.initialize_db()

    def initialize_db(self) -> None:
        """Initializes the database schema tables and optimization indices."""
        self.logger.info(f"Initializing SQLite database at: {self.db_path}")

        create_patients_sql = """
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """

        create_scans_sql = """
        CREATE TABLE IF NOT EXISTS mri_scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            image_path TEXT NOT NULL,
            pixel_spacing_mm REAL NOT NULL,
            ref_physician TEXT NOT NULL,
            scan_date TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
        );
        """

        create_model_provenance_sql = """
        CREATE TABLE IF NOT EXISTS model_provenance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_type TEXT NOT NULL,
            model_name TEXT NOT NULL,
            architecture TEXT NOT NULL,
            model_version TEXT,
            checkpoint_identifier TEXT NOT NULL,
            checkpoint_sha256 TEXT NOT NULL,
            device TEXT NOT NULL,
            loaded_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1
        );
        """

        create_predictions_sql = """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            prob_glioma REAL NOT NULL,
            prob_meningioma REAL NOT NULL,
            prob_pituitary REAL NOT NULL,
            prob_no_tumor REAL NOT NULL,
            tumor_pixel_count INTEGER NOT NULL,
            tumor_area_mm2 REAL NOT NULL,
            tumor_percentage_brain REAL NOT NULL,
            tumor_percentage_image REAL NOT NULL,
            estimated_brain_pixel_count INTEGER NOT NULL,
            rule_based_severity TEXT NOT NULL,
            severity_rule_description TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (scan_id) REFERENCES mri_scans(id) ON DELETE CASCADE
        );
        """

        create_reports_sql = """
        CREATE TABLE IF NOT EXISTS clinical_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            markdown_path TEXT NOT NULL,
            json_path TEXT NOT NULL,
            pdf_path TEXT NOT NULL,
            heatmap_path TEXT,
            overlay_path TEXT,
            mask_path TEXT,
            xai_method TEXT,
            xai_overlap_percentage REAL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
        );
        """

        create_validation_sql = """
        CREATE TABLE IF NOT EXISTS mri_scan_validation (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            file_hash TEXT UNIQUE NOT NULL,
            p_hash TEXT NOT NULL,
            is_valid INTEGER NOT NULL,
            scorecard_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE SET NULL
        );
        """

        create_audit_logs_sql = """
        CREATE TABLE IF NOT EXISTS ai_audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER,
            timestamp TEXT NOT NULL,
            user_id TEXT NOT NULL,
            patient_id TEXT NOT NULL,
            model_version_cls TEXT NOT NULL,
            model_version_seg TEXT NOT NULL,
            runtime_sec REAL NOT NULL,
            gpu_active INTEGER NOT NULL,
            cpu_threads INTEGER NOT NULL,
            warnings_json TEXT NOT NULL,
            errors_json TEXT NOT NULL,
            report_status TEXT NOT NULL,
            database_status TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE SET NULL
        );
        """

        create_timeline_traces_sql = """
        CREATE TABLE IF NOT EXISTS timeline_traces (
            prediction_id INTEGER PRIMARY KEY,
            trace_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE
        );
        """

        create_reports_table_sql = """
        CREATE TABLE IF NOT EXISTS reports (
            report_id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_number TEXT UNIQUE NOT NULL,
            patient_id TEXT NOT NULL,
            created_by TEXT,
            report_type TEXT,
            current_version INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            finalized_at TEXT,
            archived_at TEXT,
            pdf_path TEXT,
            json_path TEXT,
            checksum TEXT,
            verification_token TEXT,
            integrity_hash TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
        );
        """

        create_report_versions_table_sql = """
        CREATE TABLE IF NOT EXISTS report_versions (
            version_id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id INTEGER NOT NULL,
            version_number INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            created_by TEXT,
            reason TEXT,
            pdf_path TEXT NOT NULL,
            json_path TEXT NOT NULL,
            checksum TEXT NOT NULL,
            status TEXT NOT NULL,
            prediction_id INTEGER,
            verification_token TEXT,
            integrity_hash TEXT,
            FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE SET NULL
        );
        """

        create_report_sequence_table_sql = """
        CREATE TABLE IF NOT EXISTS report_sequence (
            year INTEGER PRIMARY KEY,
            current_val INTEGER NOT NULL DEFAULT 0
        );
        """

        create_email_deliveries_table_sql = """
        CREATE TABLE IF NOT EXISTS email_deliveries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id INTEGER,
            actor_user_id INTEGER,
            recipient_email TEXT NOT NULL,
            status TEXT NOT NULL,
            attempted_at TEXT NOT NULL,
            sent_at TEXT,
            failure_reason TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            next_retry_at TEXT,
            last_attempt_at TEXT,
            last_failure_code TEXT,
            retryable INTEGER NOT NULL DEFAULT 1,
            report_version INTEGER DEFAULT NULL,
            email_type TEXT DEFAULT 'REPORT',
            subject TEXT,
            body_text TEXT,
            body_html TEXT,
            FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
            FOREIGN KEY (actor_user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_feedback_table_sql = """
        CREATE TABLE IF NOT EXISTS prediction_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            report_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            submitted_by_user_id INTEGER NOT NULL,
            submitted_by_role TEXT NOT NULL,
            rating INTEGER NOT NULL,
            feedback_type TEXT NOT NULL,
            comment TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
            FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (submitted_by_user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_quality_flags_table_sql = """
        CREATE TABLE IF NOT EXISTS prediction_quality_flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            report_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            flagged_by_user_id INTEGER NOT NULL,
            flag_type TEXT NOT NULL,
            severity TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            reviewed_by_user_id INTEGER,
            reviewed_at TEXT,
            resolution_note TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
            FOREIGN KEY (report_id) REFERENCES reports(report_id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (flagged_by_user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (reviewed_by_user_id) REFERENCES users(id) ON DELETE SET NULL
        );
        """

        create_doctor_patient_assignments_sql = """
        CREATE TABLE IF NOT EXISTS doctor_patient_assignments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doctor_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (doctor_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            UNIQUE(doctor_id, patient_id)
        );
        """

        create_clinician_notes_sql = """
        CREATE TABLE IF NOT EXISTS clinician_notes (
            note_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            scan_id INTEGER NOT NULL,
            doctor_id INTEGER NOT NULL,
            encrypted_content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (scan_id) REFERENCES mri_scans(id) ON DELETE CASCADE,
            FOREIGN KEY (doctor_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_mri_point_annotations_sql = """
        CREATE TABLE IF NOT EXISTS mri_point_annotations (
            annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            doctor_id INTEGER NOT NULL,
            x_normalized REAL NOT NULL,
            y_normalized REAL NOT NULL,
            label TEXT,
            encrypted_comment TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (scan_id) REFERENCES mri_scans(id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (doctor_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_mri_rectangle_annotations_sql = """
        CREATE TABLE IF NOT EXISTS mri_rectangle_annotations (
            annotation_id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            doctor_id INTEGER NOT NULL,
            x_normalized REAL NOT NULL,
            y_normalized REAL NOT NULL,
            width_normalized REAL NOT NULL,
            height_normalized REAL NOT NULL,
            label TEXT,
            encrypted_comment TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (scan_id) REFERENCES mri_scans(id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (doctor_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_followup_schedules_sql = """
        CREATE TABLE IF NOT EXISTS followup_schedules (
            followup_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id INTEGER NOT NULL,
            scheduled_date TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'scheduled',
            reason TEXT,
            notes TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (doctor_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """

        create_http_request_telemetry_sql = """
        CREATE TABLE IF NOT EXISTS http_request_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            method TEXT NOT NULL,
            route TEXT NOT NULL,
            status_code INTEGER NOT NULL
        );
        """

        create_batch_performance_telemetry_sql = """
        CREATE TABLE IF NOT EXISTS batch_performance_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL UNIQUE,
            timestamp TEXT NOT NULL,
            total_items INTEGER NOT NULL,
            successful_items INTEGER NOT NULL,
            failed_items INTEGER NOT NULL,
            total_duration_ms REAL NOT NULL,
            average_item_duration_ms REAL NOT NULL
        );
        """

        create_segmentation_reviews_sql = """
        CREATE TABLE IF NOT EXISTS segmentation_reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER NOT NULL,
            patient_id TEXT NOT NULL,
            reviewer_id INTEGER NOT NULL,
            prediction_id INTEGER NOT NULL,
            review_status TEXT NOT NULL,
            encrypted_comment TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (scan_id) REFERENCES mri_scans(id) ON DELETE CASCADE,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE,
            FOREIGN KEY (reviewer_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY (prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
            UNIQUE(scan_id, reviewer_id)
        );
        """

        create_segmentation_reviews_no_delete_trigger_sql = """
        CREATE TRIGGER IF NOT EXISTS segmentation_reviews_no_delete
        BEFORE DELETE ON segmentation_reviews
        BEGIN
            SELECT RAISE(FAIL, 'Deletions of clinician segmentation reviews are not allowed.');
        END;
        """

        # Analytics and Delivery Indices
        indices = [
            "CREATE INDEX IF NOT EXISTS idx_followup_schedules_patient ON followup_schedules(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_followup_schedules_doctor ON followup_schedules(doctor_id);",
            "CREATE INDEX IF NOT EXISTS idx_patients_age_gender ON patients(age, gender);",
            "CREATE INDEX IF NOT EXISTS idx_mri_scans_date ON mri_scans(scan_date);",
            "CREATE INDEX IF NOT EXISTS idx_predictions_class_severity ON predictions(predicted_class, rule_based_severity);",
            "CREATE INDEX IF NOT EXISTS idx_predictions_area ON predictions(tumor_area_mm2);",
            "CREATE INDEX IF NOT EXISTS idx_mri_scan_validation_hash ON mri_scan_validation(file_hash, p_hash);",
            "CREATE INDEX IF NOT EXISTS idx_ai_audit_logs_timestamp ON ai_audit_logs(timestamp);",
            "CREATE INDEX IF NOT EXISTS idx_ai_audit_logs_patient ON ai_audit_logs(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_reports_patient_id ON reports(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_reports_status ON reports(status);",
            "CREATE INDEX IF NOT EXISTS idx_versions_version_number ON report_versions(version_number);",
            "CREATE INDEX IF NOT EXISTS idx_versions_report_id ON report_versions(report_id);",
            "CREATE INDEX IF NOT EXISTS idx_email_deliveries_report ON email_deliveries(report_id);",
            "CREATE INDEX IF NOT EXISTS idx_email_deliveries_actor ON email_deliveries(actor_user_id);",
            "CREATE INDEX IF NOT EXISTS idx_email_deliveries_status ON email_deliveries(status);",
            "CREATE INDEX IF NOT EXISTS idx_email_deliveries_attempted ON email_deliveries(attempted_at);",
            "CREATE INDEX IF NOT EXISTS idx_prediction_feedback_pred_id ON prediction_feedback(prediction_id);",
            "CREATE INDEX IF NOT EXISTS idx_prediction_feedback_rep_id ON prediction_feedback(report_id);",
            "CREATE INDEX IF NOT EXISTS idx_prediction_feedback_pat_id ON prediction_feedback(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_prediction_feedback_user_id ON prediction_feedback(submitted_by_user_id);",
            "CREATE INDEX IF NOT EXISTS idx_prediction_feedback_created ON prediction_feedback(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_quality_flags_pred_id ON prediction_quality_flags(prediction_id);",
            "CREATE INDEX IF NOT EXISTS idx_quality_flags_rep_id ON prediction_quality_flags(report_id);",
            "CREATE INDEX IF NOT EXISTS idx_quality_flags_pat_id ON prediction_quality_flags(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_quality_flags_user_id ON prediction_quality_flags(flagged_by_user_id);",
            "CREATE INDEX IF NOT EXISTS idx_quality_flags_created ON prediction_quality_flags(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_doctor_patient_assignments_doc ON doctor_patient_assignments(doctor_id);",
            "CREATE INDEX IF NOT EXISTS idx_doctor_patient_assignments_pat ON doctor_patient_assignments(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_clinician_notes_patient ON clinician_notes(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_clinician_notes_scan ON clinician_notes(scan_id);",
            "CREATE INDEX IF NOT EXISTS idx_clinician_notes_doctor ON clinician_notes(doctor_id);",
            "CREATE INDEX IF NOT EXISTS idx_clinician_notes_created ON clinician_notes(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_mri_point_annotations_scan ON mri_point_annotations(scan_id);",
            "CREATE INDEX IF NOT EXISTS idx_mri_point_annotations_patient ON mri_point_annotations(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_mri_point_annotations_doctor ON mri_point_annotations(doctor_id);",
            "CREATE INDEX IF NOT EXISTS idx_mri_point_annotations_created ON mri_point_annotations(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_mri_rectangle_annotations_doctor ON mri_rectangle_annotations(doctor_id);",
            "CREATE INDEX IF NOT EXISTS idx_mri_rectangle_annotations_created ON mri_rectangle_annotations(created_at);",
            "CREATE INDEX IF NOT EXISTS idx_http_request_telemetry_timestamp ON http_request_telemetry(timestamp);",
            "CREATE INDEX IF NOT EXISTS idx_batch_performance_telemetry_timestamp ON batch_performance_telemetry(timestamp);",
            "CREATE INDEX IF NOT EXISTS idx_model_provenance_sha256 ON model_provenance(checkpoint_sha256);",
            "CREATE INDEX IF NOT EXISTS idx_mri_scans_patient_id ON mri_scans(patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_predictions_scan_id ON predictions(scan_id);",
            "CREATE INDEX IF NOT EXISTS idx_clinical_reports_prediction_id ON clinical_reports(prediction_id);",
            "CREATE INDEX IF NOT EXISTS idx_doctor_patient_assignments_doc_pat ON doctor_patient_assignments(doctor_id, patient_id);",
            "CREATE INDEX IF NOT EXISTS idx_segmentation_reviews_scan ON segmentation_reviews(scan_id);"
        ]

        conn = self._get_connection()
        try:
            with conn:
                conn.execute(create_model_provenance_sql)
                conn.execute(create_patients_sql)
                conn.execute(create_scans_sql)
                conn.execute(create_predictions_sql)
                conn.execute(create_reports_sql)
                conn.execute(create_validation_sql)
                conn.execute(create_audit_logs_sql)
                conn.execute(create_timeline_traces_sql)
                conn.execute(create_reports_table_sql)
                conn.execute(create_report_versions_table_sql)
                conn.execute(create_report_sequence_table_sql)
                conn.execute(create_email_deliveries_table_sql)
                conn.execute(create_feedback_table_sql)
                conn.execute(create_quality_flags_table_sql)
                conn.execute(create_doctor_patient_assignments_sql)
                conn.execute(create_clinician_notes_sql)
                conn.execute(create_mri_point_annotations_sql)
                conn.execute(create_mri_rectangle_annotations_sql)
                conn.execute(create_followup_schedules_sql)
                conn.execute(create_http_request_telemetry_sql)
                conn.execute(create_batch_performance_telemetry_sql)
                conn.execute(create_segmentation_reviews_sql)
                conn.execute(create_segmentation_reviews_no_delete_trigger_sql)
                for idx_sql in indices:
                    conn.execute(idx_sql)

                # Phase I4: Additive table schema migrations
                pred_cols = [row["name"] for row in conn.execute("PRAGMA table_info(predictions);").fetchall()]
                if "predictive_entropy" not in pred_cols:
                    conn.execute("ALTER TABLE predictions ADD COLUMN predictive_entropy REAL DEFAULT NULL;")
                if "requires_review" not in pred_cols:
                    conn.execute("ALTER TABLE predictions ADD COLUMN requires_review INTEGER DEFAULT 0;")

                report_cols = [row["name"] for row in conn.execute("PRAGMA table_info(clinical_reports);").fetchall()]
                if "uncertainty_path" not in report_cols:
                    conn.execute("ALTER TABLE clinical_reports ADD COLUMN uncertainty_path TEXT DEFAULT NULL;")



                try:
                    conn.execute("SELECT xai_method FROM clinical_reports LIMIT 1;")
                except sqlite3.OperationalError:
                    try:
                        conn.execute("ALTER TABLE clinical_reports ADD COLUMN xai_method TEXT;")
                        conn.execute("ALTER TABLE clinical_reports ADD COLUMN xai_overlap_percentage REAL;")
                    except Exception as alt_err:
                        self.logger.warning(f"Could not migrate clinical_reports schema: {alt_err}")

                # Migrate predictions schema to support model provenance FK columns
                for col in ["classification_model_provenance_id", "segmentation_model_provenance_id"]:
                    try:
                        conn.execute(f"SELECT {col} FROM predictions LIMIT 1;")
                    except sqlite3.OperationalError:
                        try:
                            conn.execute(f"ALTER TABLE predictions ADD COLUMN {col} INTEGER;")
                            self.logger.info(f"Added column {col} to predictions table")
                        except Exception as alt_err:
                            self.logger.warning(f"Could not migrate predictions column {col}: {alt_err}")

                # Run legacy reports migration
                self._migrate_legacy_reports(conn)

                # Migrate report_versions and reports to support F2.2 integrity metadata
                for table in ["reports", "report_versions"]:
                    for col, col_type in [("verification_token", "TEXT"), ("integrity_hash", "TEXT")]:
                        try:
                            conn.execute(f"SELECT {col} FROM {table} LIMIT 1;")
                        except sqlite3.OperationalError:
                            try:
                                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type};")
                                self.logger.info(f"Added column {col} to table {table}")
                            except Exception as alt_err:
                                self.logger.warning(f"Could not migrate {table} column {col}: {alt_err}")

                # Backfill missing verification tokens and integrity hashes for existing report versions
                try:
                    cursor = conn.cursor()
                    cursor.execute("SELECT version_id, json_path FROM report_versions WHERE verification_token IS NULL OR integrity_hash IS NULL;")
                    rows = cursor.fetchall()
                    if rows:
                        import secrets
                        import json
                        for r_row in rows:
                            v_id = r_row["version_id"]
                            json_path = r_row["json_path"]
                            token = secrets.token_urlsafe(32)
                            h = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                            if json_path and os.path.exists(json_path):
                                try:
                                    with open(json_path, "r", encoding="utf-8") as f:
                                        payload = json.load(f)
                                    from clinical_reporting.domain.entities import generate_integrity_hash
                                    h = generate_integrity_hash(payload)
                                except Exception:
                                    pass
                            conn.execute("UPDATE report_versions SET verification_token = ?, integrity_hash = ? WHERE version_id = ?;", (token, h, v_id))

                        # Sync reports table with current version's token/hash
                        conn.execute("""
                            UPDATE reports
                            SET verification_token = (
                                SELECT verification_token FROM report_versions
                                WHERE report_versions.report_id = reports.report_id
                                AND report_versions.version_number = reports.current_version
                            ),
                            integrity_hash = (
                                SELECT integrity_hash FROM report_versions
                                WHERE report_versions.report_id = reports.report_id
                                AND report_versions.version_number = reports.current_version
                            )
                            WHERE verification_token IS NULL;
                        """)
                except Exception as backfill_err:
                    self.logger.warning(f"Failed to backfill F2.2 columns: {backfill_err}")

                # Migrate email_deliveries to nullable columns and add new fields
                cursor = conn.cursor()
                cursor.execute("PRAGMA table_info(email_deliveries);")
                cols_info = cursor.fetchall()
                cols_dict = {row["name"]: row for row in cols_info}

                need_migration = False
                if "email_type" not in cols_dict:
                    need_migration = True
                elif cols_dict["report_id"]["notnull"] == 1:
                    need_migration = True

                if need_migration:
                    self.logger.info("Migrating email_deliveries schema to nullable report_id/actor_user_id and adding new columns...")
                    conn.execute("PRAGMA foreign_keys = OFF;")

                    conn.execute("DROP TABLE IF EXISTS _email_deliveries_old;")
                    conn.execute("ALTER TABLE email_deliveries RENAME TO _email_deliveries_old;")

                    conn.execute(create_email_deliveries_table_sql)

                    old_cols_in_db = list(cols_dict.keys())
                    target_cols = [c for c in [
                        "id", "report_id", "actor_user_id", "recipient_email", "status", "attempted_at",
                        "sent_at", "failure_reason", "created_at", "updated_at", "attempt_count",
                        "max_attempts", "next_retry_at", "last_attempt_at", "last_failure_code",
                        "retryable", "report_version"
                    ] if c in old_cols_in_db]

                    cols_str = ", ".join(target_cols)
                    conn.execute(f"""
                        INSERT INTO email_deliveries ({cols_str})
                        SELECT {cols_str} FROM _email_deliveries_old;
                    """)

                    conn.execute("DROP TABLE _email_deliveries_old;")

                    for idx_sql in [
                        "CREATE INDEX IF NOT EXISTS idx_email_deliveries_report ON email_deliveries(report_id);",
                        "CREATE INDEX IF NOT EXISTS idx_email_deliveries_actor ON email_deliveries(actor_user_id);",
                        "CREATE INDEX IF NOT EXISTS idx_email_deliveries_status ON email_deliveries(status);",
                        "CREATE INDEX IF NOT EXISTS idx_email_deliveries_attempted ON email_deliveries(attempted_at);"
                    ]:
                        conn.execute(idx_sql)

                    conn.execute("PRAGMA foreign_keys = ON;")
                    self.logger.info("email_deliveries schema migration completed successfully.")
                else:
                    # Double-check G6 retry columns are present (fallback)
                    for col, col_type, col_default in [
                        ("attempt_count", "INTEGER", "0"),
                        ("max_attempts", "INTEGER", "3"),
                        ("next_retry_at", "TEXT", "NULL"),
                        ("last_attempt_at", "TEXT", "NULL"),
                        ("last_failure_code", "TEXT", "NULL"),
                        ("retryable", "INTEGER", "1"),
                        ("report_version", "INTEGER", "NULL")
                    ]:
                        try:
                            conn.execute(f"SELECT {col} FROM email_deliveries LIMIT 1;")
                        except sqlite3.OperationalError:
                            try:
                                conn.execute(f"ALTER TABLE email_deliveries ADD COLUMN {col} {col_type} DEFAULT {col_default};")
                                self.logger.info(f"Added column {col} to table email_deliveries")
                            except Exception as alt_err:
                                self.logger.warning(f"Could not migrate email_deliveries column {col}: {alt_err}")

            self.logger.info("Database schema and analytics indices verified successfully.")
        except Exception as e:
            self.logger.error(f"Failed to initialize SQLite database: {e}")
            raise e
        finally:
            conn.close()

        # Initialize security tables and bootstrap admin
        try:
            conn_wal = self._get_connection()
            try:
                conn_wal.execute("PRAGMA journal_mode = WAL;")
            finally:
                conn_wal.close()
        except Exception:
            pass

        try:
            from security.infrastructure.repository import SQLiteUserRepository
            user_repo = SQLiteUserRepository(db_path=self.db_path, logger=self.logger)
            user_repo.initialize_security_tables()
            user_repo.bootstrap_admin()
        except Exception as sec_err:
            self.logger.warning(f"Could not initialize security tables: {sec_err}")

        fp = self._db_file_fingerprint()
        if fp is not None:
            with self._init_lock:
                self._initialized_dbs.add(fp)


    def save_report(self, report: ClinicalReport, output_dir: str) -> int:
        """Persists the full integrated clinical report findings into SQLite.

        Args:
            report: The combined ClinicalReport entity.
            output_dir: Destination folder where reports are physically written.

        Returns:
            The saved clinical report record ID.
        """
        self.logger.info(f"Persisting findings for patient: {report.patient_info.patient_id}")
        conn = self._get_connection()
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            from security.infrastructure.encryption_service import PIIEncryptionService
            encryption_service = PIIEncryptionService()
            enc_name = encryption_service.encrypt(report.patient_info.name)
            enc_age = encryption_service.encrypt(report.patient_info.age)
            enc_gender = encryption_service.encrypt(report.patient_info.gender)
        except Exception as enc_err:
            self.logger.error(f"PII encryption failed during save_report: {enc_err}")
            raise enc_err

        try:
            with conn:
                # 1. Insert/Update Patient Record
                patient_sql = """
                INSERT INTO patients (patient_id, name, age, gender, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(patient_id) DO UPDATE SET
                    name=excluded.name,
                    age=excluded.age,
                    gender=excluded.gender;
                """
                conn.execute(patient_sql, (
                    report.patient_info.patient_id,
                    enc_name,
                    enc_age,
                    enc_gender,
                    now_str
                ))

                # 2. Insert Scan Record
                pixel_spacing_val = getattr(report.patient_info, "pixel_spacing_mm", None)
                if pixel_spacing_val is None and report.segmentation_metrics is not None:
                    seg_meta = getattr(report.segmentation_metrics, "metadata", None) or {}
                    pixel_spacing_val = seg_meta.get("pixel_spacing_mm")
                if pixel_spacing_val is None:
                    self.logger.warning(
                        "pixel_spacing_mm is unknown for scan (patient=%s); storing 0.0 sentinel instead of assuming 1.0 mm/px.",
                        report.patient_info.patient_id,
                    )
                    pixel_spacing_val = 0.0
                scan_sql = """
                INSERT INTO mri_scans (patient_id, image_path, pixel_spacing_mm, ref_physician, scan_date, created_at)
                VALUES (?, ?, ?, ?, ?, ?);
                """
                cursor = conn.execute(scan_sql, (
                    report.patient_info.patient_id,
                    report.original_image_path,
                    float(pixel_spacing_val),
                    report.patient_info.ref_physician,
                    report.patient_info.scan_date,
                    now_str
                ))
                scan_id = cursor.lastrowid

                # 3. Extract metrics
                pixel_count = 0
                tumor_area = 0.0
                pct_brain = 0.0
                pct_image = 0.0
                brain_pixels = 0
                if report.segmentation_metrics is not None:
                    pixel_count = report.segmentation_metrics.pixel_count
                    tumor_area = report.segmentation_metrics.tumor_area_mm2
                    pct_brain = report.segmentation_metrics.tumor_percentage_brain
                    pct_image = report.segmentation_metrics.tumor_percentage_image
                    brain_pixels = report.segmentation_metrics.estimated_brain_pixel_count

                severity = "LOW"
                rule_desc = "No active tumor mass detected"
                if report.severity_assessment is not None:
                    severity = report.severity_assessment.category.value
                    rule_desc = report.severity_assessment.rule_description

                probs = report.classification.probabilities
                prob_glioma = probs.get("Glioma", 0.0)
                prob_meningioma = probs.get("Meningioma", 0.0)
                prob_pituitary = probs.get("Pituitary", 0.0)
                prob_no_tumor = probs.get("No Tumor", 0.0)

                cls_prov_id = getattr(report.processing_summary, "classification_model_provenance_id", None)
                seg_prov_id = getattr(report.processing_summary, "segmentation_model_provenance_id", None)

                # 4. Insert Prediction Record
                pred_sql = """
                INSERT INTO predictions (
                    scan_id, predicted_class, confidence_score,
                    prob_glioma, prob_meningioma, prob_pituitary, prob_no_tumor,
                    tumor_pixel_count, tumor_area_mm2, tumor_percentage_brain, tumor_percentage_image,
                    estimated_brain_pixel_count, rule_based_severity, severity_rule_description, created_at,
                    classification_model_provenance_id, segmentation_model_provenance_id,
                    predictive_entropy, requires_review
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
                pred_entropy_val = getattr(report.classification, "predictive_entropy", None)
                req_review_val = 1 if getattr(report.classification, "requires_review", False) else 0
                cursor = conn.execute(pred_sql, (
                    scan_id,
                    report.classification.class_name,
                    report.classification.confidence_score,
                    prob_glioma, prob_meningioma, prob_pituitary, prob_no_tumor,
                    pixel_count, tumor_area, pct_brain, pct_image,
                    brain_pixels, severity, rule_desc, now_str,
                    cls_prov_id, seg_prov_id,
                    pred_entropy_val, req_review_val
                ))
                pred_id = cursor.lastrowid

                # 5. Insert Report Record
                report_sql = """
                INSERT INTO clinical_reports (
                    prediction_id, markdown_path, json_path, pdf_path,
                    heatmap_path, overlay_path, mask_path, xai_method, xai_overlap_percentage, created_at,
                    uncertainty_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """
                # Extract paths from report object and rename files to include unique report number
                if report.report_number:
                    report_number = report.report_number
                    base_name = f"{report.patient_info.patient_id}_{report_number}_clinical_report"
                    md_p = os.path.join(output_dir, f"{base_name}.md")
                    js_p = os.path.join(output_dir, f"{base_name}.json")
                    pdf_p = os.path.join(output_dir, f"{base_name}.pdf")
                else:
                    report_number = self._generate_report_number(conn)
                    base_name = f"{report.patient_info.patient_id}_{report_number}_clinical_report"
                    old_base_name = f"{report.patient_info.patient_id}_clinical_report"

                    old_md = os.path.join(output_dir, f"{old_base_name}.md")
                    old_js = os.path.join(output_dir, f"{old_base_name}.json")
                    old_pdf = os.path.join(output_dir, f"{old_base_name}.pdf")

                    md_p = os.path.join(output_dir, f"{base_name}.md")
                    js_p = os.path.join(output_dir, f"{base_name}.json")
                    pdf_p = os.path.join(output_dir, f"{base_name}.pdf")

                    if os.path.exists(old_md):
                        try:
                            os.rename(old_md, md_p)
                        except Exception:
                            pass
                    if os.path.exists(old_js):
                        try:
                            os.rename(old_js, js_p)
                        except Exception:
                            pass
                    if os.path.exists(old_pdf):
                        try:
                            os.rename(old_pdf, pdf_p)
                        except Exception:
                            pass

                cursor = conn.execute(report_sql, (
                    pred_id,
                    md_p,
                    js_p,
                    pdf_p,
                    report.heatmap_image_path,
                    report.overlay_image_path,
                    report.segmentation_mask_path,
                    getattr(report, "xai_method", None),
                    getattr(report, "xai_overlap_percentage", None),
                    now_str,
                    getattr(report, "uncertainty_image_path", None)
                ))
                report_id = cursor.lastrowid

                # 6. Insert Report Metadata into reports & report_versions tables
                import hashlib

                def calculate_sha256(filepath: str) -> str:
                    if not filepath or not os.path.exists(filepath):
                        return "da39a3ee5e6b4b0d3255bfef95601890afd80709"
                    sha256_hash = hashlib.sha256()
                    try:
                        with open(filepath, "rb") as f:
                            for byte_block in iter(lambda: f.read(4096), b""):
                                sha256_hash.update(byte_block)
                        return sha256_hash.hexdigest()
                    except Exception:
                        return "da39a3ee5e6b4b0d3255bfef95601890afd80709"

                checksum = calculate_sha256(pdf_p)

                # F2.2: Generate verification token and calculate canonical integrity hash
                import secrets
                verification_token = secrets.token_urlsafe(32)

                from clinical_reporting.domain.entities import generate_integrity_hash
                integrity_hash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                if js_p and os.path.exists(js_p):
                    try:
                        import json
                        with open(js_p, "r", encoding="utf-8") as f:
                            payload = json.load(f)
                        integrity_hash = generate_integrity_hash(payload)
                    except Exception:
                        pass

                conn.execute("""
                    INSERT INTO reports (
                        report_id, report_number, patient_id, created_by, report_type,
                        current_version, status, created_at, updated_at, pdf_path, json_path, checksum,
                        verification_token, integrity_hash
                    ) VALUES (?, ?, ?, ?, 'MRI Brain Scan', 1, 'GENERATED', ?, ?, ?, ?, ?, ?, ?);
                """, (
                    report_id, report_number, report.patient_info.patient_id,
                    report.patient_info.ref_physician, now_str, now_str, pdf_p, js_p, checksum,
                    verification_token, integrity_hash
                ))

                conn.execute("""
                    INSERT INTO report_versions (
                        report_id, version_number, created_at, created_by, reason,
                        pdf_path, json_path, checksum, status, prediction_id,
                        verification_token, integrity_hash
                    ) VALUES (?, 1, ?, ?, 'Initial report generation', ?, ?, ?, 'GENERATED', ?, ?, ?);
                """, (
                    report_id, now_str, report.patient_info.ref_physician, pdf_p, js_p, checksum, pred_id,
                    verification_token, integrity_hash
                ))

                # F2.2: Regenerate PDF to bake in the verification token, integrity hash, version and status
                try:
                    from clinical_reporting.application.services import ReportService
                    service = ReportService(db_path=self.db_path)
                    service._regenerate_pdf_internal(conn, report_id, 1)

                    # Update database checksums with the regenerated PDF checksum
                    new_checksum = service._calculate_checksum(pdf_p)
                    conn.execute("UPDATE reports SET checksum = ? WHERE report_id = ?;", (new_checksum, report_id))
                    conn.execute("UPDATE report_versions SET checksum = ? WHERE report_id = ? AND version_number = 1;", (new_checksum, report_id))
                except Exception as pdf_err:
                    self.logger.warning(f"Failed to bake verification block into PDF during save_report: {pdf_err}")

            self.logger.info(f"Report findings saved successfully. Assigned Database Report ID: {report_id}")
            return report_id
        except Exception as e:
            self.logger.error(f"Transaction failed when saving clinical findings: {e}")
            raise e
        finally:
            conn.close()

    def _generate_report_number(self, conn: sqlite3.Connection) -> str:
        """Safely generates a unique, database-backed report number."""
        import datetime
        year = datetime.datetime.now().year
        conn.execute("""
            INSERT INTO report_sequence (year, current_val)
            VALUES (?, 1)
            ON CONFLICT(year) DO UPDATE SET current_val = current_val + 1;
        """, (year,))
        row = conn.execute("SELECT current_val FROM report_sequence WHERE year = ?;", (year,)).fetchone()
        seq = row["current_val"]
        return f"RPT-{year}-{seq:06d}"

    def _migrate_legacy_reports(self, conn: sqlite3.Connection) -> None:
        """Migrate any existing reports from clinical_reports table to reports and report_versions."""
        import hashlib
        import os

        def calculate_sha256(filepath: str) -> str:
            if not filepath or not os.path.exists(filepath):
                return "da39a3ee5e6b4b0d3255bfef95601890afd80709"
            sha256_hash = hashlib.sha256()
            try:
                with open(filepath, "rb") as f:
                    for byte_block in iter(lambda: f.read(4096), b""):
                        sha256_hash.update(byte_block)
                return sha256_hash.hexdigest()
            except Exception:
                return "da39a3ee5e6b4b0d3255bfef95601890afd80709"

        try:
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='clinical_reports';")
            if not cursor.fetchone():
                return

            cursor.execute("SELECT * FROM clinical_reports;")
            legacy_reports = cursor.fetchall()

            for legacy in legacy_reports:
                report_id = legacy["id"]
                prediction_id = legacy["prediction_id"]
                created_at = legacy["created_at"]
                pdf_path = legacy["pdf_path"]
                json_path = legacy["json_path"]

                cursor.execute("SELECT 1 FROM reports WHERE report_id = ?;", (report_id,))
                if cursor.fetchone():
                    continue

                cursor.execute("""
                    SELECT s.patient_id, s.ref_physician
                    FROM predictions pr
                    JOIN mri_scans s ON pr.scan_id = s.id
                    WHERE pr.id = ?;
                """, (prediction_id,))
                scan_row = cursor.fetchone()

                patient_exists = False
                if scan_row:
                    patient_id = scan_row["patient_id"]
                    ref_physician = scan_row["ref_physician"]
                    # Verify patient exists in the patients table
                    cursor.execute("SELECT 1 FROM patients WHERE patient_id = ?;", (patient_id,))
                    if cursor.fetchone():
                        patient_exists = True

                if not patient_exists:
                    self.logger.warning(
                        f"Skipping/quarantining irrecoverable legacy report ID {report_id}: "
                        f"associated patient lineage is missing from the database."
                    )
                    continue

                year = 2026
                try:
                    if "-" in created_at:
                        year = int(created_at.split("-")[0])
                except Exception:
                    pass

                conn.execute("""
                    INSERT INTO report_sequence (year, current_val)
                    VALUES (?, 1)
                    ON CONFLICT(year) DO UPDATE SET current_val = current_val + 1;
                """, (year,))
                seq_row = conn.execute("SELECT current_val FROM report_sequence WHERE year = ?;", (year,)).fetchone()
                seq = seq_row["current_val"]
                report_number = f"RPT-{year}-{seq:06d}"

                checksum = calculate_sha256(pdf_path)

                conn.execute("""
                    INSERT INTO reports (
                        report_id, report_number, patient_id, created_by, report_type,
                        current_version, status, created_at, updated_at, pdf_path, json_path, checksum
                    ) VALUES (?, ?, ?, ?, 'MRI Brain Scan', 1, 'GENERATED', ?, ?, ?, ?, ?);
                """, (
                    report_id, report_number, patient_id, ref_physician, created_at, created_at, pdf_path, json_path, checksum
                ))

                conn.execute("""
                    INSERT INTO report_versions (
                        report_id, version_number, created_at, created_by, reason,
                        pdf_path, json_path, checksum, status, prediction_id
                    ) VALUES (?, 1, ?, ?, 'Legacy report migration', ?, ?, ?, 'GENERATED', ?);
                """, (
                    report_id, created_at, ref_physician, pdf_path, json_path, checksum, prediction_id
                ))
                self.logger.info(f"Migrated legacy report {report_id} to reports with number {report_number}")
        except Exception as e:
            self.logger.warning(f"Error during legacy report migration: {e}")

    def get_patient_history(self, patient_id: str) -> List[Dict[str, Any]]:
        """Queries database records to pull scan and severity history for a patient.

        Args:
            patient_id: Patient ID.

        Returns:
            A list of dictionary records containing diagnostic details.
        """
        conn = self._get_connection()
        query = """
        SELECT
            p.name, p.age, p.gender,
            s.scan_date, s.ref_physician, s.image_path,
            pr.predicted_class, pr.confidence_score, pr.tumor_area_mm2, pr.rule_based_severity, pr.created_at,
            cr.pdf_path, cr.json_path, cr.mask_path, cr.overlay_path
        FROM patients p
        JOIN mri_scans s ON p.patient_id = s.patient_id
        JOIN predictions pr ON s.id = pr.scan_id
        JOIN clinical_reports cr ON pr.id = cr.prediction_id
        WHERE p.patient_id = ?
        ORDER BY pr.created_at DESC;
        """
        try:
            cursor = conn.cursor()
            cursor.execute(query, (patient_id,))
            rows = cursor.fetchall()

            try:
                from security.infrastructure.encryption_service import PIIEncryptionService
                encryption_service = PIIEncryptionService()
            except Exception:
                encryption_service = None

            results = []
            for row in rows:
                row_dict = dict(row)
                for field in ["name", "age", "gender"]:
                    val = row_dict.get(field)
                    if val is not None:
                        is_enc = str(val).startswith("enc:v1:")
                        if is_enc:
                            if encryption_service is None:
                                decrypted_val = f"Encrypted {field.capitalize()}"
                            else:
                                try:
                                    decrypted_val = encryption_service.decrypt(val)
                                except Exception:
                                    decrypted_val = f"Encrypted {field.capitalize()}"
                            if field == "age" and decrypted_val is not None and not str(decrypted_val).startswith("Encrypted"):
                                try:
                                    decrypted_val = int(decrypted_val)
                                except ValueError:
                                    pass
                            row_dict[field] = decrypted_val
                        else:
                            # Parse age integer in plaintext records
                            if field == "age" and val is not None:
                                try:
                                    row_dict[field] = int(val)
                                except ValueError:
                                    pass
                results.append(row_dict)
            return results
        except Exception as e:
            self.logger.error(f"Failed to query history for patient {patient_id}: {e}")
            raise e
        finally:
            conn.close()

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Runs dashboard analytical aggregations on scan metrics.

        Returns:
            A dictionary containing counts and distributions.
        """
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # 1. Total Patients & Scans
            cursor.execute("SELECT COUNT(*) FROM patients;")
            total_patients = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM mri_scans;")
            total_scans = cursor.fetchone()[0]

            # 2. Diagnosis Distribution
            cursor.execute("""
            SELECT predicted_class, COUNT(*) as cnt
            FROM predictions
            GROUP BY predicted_class;
            """)
            diag_rows = cursor.fetchall()
            diag_dist = {row['predicted_class']: row['cnt'] for row in diag_rows}

            # 3. Severity Distribution
            cursor.execute("""
            SELECT rule_based_severity, COUNT(*) as cnt
            FROM predictions
            GROUP BY rule_based_severity;
            """)
            sev_rows = cursor.fetchall()
            sev_dist = {row['rule_based_severity']: row['cnt'] for row in sev_rows}

            # 4. Average Tumor Area by Class (for tumors with pixel count > 0)
            cursor.execute("""
            SELECT predicted_class, AVG(tumor_area_mm2) as avg_area
            FROM predictions
            WHERE tumor_pixel_count > 0
            GROUP BY predicted_class;
            """)
            area_rows = cursor.fetchall()
            avg_area = {row['predicted_class']: round(row['avg_area'], 2) for row in area_rows}

            return {
                "total_patients": total_patients,
                "total_scans": total_scans,
                "classification_distribution": diag_dist,
                "severity_distribution": sev_dist,
                "average_tumor_area_mm2": avg_area,
            }
        except Exception as e:
            self.logger.error(f"Failed to fetch database analytics: {e}")
            raise e
        finally:
            conn.close()

    def save_validation_scorecard(
        self,
        file_hash: str,
        p_hash: str,
        is_valid: bool,
        scorecard_json: str,
        prediction_id: Optional[int] = None
    ) -> None:
        """Persists validation scorecard findings and perceptual hash references."""
        conn = self._get_connection()
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        sql = """
        INSERT INTO mri_scan_validation (
            prediction_id, file_hash, p_hash, is_valid, scorecard_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_hash) DO UPDATE SET
            prediction_id=coalesce(excluded.prediction_id, prediction_id),
            is_valid=excluded.is_valid,
            scorecard_json=excluded.scorecard_json;
        """
        try:
            with conn:
                conn.execute(sql, (
                    prediction_id,
                    file_hash,
                    p_hash,
                    1 if is_valid else 0,
                    scorecard_json,
                    now_str
                ))
            self.logger.info("MRI scan validation scorecard saved successfully.")
        except Exception as e:
            self.logger.error(f"Failed to save validation scorecard: {e}")
            raise e
        finally:
            conn.close()

    def find_duplicate_scan(
        self,
        file_hash: str,
        p_hash: str
    ) -> Optional[dict]:
        """Performs cryptographic and perceptual hashing lookup to identify duplicates."""
        conn = self._get_connection()

        # 1. First, check direct cryptographic SHA256 match
        crypto_query = """
        SELECT
            v.file_hash,
            p.patient_id,
            s.scan_date
        FROM mri_scan_validation v
        JOIN predictions pr ON v.prediction_id = pr.id
        JOIN mri_scans s ON pr.scan_id = s.id
        JOIN patients p ON s.patient_id = p.patient_id
        WHERE v.file_hash = ?;
        """
        try:
            cursor = conn.cursor()
            cursor.execute(crypto_query, (file_hash,))
            row = cursor.fetchone()
            if row:
                return {
                    "type": "cryptographic",
                    "hash": row["file_hash"],
                    "patient_id": row["patient_id"],
                    "scan_date": row["scan_date"]
                }

            # 2. Check perceptual hash matching with hamming distance threshold <= 2 bits
            perceptual_query = """
            SELECT
                v.file_hash,
                v.p_hash,
                p.patient_id,
                s.scan_date
            FROM mri_scan_validation v
            JOIN predictions pr ON v.prediction_id = pr.id
            JOIN mri_scans s ON pr.scan_id = s.id
            JOIN patients p ON s.patient_id = p.patient_id
            WHERE v.is_valid = 1;
            """
            cursor.execute(perceptual_query)
            rows = cursor.fetchall()

            # Helper to calculate hamming distance using native int.bit_count()
            p_int = None
            p_len = len(p_hash) if p_hash else 0
            if p_hash:
                try:
                    p_int = int(p_hash, 16)
                except ValueError:
                    p_int = None

            if p_int is not None:
                for row in rows:
                    db_phash = row["p_hash"]
                    if not db_phash or len(db_phash) != p_len:
                        continue
                    try:
                        dist = (int(db_phash, 16) ^ p_int).bit_count()
                    except ValueError:
                        continue
                    if dist <= 2:  # Extremely high similarity threshold
                        return {
                            "type": "perceptual",
                            "hash": row["file_hash"],
                            "patient_id": row["patient_id"],
                            "scan_date": row["scan_date"],
                            "hamming_distance": dist
                        }
            return None
        except Exception as e:
            self.logger.error(f"Failed to query database for duplicates: {e}")
            raise e
        finally:
            conn.close()

    def save_audit_log(self, entry: Dict[str, Any]) -> None:
        """Persists a telemetry audit record log in SQLite database."""
        conn = self._get_connection()
        sql = """
        INSERT INTO ai_audit_logs (
            prediction_id, timestamp, user_id, patient_id, model_version_cls,
            model_version_seg, runtime_sec, gpu_active, cpu_threads, warnings_json,
            errors_json, report_status, database_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        try:
            with conn:
                conn.execute(sql, (
                    entry.get("prediction_id"),
                    entry["timestamp"],
                    entry["user_id"],
                    entry["patient_id"],
                    entry["model_version_cls"],
                    entry["model_version_seg"],
                    entry["runtime_sec"],
                    entry["gpu_active"],
                    entry["cpu_threads"],
                    entry["warnings_json"],
                    entry["errors_json"],
                    entry["report_status"],
                    entry["database_status"]
                ))
            self.logger.info("AI Audit Log record saved successfully.")
        except Exception as e:
            self.logger.error(f"Failed to insert AI Audit Log record: {e}")
            raise e
        finally:
            conn.close()

    def get_health_telemetry(self) -> Dict[str, Any]:
        """Queries SQLite database to compile historical AI health, pipeline metrics and analytics statistics."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()

            # 1. Total predictions count
            cursor.execute("SELECT COUNT(*) FROM predictions;")
            total_predictions = cursor.fetchone()[0]

            # 2. Average confidence score
            cursor.execute("SELECT AVG(confidence_score) FROM predictions;")
            row = cursor.fetchone()
            avg_confidence = row[0] if row[0] is not None else 0.0

            # 3. Average runtime (from audit logs)
            cursor.execute("SELECT AVG(runtime_sec) FROM ai_audit_logs;")
            row = cursor.fetchone()
            avg_runtime = row[0] if row[0] is not None else 0.0

            # 4. Duplicate upload counts
            cursor.execute("SELECT COUNT(*) FROM mri_scan_validation WHERE is_valid = 0 AND scorecard_json LIKE '%Duplicate scan detected%';")
            duplicate_uploads = cursor.fetchone()[0]

            # 5. Database health (returns number of tables, size estimation)
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [r["name"] for r in cursor.fetchall()]
            db_healthy = "clinical_reports" in tables and "predictions" in tables

            # 6. Diagnosis Distribution for charts
            cursor.execute("SELECT predicted_class, COUNT(*) as cnt FROM predictions GROUP BY predicted_class;")
            diag_rows = cursor.fetchall()
            diag_dist = {r["predicted_class"]: r["cnt"] for r in diag_rows}

            # 7. Average tumor area
            cursor.execute("SELECT AVG(tumor_area_mm2) FROM predictions WHERE tumor_pixel_count > 0;")
            row = cursor.fetchone()
            avg_tumor_area = row[0] if row[0] is not None else 0.0

            # 8. Avg Grad-CAM Overlap
            cursor.execute("SELECT AVG(xai_overlap_percentage) FROM clinical_reports WHERE xai_overlap_percentage IS NOT NULL;")
            row = cursor.fetchone()
            avg_xai_overlap = row[0] if row[0] is not None else 0.0

            # Phase I4 uncertainty aggregates
            try:
                cursor.execute("SELECT AVG(predictive_entropy) FROM predictions WHERE predictive_entropy IS NOT NULL;")
                row = cursor.fetchone()
                avg_predictive_entropy = row[0] if row[0] is not None else 0.0

                cursor.execute("SELECT COUNT(*) FROM predictions WHERE requires_review = 1;")
                total_reviews_recommended = cursor.fetchone()[0]

                review_rate = total_reviews_recommended / total_predictions if total_predictions > 0 else 0.0
            except Exception:
                avg_predictive_entropy = 0.0
                total_reviews_recommended = 0
                review_rate = 0.0

            # 9. Active XAI methods count
            cursor.execute("SELECT xai_method, COUNT(*) as cnt FROM clinical_reports WHERE xai_method IS NOT NULL GROUP BY xai_method;")
            xai_rows = cursor.fetchall()
            xai_methods = {r["xai_method"]: r["cnt"] for r in xai_rows}

            # 10. HTTP Request Telemetry aggregates
            try:
                cursor.execute("SELECT COUNT(*) FROM http_request_telemetry;")
                total_http_requests = cursor.fetchone()[0]
                cursor.execute("SELECT AVG(duration_ms) FROM http_request_telemetry;")
                row = cursor.fetchone()
                avg_http_latency_ms = row[0] if row[0] is not None else 0.0
            except Exception:
                total_http_requests = 0
                avg_http_latency_ms = 0.0

            # HTTP error rate (status_code >= 500 / total_http_requests)
            try:
                cursor.execute("SELECT COUNT(*) FROM http_request_telemetry WHERE status_code >= 500;")
                failed_http = cursor.fetchone()[0]
                http_error_rate = failed_http / total_http_requests if total_http_requests > 0 else 0.0
            except Exception:
                http_error_rate = 0.0

            # Fetch HTTP request latencies for percentiles
            http_latencies = []
            try:
                cursor.execute("SELECT duration_ms FROM http_request_telemetry WHERE duration_ms IS NOT NULL ORDER BY timestamp DESC LIMIT 10000;")
                http_latencies = [r[0] for r in cursor.fetchall()]
            except Exception:
                pass

            http_p50 = SQLitePersistenceRepository.calculate_percentile(http_latencies, 50.0)
            http_p95 = SQLitePersistenceRepository.calculate_percentile(http_latencies, 95.0)
            http_p99 = SQLitePersistenceRepository.calculate_percentile(http_latencies, 99.0)

            # 11. Batch Performance Telemetry aggregates
            try:
                cursor.execute("SELECT COUNT(*) FROM batch_performance_telemetry;")
                total_batches = cursor.fetchone()[0]
                cursor.execute("SELECT AVG(total_duration_ms) FROM batch_performance_telemetry;")
                row = cursor.fetchone()
                avg_batch_latency_ms = row[0] if row[0] is not None else 0.0
                cursor.execute("SELECT SUM(total_items) FROM batch_performance_telemetry;")
                row = cursor.fetchone()
                total_batch_items = row[0] if row[0] is not None else 0
            except Exception:
                total_batches = 0
                avg_batch_latency_ms = 0.0
                total_batch_items = 0

            # Batch items error rate (failed_items / total_items)
            try:
                cursor.execute("SELECT SUM(failed_items), SUM(total_items) FROM batch_performance_telemetry;")
                row = cursor.fetchone()
                sum_failed = row[0] if row[0] is not None else 0
                sum_total = row[1] if row[1] is not None else 0
                batch_error_rate = sum_failed / sum_total if sum_total > 0 else 0.0
            except Exception:
                batch_error_rate = 0.0

            # Fetch Batch total durations for percentiles
            batch_durations = []
            try:
                cursor.execute("SELECT total_duration_ms FROM batch_performance_telemetry WHERE total_duration_ms IS NOT NULL ORDER BY timestamp DESC LIMIT 10000;")
                batch_durations = [r[0] for r in cursor.fetchall()]
            except Exception:
                pass

            batch_p50 = SQLitePersistenceRepository.calculate_percentile(batch_durations, 50.0)
            batch_p95 = SQLitePersistenceRepository.calculate_percentile(batch_durations, 95.0)
            batch_p99 = SQLitePersistenceRepository.calculate_percentile(batch_durations, 99.0)

            # Fetch active model details for percentiles/admin audit
            active_cls = None
            active_seg = None
            try:
                cursor.execute("""
                    SELECT model_name, architecture, model_version, checkpoint_sha256
                    FROM model_provenance
                    WHERE model_type = 'CLASSIFICATION' AND is_active = 1
                    ORDER BY loaded_at DESC LIMIT 1;
                """)
                row = cursor.fetchone()
                if row:
                    active_cls = {
                        "model_name": row[0],
                        "architecture": row[1],
                        "model_version": row[2],
                        "checkpoint_sha256": row[3]
                    }

                cursor.execute("""
                    SELECT model_name, architecture, model_version, checkpoint_sha256
                    FROM model_provenance
                    WHERE model_type = 'SEGMENTATION' AND is_active = 1
                    ORDER BY loaded_at DESC LIMIT 1;
                """)
                row = cursor.fetchone()
                if row:
                    active_seg = {
                        "model_name": row[0],
                        "architecture": row[1],
                        "model_version": row[2],
                        "checkpoint_sha256": row[3]
                    }
            except Exception:
                pass

            return {
                "total_predictions": total_predictions,
                "avg_confidence": avg_confidence,
                "avg_runtime": avg_runtime,
                "duplicate_uploads": duplicate_uploads,
                "db_healthy": db_healthy,
                "tables_count": len(tables),
                "diagnosis_distribution": diag_dist,
                "avg_tumor_area": avg_tumor_area,
                "avg_xai_overlap": avg_xai_overlap,
                "avg_predictive_entropy": avg_predictive_entropy,
                "total_reviews_recommended": total_reviews_recommended,
                "review_rate": review_rate,
                "xai_methods": xai_methods,
                "total_http_requests": total_http_requests,
                "avg_http_latency_ms": avg_http_latency_ms,
                "http_error_rate": http_error_rate,
                "total_batches": total_batches,
                "avg_batch_latency_ms": avg_batch_latency_ms,
                "total_batch_items": total_batch_items,
                "batch_error_rate": batch_error_rate,
                "http_p50_latency_ms": http_p50,
                "http_p95_latency_ms": http_p95,
                "http_p99_latency_ms": http_p99,
                "batch_p50_latency_ms": batch_p50,
                "batch_p95_latency_ms": batch_p95,
                "batch_p99_latency_ms": batch_p99,
                "active_classification_model": active_cls,
                "active_segmentation_model": active_seg
            }
        except Exception as e:
            self.logger.error(f"Failed to query health telemetry: {e}")
            return {
                "total_predictions": 0,
                "avg_confidence": 0.0,
                "avg_runtime": 0.0,
                "duplicate_uploads": 0,
                "db_healthy": False,
                "tables_count": 0,
                "diagnosis_distribution": {},
                "avg_tumor_area": 0.0,
                "avg_xai_overlap": 0.0,
                "avg_predictive_entropy": 0.0,
                "total_reviews_recommended": 0,
                "review_rate": 0.0,
                "xai_methods": {},
                "total_http_requests": 0,
                "avg_http_latency_ms": 0.0,
                "http_error_rate": 0.0,
                "total_batches": 0,
                "avg_batch_latency_ms": 0.0,
                "total_batch_items": 0,
                "batch_error_rate": 0.0,
                "http_p50_latency_ms": None,
                "http_p95_latency_ms": None,
                "http_p99_latency_ms": None,
                "batch_p50_latency_ms": None,
                "batch_p95_latency_ms": None,
                "batch_p99_latency_ms": None,
                "active_classification_model": None,
                "active_segmentation_model": None
            }
        finally:
            conn.close()

    def get_monitoring_trends(self, days: int = 30) -> Dict[str, List[Dict[str, Any]]]:
        """Queries and groups HTTP requests and batches daily via SQLite-side aggregation."""
        import datetime
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Calculate time threshold
        cutoff_date = (datetime.datetime.utcnow() - datetime.timedelta(days=days)).isoformat()

        http_trends = []
        batch_trends = []

        try:
            # Query 1: HTTP aggregates grouped by date
            cursor.execute("""
                SELECT
                    strftime('%Y-%m-%d', timestamp) as period,
                    COUNT(*) as request_count,
                    AVG(duration_ms) as average_latency_ms
                FROM http_request_telemetry
                WHERE timestamp >= ?
                GROUP BY period
                ORDER BY period ASC
                LIMIT ?;
            """, (cutoff_date, days))
            for row in cursor.fetchall():
                http_trends.append({
                    "period": row["period"],
                    "request_count": row["request_count"],
                    "average_latency_ms": float(row["average_latency_ms"]) if row["average_latency_ms"] is not None else 0.0
                })

            # Query 2: Batch aggregates grouped by date
            cursor.execute("""
                SELECT
                    strftime('%Y-%m-%d', timestamp) as period,
                    COUNT(*) as batch_count,
                    AVG(total_duration_ms) as average_duration_ms
                FROM batch_performance_telemetry
                WHERE timestamp >= ?
                GROUP BY period
                ORDER BY period ASC
                LIMIT ?;
            """, (cutoff_date, days))
            for row in cursor.fetchall():
                batch_trends.append({
                    "period": row["period"],
                    "batch_count": row["batch_count"],
                    "average_duration_ms": float(row["average_duration_ms"]) if row["average_duration_ms"] is not None else 0.0
                })
        except Exception as e:
            self.logger.error(f"Failed to query monitoring trends: {e}")
        finally:
            conn.close()

        return {
            "http": http_trends,
            "batch": batch_trends
        }

    def save_timeline_trace(self, prediction_id: int, timeline_data: Dict[str, float]) -> None:
        """Persists the latency timeline traces for a prediction run."""
        import json
        import datetime
        conn = self._get_connection()
        sql = "INSERT OR REPLACE INTO timeline_traces (prediction_id, trace_json, created_at) VALUES (?, ?, ?);"
        try:
            with conn:
                conn.execute(sql, (prediction_id, json.dumps(timeline_data), datetime.datetime.now().isoformat()))
            self.logger.info(f"Timeline trace saved for prediction ID: {prediction_id}")
        except Exception as e:
            self.logger.error(f"Failed to save timeline trace: {e}")
        finally:
            conn.close()

    def get_timeline_trace(self, prediction_id: int) -> Optional[Dict[str, float]]:
        """Loads execution timelines for a given prediction ID."""
        import json
        conn = self._get_connection()
        sql = "SELECT trace_json FROM timeline_traces WHERE prediction_id = ?;"
        try:
            row = conn.execute(sql, (prediction_id,)).fetchone()
            if row:
                return json.loads(row["trace_json"])
            return None
        except Exception as e:
            self.logger.error(f"Failed to retrieve timeline trace: {e}")
            return None
        finally:
            conn.close()

    def save_http_request_telemetry(self, timestamp: str, duration_ms: float, method: str, route: str, status_code: int) -> None:
        """Persists HTTP request performance telemetry safely in SQLite database."""
        conn = self._get_connection()
        sql = """
        INSERT INTO http_request_telemetry (timestamp, duration_ms, method, route, status_code)
        VALUES (?, ?, ?, ?, ?);
        """
        try:
            with conn:
                conn.execute(sql, (timestamp, duration_ms, method.upper(), route, status_code))
        except Exception as e:
            self.logger.error(f"Failed to save HTTP request telemetry: {e}")
        finally:
            conn.close()

    def save_batch_performance_telemetry(self, batch_id: str, timestamp: str, total_items: int, successful_items: int, failed_items: int, total_duration_ms: float, average_item_duration_ms: float) -> None:
        """Persists batch performance telemetry safely in SQLite database with idempotency checks."""
        conn = self._get_connection()
        sql = """
        INSERT OR IGNORE INTO batch_performance_telemetry (batch_id, timestamp, total_items, successful_items, failed_items, total_duration_ms, average_item_duration_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?);
        """
        try:
            with conn:
                conn.execute(sql, (batch_id, timestamp, total_items, successful_items, failed_items, total_duration_ms, average_item_duration_ms))
        except Exception as e:
            self.logger.error(f"Failed to save batch performance telemetry: {e}")
        finally:
            conn.close()

    @staticmethod
    def calculate_percentile(values: list, percentile: float) -> Optional[float]:
        """Calculates the percentile of a list of numeric values using linear interpolation."""
        clean_vals = []
        for val in values:
            if val is None:
                continue
            try:
                f_val = float(val)
                import math
                if not math.isnan(f_val) and not math.isinf(f_val):
                    clean_vals.append(f_val)
            except (ValueError, TypeError):
                continue

        if not clean_vals:
            return None

        sorted_vals = sorted(clean_vals)
        n = len(sorted_vals)
        if n == 1:
            return float(sorted_vals[0])

        idx_float = (n - 1) * (percentile / 100.0)
        idx_low = int(idx_float)
        idx_high = min(idx_low + 1, n - 1)
        weight = idx_float - idx_low
        return float(sorted_vals[idx_low] * (1.0 - weight) + sorted_vals[idx_high] * weight)

    def register_model_provenance(
        self,
        model_type: str,
        model_name: str,
        architecture: str,
        model_version: str,
        checkpoint_identifier: str,
        checkpoint_sha256: str,
        device: str,
        loaded_at: str
    ) -> int:
        """Registers a model provenance record in the database idempotently and returns its ID."""
        if not isinstance(checkpoint_sha256, str):
            raise ValueError("checkpoint_sha256 must be a string")
        if not checkpoint_sha256:
            raise ValueError("checkpoint_sha256 cannot be empty")

        checkpoint_sha256_normalized = checkpoint_sha256.strip().lower()
        if len(checkpoint_sha256_normalized) != 64:
            raise ValueError(f"checkpoint_sha256 must be exactly 64 characters long, got {len(checkpoint_sha256_normalized)}")
        if not all(c in "0123456789abcdef" for c in checkpoint_sha256_normalized):
            raise ValueError("checkpoint_sha256 must contain only hexadecimal characters")

        checkpoint_sha256 = checkpoint_sha256_normalized
        conn = self._get_connection()
        try:
            # Idempotence check
            query = """
            SELECT id FROM model_provenance
            WHERE model_type = ? AND model_name = ? AND architecture = ? AND model_version = ?
              AND checkpoint_identifier = ? AND checkpoint_sha256 = ? AND device = ?;
            """
            cursor = conn.execute(query, (
                model_type, model_name, architecture, model_version,
                checkpoint_identifier, checkpoint_sha256, device
            ))
            row = cursor.fetchone()
            if row:
                return row[0]

            # Register new
            sql = """
            INSERT INTO model_provenance (
                model_type, model_name, architecture, model_version,
                checkpoint_identifier, checkpoint_sha256, device, loaded_at, created_at, is_active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1);
            """
            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with conn:
                res = conn.execute(sql, (
                    model_type, model_name, architecture, model_version,
                    checkpoint_identifier, checkpoint_sha256, device, loaded_at, now_str
                ))
                return res.lastrowid
        except Exception as e:
            self.logger.error(f"Failed to register model provenance: {e}")
            raise e
        finally:
            conn.close()

    def get_model_provenance(self, provenance_id: int) -> Optional[Dict[str, Any]]:
        """Loads a model provenance record by its ID."""
        conn = self._get_connection()
        conn.row_factory = sqlite3.Row
        sql = "SELECT * FROM model_provenance WHERE id = ?;"
        try:
            row = conn.execute(sql, (provenance_id,)).fetchone()
            if row:
                return dict(row)
            return None
        except Exception as e:
            self.logger.error(f"Failed to retrieve model provenance for ID {provenance_id}: {e}")
            return None
        finally:
            conn.close()

    def save_segmentation_review(
        self,
        scan_id: int,
        patient_id: str,
        reviewer_id: int,
        prediction_id: int,
        review_status: str,
        encrypted_comment: Optional[str]
    ) -> Dict[str, Any]:
        """Saves or updates a clinician segmentation review in the database."""
        conn = self._get_connection()
        now_str = datetime.datetime.utcnow().isoformat()
        try:
            with conn:
                sql = """
                INSERT INTO segmentation_reviews (
                    scan_id, patient_id, reviewer_id, prediction_id, review_status, encrypted_comment, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scan_id, reviewer_id) DO UPDATE SET
                    review_status=excluded.review_status,
                    encrypted_comment=excluded.encrypted_comment,
                    updated_at=excluded.updated_at;
                """
                conn.execute(sql, (
                    scan_id, patient_id, reviewer_id, prediction_id, review_status, encrypted_comment, now_str, now_str
                ))

                row = conn.execute(
                    "SELECT * FROM segmentation_reviews WHERE scan_id = ? AND reviewer_id = ?;",
                    (scan_id, reviewer_id)
                ).fetchone()
                return dict(row)
        except Exception as e:
            self.logger.error(f"Failed to save segmentation review for scan {scan_id} and reviewer {reviewer_id}: {e}")
            raise e
        finally:
            conn.close()

    def get_segmentation_review(self, scan_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves the clinical segmentation review for a given MRI scan."""
        conn = self._get_connection()
        try:
            sql = """
            SELECT r.*, u.full_name as reviewer_name, u.email as reviewer_email
            FROM segmentation_reviews r
            JOIN users u ON r.reviewer_id = u.id
            WHERE r.scan_id = ?;
            """
            row = conn.execute(sql, (scan_id,)).fetchone()
            if row:
                return dict(row)
            return None
        except Exception as e:
            self.logger.error(f"Failed to fetch segmentation review for scan {scan_id}: {e}")
            return None
        finally:
            conn.close()
