import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_api
import run_dashboard
from clinical_reporting.application.scheduler import EmailRetryScheduler


class TestDbIsolationLifecycle(unittest.TestCase):
    """Regression tests for DB_PATH consistency in run_dashboard and shutdown safety in run_api."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.temp_db = os.path.join(self.tmpdir.name, "lifecycle_isolated.db")
        self._orig_instance = EmailRetryScheduler._instance
        EmailRetryScheduler._instance = None

    def tearDown(self):
        if EmailRetryScheduler._instance is not None:
            try:
                EmailRetryScheduler._instance.stop()
            except Exception:
                pass
        EmailRetryScheduler._instance = self._orig_instance
        self.tmpdir.cleanup()

    def test_flask_uses_db_path_env_when_cli_flag_omitted(self):
        with patch.dict(os.environ, {"DB_PATH": self.temp_db}):
            with patch.object(sys, "argv", ["run_dashboard.py"]):
                args = run_dashboard.parse_args()
                self.assertEqual(args.db_path, self.temp_db)

    def test_explicit_cli_db_path_overrides_env(self):
        explicit_db = os.path.join(self.tmpdir.name, "explicit.db")
        with patch.dict(os.environ, {"DB_PATH": self.temp_db}):
            with patch.object(sys, "argv", ["run_dashboard.py", "--db-path", explicit_db]):
                args = run_dashboard.parse_args()
                self.assertEqual(args.db_path, explicit_db)

    def test_api_shutdown_does_not_instantiate_scheduler_when_none(self):
        self.assertIsNone(EmailRetryScheduler._instance)
        run_api.on_shutdown()
        self.assertIsNone(EmailRetryScheduler._instance)

    def test_api_shutdown_stops_existing_scheduler(self):
        sched = EmailRetryScheduler(db_path=self.temp_db, poll_interval=0.2)
        with patch.object(sched, "stop", wraps=sched.stop) as mock_stop:
            run_api.on_shutdown()
            mock_stop.assert_called_once()

    def test_temp_db_path_consistent_across_startup_and_shutdown(self):
        with patch.dict(os.environ, {"DB_PATH": self.temp_db}):
            with patch("run_api.initialize_api_models") as mock_init_models:
                run_api.on_startup()
                mock_init_models.assert_called_once()
                self.assertIsNotNone(EmailRetryScheduler._instance)
                self.assertEqual(EmailRetryScheduler._instance.db_path, self.temp_db)
                run_api.on_shutdown()
                self.assertIsNone(EmailRetryScheduler._instance._thread)


if __name__ == "__main__":
    unittest.main()
