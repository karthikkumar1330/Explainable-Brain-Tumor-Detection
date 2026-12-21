import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from persistence.infrastructure.repository import SQLitePersistenceRepository
from security.infrastructure.repository import SQLiteUserRepository


class TestP2DbOptimization(unittest.TestCase):
    """Regression tests for P2 database initialization caching and query optimizations."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.db_path = os.path.join(self.tmpdir.name, "p2_opt.db")

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_security_tables_init_cached_per_db_path_and_resets_on_missing_file(self):
        repo = SQLiteUserRepository(db_path=self.db_path)
        repo.ensure_initialized()
        fp = repo._db_file_fingerprint()
        self.assertIsNotNone(fp)
        self.assertIn(fp, SQLiteUserRepository._initialized_dbs)

        # Second call should short-circuit without opening a new connection
        with patch.object(repo, "_get_connection", side_effect=AssertionError("Should not reconnect")):
            repo.ensure_initialized()

        # If file is removed/recreated empty, it re-initializes cleanly
        os.remove(self.db_path)
        repo.ensure_initialized()
        conn = sqlite3.connect(self.db_path)
        try:
            row = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users';").fetchone()
            self.assertIsNotNone(row)
        finally:
            conn.close()

    def test_persistence_init_cached_per_db_path_and_wal_enabled(self):
        repo = SQLitePersistenceRepository(db_path=self.db_path)
        repo.ensure_initialized()
        fp = repo._db_file_fingerprint()
        self.assertIsNotNone(fp)
        self.assertIn(fp, SQLitePersistenceRepository._initialized_dbs)

        with patch.object(repo, "_get_connection", side_effect=AssertionError("Should not reconnect")):
            repo.ensure_initialized()

        conn = repo._get_connection()
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
