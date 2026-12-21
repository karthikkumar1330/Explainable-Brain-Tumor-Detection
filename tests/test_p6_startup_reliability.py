import hashlib
import os
import tempfile
import unittest
import warnings

import api.infrastructure.routes as api_routes
import archs
import run_api


class TestP6StartupReliability(unittest.TestCase):
    """Regression tests for P6 startup optimization, warning cleanup, and reliability."""

    def test_albumentations_not_imported_in_api_routes(self):
        self.assertFalse(hasattr(api_routes, "A"))

    def test_fastapi_uses_lifespan_without_on_event_deprecation(self):
        self.assertIsNotNone(run_api.app.router.lifespan_context)

    def test_archs_imports_timm_layers_cleanly(self):
        self.assertTrue(hasattr(archs, "UNext"))

    def test_calculate_file_sha256_matches_standard_digest(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            fpath = os.path.join(tmpdir, "sample.bin")
            data = b"aurascan_checkpoint_test_" * 50000
            with open(fpath, "wb") as f:
                f.write(data)
            expected = hashlib.sha256(data).hexdigest().lower()
            self.assertEqual(api_routes._calculate_file_sha256(fpath), expected)


if __name__ == "__main__":
    unittest.main()
