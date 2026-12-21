import os
import tempfile
import pytest


@pytest.fixture(scope="session", autouse=True)
def isolate_pytest_session_db():
    """Ensure pytest never reads or writes the live outputs/clinical_reports.db."""
    with tempfile.TemporaryDirectory(prefix="aurascan_pytest_db_") as tmpdir:
        session_db = os.path.join(tmpdir, "pytest_session.db")
        prev_db_env = os.environ.get("DB_PATH")
        os.environ["DB_PATH"] = session_db
        try:
            from api.infrastructure import routes as api_routes
            from api.routes import auth_routes
            api_routes.DEFAULT_DB_PATH = session_db
            auth_routes.DEFAULT_DB_PATH = session_db
        except ImportError:
            pass

        yield session_db

        if prev_db_env is not None and os.path.basename(prev_db_env) != "clinical_reports.db":
            os.environ["DB_PATH"] = prev_db_env
        elif "DB_PATH" in os.environ:
            del os.environ["DB_PATH"]


@pytest.fixture(autouse=True)
def manage_auto_assign_env(request):
    """Autouse fixture to set/unset DISABLE_TEST_AUTO_ASSIGN based on the test module name to prevent environment leakage."""
    module_name = request.module.__name__

    # Check if the test module requires doctor auto-assignment to be disabled
    should_disable = (
        "test_h3" in module_name or
        "test_h4" in module_name or
        "test_h5" in module_name or
        "test_mri_annotations" in module_name or
        "test_clinician_notes" in module_name
    )

    original_val = os.environ.get("DISABLE_TEST_AUTO_ASSIGN")

    if should_disable:
        os.environ["DISABLE_TEST_AUTO_ASSIGN"] = "1"
    else:
        if "DISABLE_TEST_AUTO_ASSIGN" in os.environ:
            del os.environ["DISABLE_TEST_AUTO_ASSIGN"]

    yield

    # Restore environment variable after test
    if original_val is not None:
        os.environ["DISABLE_TEST_AUTO_ASSIGN"] = original_val
    else:
        if "DISABLE_TEST_AUTO_ASSIGN" in os.environ:
            del os.environ["DISABLE_TEST_AUTO_ASSIGN"]


@pytest.fixture(autouse=True)
def clean_db_path_env(request, isolate_pytest_session_db):
    """Autouse fixture to prevent leaked DB_PATH pointing to live clinical_reports.db,
    and dynamically propagate self.db_path to os.environ['DB_PATH'] and route configurations."""
    session_db = isolate_pytest_session_db
    instance = request.instance
    if instance and hasattr(instance, "setUp"):
        original_setup = instance.setUp

        def wrapped_setup(*args, **kwargs):
            original_setup(*args, **kwargs)
            db_path = getattr(instance, "db_path", None)
            if db_path and os.path.basename(db_path) != "clinical_reports.db":
                os.environ["DB_PATH"] = db_path
                try:
                    from api.infrastructure import routes as api_routes
                    from api.routes import auth_routes
                    api_routes.DEFAULT_DB_PATH = db_path
                    auth_routes.DEFAULT_DB_PATH = db_path
                except ImportError:
                    pass

        instance.setUp = wrapped_setup

    cur_db = os.environ.get("DB_PATH")
    if not cur_db or os.path.basename(cur_db) == "clinical_reports.db":
        os.environ["DB_PATH"] = session_db

    yield

    # Restore session temp DB after tearDown() in case a test reset DEFAULT_DB_PATH
    os.environ["DB_PATH"] = session_db
    try:
        from api.infrastructure import routes as api_routes
        from api.routes import auth_routes
        api_routes.DEFAULT_DB_PATH = session_db
        auth_routes.DEFAULT_DB_PATH = session_db
    except ImportError:
        pass
