import pytest


@pytest.fixture(autouse=True)
def app_home(tmp_path, monkeypatch):
    """Every test gets its own empty application folder; the user's real one is never touched."""
    monkeypatch.setenv("JBVBS_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def store(app_home):
    from jbvbs.core.store import Store

    s = Store()
    yield s
    s.close()
