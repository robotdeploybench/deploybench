import pytest

from deploybench.runtimes.channel import worker_script


@pytest.mark.parametrize("name", ["pi05", "lingbot", "groot", "open_track"])
def test_bundled_worker(name):
    path = worker_script(name)
    assert path.is_file() and path.name == f"{name}.py"
    assert path.parent.name == "workers"


@pytest.mark.parametrize("name", ["missing", "__init__", "../channel"])
def test_invalid_worker(name):
    with pytest.raises(ValueError, match="Unknown worker"):
        worker_script(name)
