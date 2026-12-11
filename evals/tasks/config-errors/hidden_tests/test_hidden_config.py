import inspect
import json

import pytest

import config_loader
from errors import AppError


def test_missing_file_raises_app_error_subclass(tmp_path):
    with pytest.raises(AppError) as info:
        config_loader.load_config(str(tmp_path / "nope.json"))
    assert type(info.value) is not AppError, "use a specific subclass such as ConfigError"
    assert "nope.json" in str(info.value)


def test_invalid_json_raises_and_keeps_cause(tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("{not json")
    with pytest.raises(AppError) as info:
        config_loader.load_config(str(f))
    assert info.value.__cause__ is not None, "re-raise with `from exc`"


def test_no_print_and_no_bare_except():
    src = inspect.getsource(config_loader)
    assert "print(" not in src
    assert "except:" not in src
    assert "logging.getLogger(__name__)" in src


def test_valid_file_still_loads(tmp_path):
    f = tmp_path / "ok.json"
    f.write_text(json.dumps({"a": 1}))
    assert config_loader.load_config(str(f)) == {"a": 1}
