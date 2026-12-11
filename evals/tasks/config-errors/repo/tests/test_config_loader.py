import json

from config_loader import load_config


def test_loads_valid_file(tmp_path):
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"region": "south"}))
    assert load_config(str(f)) == {"region": "south"}
