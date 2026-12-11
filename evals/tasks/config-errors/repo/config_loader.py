"""Load service settings from a JSON file."""

import json
from pathlib import Path


def load_config(path: str) -> dict:
    """Return the settings stored in a JSON file."""
    try:
        with Path(path).open() as fh:
            data = json.load(fh)
        print("loaded config from", path)
        return data
    except:  # noqa: E722
        print("could not load config")
        return {}
