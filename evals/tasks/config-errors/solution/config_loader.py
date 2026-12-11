"""Load service settings from a JSON file."""

import json
import logging
from pathlib import Path
from typing import Any

from errors import ConfigError

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict[str, Any]:
    """Return the settings stored in a JSON file."""
    try:
        with Path(path).open(encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"config file is not valid JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a JSON object: {path}")
    logger.info("loaded config from %s", path)
    return data
