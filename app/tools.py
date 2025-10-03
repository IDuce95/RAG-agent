import tomli
from pathlib import Path
from typing import Any


def load_config(config_path: str | Path = "config.toml") -> dict[str, Any]:
    config_path = Path(config_path)

    if not config_path.is_absolute():
        project_root = Path(__file__).parent.parent
        config_path = project_root / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "rb") as f:
        config = tomli.load(f)

    return config
