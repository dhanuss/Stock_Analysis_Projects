from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_LOCATIONS = [
    Path(os.getenv("STOCK_ADVISOR_CONFIG", "")),
    _PROJECT_ROOT / "config" / "app_settings.json",
    _PROJECT_ROOT / "config.json",
]


@lru_cache(maxsize=1)
def load_settings() -> Dict[str, Any]:
    for candidate in _DEFAULT_LOCATIONS:
        if not candidate or not isinstance(candidate, Path):
            continue
        try:
            if candidate.exists() and candidate.is_file():
                try:
                    with candidate.open("r", encoding="utf-8") as handle:
                        return json.load(handle)
                except json.JSONDecodeError:
                    with candidate.open("r", encoding="utf-8-sig") as handle:
                        return json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Failed to parse JSON config at {candidate}: {exc}") from exc
        except Exception:
            continue
    return {}


def get_setting(key: str, default: Optional[Any] = None) -> Optional[Any]:
    settings = load_settings()
    return settings.get(key, default)


def reload_settings() -> Dict[str, Any]:
    load_settings.cache_clear()
    return load_settings()
