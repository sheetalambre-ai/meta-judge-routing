"""Atomic UTF-8 JSON cache helpers.

Audit fix: Uses context-managed UTF-8 file I/O and atomic temp-file replacement
so interrupted runs cannot corrupt cached LLM/SLM/RAG outputs.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict


def load_cache(path: str) -> Dict[str, Any]:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: Dict[str, Any], path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    os.replace(tmp_path, path)
