"""Agents that decide what a target's old-indication set is."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOMINATE = HERE.parent
ROOT = NOMINATE.parent
for path in (str(NOMINATE), str(ROOT), str(ROOT / "score")):
    if path not in sys.path:
        sys.path.insert(0, path)
