"""Riemann-RUA behavioral regressions and attributed mature-engine tests."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
for path in (PROJECT / "policy" / "Riemann-RUA" / "runtime" / "src", PROJECT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
