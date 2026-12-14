"""Load packaged mature-engine resources before collecting direct engine imports."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "policy" / "Riemann-RUA" / "runtime" / "src", ROOT, Path(__file__).resolve().parent / "engine"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
