"""Compatibility wrapper for the functional-screening candidate pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from functional_screening.candidate_screening import main


if __name__ == "__main__":
    main()
