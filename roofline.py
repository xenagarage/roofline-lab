#!/usr/bin/env python3
"""Run roofline-lab from a checkout without installing it.

    python3 roofline.py run --from-json results-m5pro.json

The code lives in src/roofline_lab. Installed, the same commands are `roofline ...`
or `python -m roofline_lab ...`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from roofline_lab.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
