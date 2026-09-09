"""Compatibility package for the former ``sim`` import path.

New code should import from ``fivefinger_sim`` after adding the project's
``pybullet`` directory to ``PYTHONPATH``.  Existing ``sim`` imports remain
supported by the forwarding modules in this package.
"""

import sys
from pathlib import Path

_PYBULLET_PROJECT = Path(__file__).resolve().parent.parent / "pybullet"
if str(_PYBULLET_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PYBULLET_PROJECT))
