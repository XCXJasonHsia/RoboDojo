#!/usr/bin/env python3
"""Compatibility entry point for the reorganized PyBullet project."""

from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "pybullet" / "scripts" / "palm_orientation_measure.py"), run_name="__main__")
