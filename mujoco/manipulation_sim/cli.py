"""Command-line interface for the simulator."""

import argparse
from pathlib import Path

from .config import load_run_config
from .runner import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MuJoCo task from YAML.")
    parser.add_argument("config", type=Path, help="path to a YAML run configuration")
    args = parser.parse_args()
    run(load_run_config(args.config))
