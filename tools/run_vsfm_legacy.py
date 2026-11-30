"""Run the archived local experimental stack without replacing main's models."""

import importlib
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python tools/run_vsfm_legacy.py motion_generation.MODULE [arguments], or unittest ...")
    module = sys.argv[1]
    if not (module.startswith("motion_generation.") or module == "unittest"):
        raise SystemExit("Expected a motion_generation module or unittest")
    root = Path(__file__).resolve().parents[1]
    archive = root / "experiments/vsfm_legacy"
    if not (archive / "motion_generation/__init__.py").exists():
        raise SystemExit("The archived package is available in the prepared vsFM worktree")
    sys.path.insert(0, str(archive))
    importlib.import_module("motion_generation")
    sys.argv = [module, *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
